"""Exercise the actual admission transaction against the CPU group oracle."""

import ast
import inspect
import textwrap
from types import SimpleNamespace

import pytest
import torch

from probeep_runtime import musa_experts
from probeep_runtime.expert_migration import admit_normal_replicas
from probeep_runtime.group_admission import run_group_admission
from probeep_runtime.musa_experts import MusaExpertRuntime
from probeep_runtime.native_admission import configure_admission, require_group_search
from probeep_runtime.replica_cache import ReplicaCache


def inputs():
    cache = ReplicaCache(4, 2, 2)
    requested = [[-1, -1], [0, 1], [0, 1], [0, 1]]
    counts = [[64, 64, 0, 0, 0, 0, 0, 0] for _ in range(4)]
    assigned = [[0, 0, 64, 64] for _ in range(4)]
    costs = {
        "ms_per_route": 1.0,
        "route_ms": 0.01,
        "control_ms": 0.1,
        "min_gain_ms": 0.01,
        "transfer_ms": 0.4,
        "transfer_ms_local": 0.2,
        "ranks_per_node": 2,
        "horizon": 4,
    }
    context = {
        "source_counts": counts,
        "source_rows": [64] * 4,
        "topk": 2,
        "max_cross_transfers": 2,
        "max_choices": 3,
    }
    return cache, requested, assigned, [256, 256, 0, 0, 0, 0, 0, 0], costs, context


def test_real_cache_transaction_contains_complete_groups():
    cache, requested, assigned, counts, costs, context = inputs()
    update, report = admit_normal_replicas(
        cache,
        requested,
        assigned,
        counts,
        0,
        costs,
        alignment=1,
        group_context=context,
        group_search=run_group_admission,
    )
    pairs = set(map(tuple, report["admitted_pairs"]))
    assert pairs
    for destination, expert in pairs:
        assert {(destination, 0), (destination, 1)} <= pairs
    assert len([d for d, _s, _e in update.transfers if d >= 2]) <= 2
    assert report["admission_unit"] == "complete_owner_group"
    assert report["candidate_count"] == len(report["candidates"]) == 6
    assert report["group_candidate_count"] == 3
    assert report["evaluated_group_prefixes"] == len(report["group_path"])
    assert report["predicted_net_gain_ms"] > costs["min_gain_ms"]


@pytest.mark.parametrize("budget", [0, 1, 2, 3, 4])
def test_actual_publisher_does_not_truncate_the_priced_groups(monkeypatch, budget):
    cache, requested, assigned, counts, costs, context = inputs()
    context["max_cross_transfers"] = budget
    update, _report = admit_normal_replicas(
        cache,
        requested,
        assigned,
        counts,
        0,
        costs,
        alignment=1,
        group_context=context,
        group_search=run_group_admission,
    )
    value = MusaExpertRuntime.__new__(MusaExpertRuntime)
    value.home, value.world, value.topk = 2, 4, 2
    value.metadata = None
    monkeypatch.setenv("DEEPEP_RANKS_PER_SERVER", "2")
    # cap0 means unlimited at the publisher, so a zero admission budget uses
    # its existing diagnostic cap<0. No cross group should reach it at all.
    monkeypatch.setenv("PROBEEP_CROSS_SERVER_MAX_PAIRS", str(budget or -1))
    cross = [item for item in update.transfers if item[0] >= 2]
    published = value._cross_publish_todo(cross, weight_version=0)
    assert published == cross
    assert len(cross) <= budget
    for destination in {item[0] for item in published}:
        assert {expert for d, _slot, expert in published if d == destination} == {0, 1}


def test_equal_marginals_without_row_certificate_do_not_reach_search():
    cache, requested, assigned, counts, costs, context = inputs()
    context["source_rows"] = [128] * 4
    update, report = admit_normal_replicas(
        cache,
        requested,
        assigned,
        counts,
        0,
        costs,
        fast_empty=True,
        group_context=context,
        group_search=lambda _state: pytest.fail("unsupported geometry searched"),
    )
    assert update is None
    assert report["admitted_pairs"] == []
    assert report["owner_fallback_reason"] == "source_rows_not_dense_complete_pool"


def test_old_native_library_cannot_silently_run_scalar_search():
    cache, requested, assigned, counts, costs, context = inputs()
    with pytest.raises(RuntimeError, match="CPU group search ABI 1"):
        admit_normal_replicas(
            cache, requested, assigned, counts, 0, costs, group_context=context
        )


def test_mismatched_source_counts_fail_before_transaction():
    cache, requested, assigned, counts, costs, context = inputs()
    counts[0] += 1
    with pytest.raises(ValueError, match="differ from current planner"):
        admit_normal_replicas(
            cache,
            requested,
            assigned,
            counts,
            0,
            costs,
            group_context=context,
            group_search=run_group_admission,
        )
    assert cache.generation == 0


def test_python_added_zero_assignment_keeps_verified_warm_cross_group():
    cache, requested, assigned, counts, costs, context = inputs()
    cache.commit(cache.prepare_admitted(requested, {(2, 0), (2, 1)}, 0))
    assigned = [[0] * 4 for _ in range(4)]
    context["max_cross_transfers"] = 0
    update, report = admit_normal_replicas(
        cache,
        requested,
        assigned,
        counts,
        0,
        costs,
        alignment=1,
        resident_fn=lambda destination, slot, expert: True,
        group_context=context,
        group_search=run_group_admission,
    )
    assert {(2, 0), (2, 1)} <= set(map(tuple, report["admitted_pairs"]))
    assert report["new_cross_transfers"] == 0
    assert all(destination < 2 for destination, _slot, _expert in update.transfers)
    assert (
        report["candidate_rows_scope"]
        == "global_current_expert_demand_not_execution_rows"
    )


def test_both_native_searches_share_root_cache_without_aliasing():
    runtime = SimpleNamespace()
    owner = SimpleNamespace(admission_search_cache=None)
    calls = []

    def scalar(state):
        calls.append("scalar")
        return {"value": state["value"]}

    def grouped(state):
        calls.append("grouped")
        return {"value": state["value"]}

    extension = SimpleNamespace(
        cpu_search_abi=1,
        run_normal_disjoint_search=scalar,
        cpu_group_search_abi=1,
        run_normal_group_search=grouped,
    )
    configure_admission(runtime, {"price": 1}, extension, cache_provider=lambda: owner)
    for search in (
        runtime.normal_admission_search,
        runtime.normal_group_admission_search,
    ):
        result = search({"value": [1]})
        result["value"].append(2)
        assert search({"value": [1]}) == {"value": [1]}
    assert calls == ["scalar", "grouped"]


def test_group_native_capability_is_validated_atomically():
    runtime = SimpleNamespace(normal_admission="old")
    extension = SimpleNamespace(
        cpu_search_abi=1,
        run_normal_disjoint_search=lambda x: x,
        cpu_group_search_abi=2,
        run_normal_group_search=lambda x: x,
    )
    with pytest.raises(RuntimeError, match="CPU group search ABI 1"):
        configure_admission(runtime, {}, extension)
    assert runtime.normal_admission == "old"
    with pytest.raises(RuntimeError):
        require_group_search(SimpleNamespace())


@pytest.mark.parametrize(
    "rows,topk,expected",
    [([2, 2], 2, True), ([4, 4], 2, False), (None, 2, False), ([2, 2], 1, False)],
)
def test_real_plan_cache_does_not_reuse_equal_counts_with_changed_row_geometry(
    rows, topk, expected
):
    value = MusaExpertRuntime.__new__(MusaExpertRuntime)
    value.counts = torch.tensor([[2, 2, 0, 0], [2, 2, 0, 0]], dtype=torch.int32)
    value._normal_counts_host = value.counts
    value._normal_layout_cache_counts = value.counts.clone()
    value._normal_layout_cache_valid = value.normal_cross_server_enabled = True
    value._normal_counts_host_epoch, value.topk = 7, topk
    value._normal_layout_group_rows_key = (2, (2, 2))
    value._cross_server_plan_mode = lambda: "python"

    def current_rows(counts, *, epoch):
        assert counts is value.counts and epoch == 7
        return None if rows is None else torch.tensor(rows, dtype=torch.int32)

    value.cross_readiness_metadata = SimpleNamespace(source_rows_for_step=current_rows)
    tree = ast.parse(textwrap.dedent(inspect.getsource(MusaExpertRuntime._plan_impl)))
    for node in ast.walk(tree):
        for _name, statements in ast.iter_fields(node):
            if not isinstance(statements, list):
                continue
            names = [
                getattr(statement.targets[0], "id", None)
                if isinstance(statement, ast.Assign)
                else None
                for statement in statements
            ]
            if "cached_counts" in names and "plan_cache_hit" in names:
                body = statements[
                    names.index("cached_counts") : names.index("plan_cache_hit") + 1
                ]
                scope = dict(vars(musa_experts), self=value)
                exec(  # noqa: S102 - execute the actual local production AST
                    compile(
                        ast.Module(body=body, type_ignores=[]),
                        "actual-plan-row-cache",
                        "exec",
                    ),
                    scope,
                )
                assert scope["plan_cache_hit"] is expected
                return
    pytest.fail("the actual plan cache decision was not exercised")
