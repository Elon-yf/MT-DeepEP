"""Whole-owner admission: conservation, physical feasibility and original costs."""

import copy
import json
import random
from pathlib import Path

import pytest
from musa_normal_group_check import guard_reference

from probeep_runtime.expert_migration import counts_digest, select_critical_migrations
from probeep_runtime.group_admission import ROUTING_SCOPE, run_group_admission

R26_COUNTS_SHA256 = "feaf1b042aff0fc20224d389de87b1956d758253466e2a256da23d3d2ddcbb24"


def state(world=4, home=2, rows=1000):
    return {
        "routing_scope": ROUTING_SCOPE,
        "source_counts": [
            [rows] * home + [0] * ((world - 1) * home) for _ in range(world)
        ],
        "groups": [[destination, 0] for destination in range(1, world)],
        "resident_pairs": [],
        "home_experts": home,
        "replica_slots": home,
        "alignment": 128,
        "ranks_per_node": max(1, world // 2),
        "horizon": 4,
        "max_transfers": world * home,
        "max_cross_transfers": None,
        "max_admissions": None,
        "max_choices": world + 1,
        "ms_per_route": 0.001,
        "route_ms": 0.00001,
        "transfer_ms": 0.1,
        "transfer_ms_local": 0.05,
        "copy_marginal_ms": None,
        "control_ms": 0.01,
        "min_gain_ms": 0.01,
    }


def r26_state(rows=1812):
    value = state(16, 16, 0)
    value.update(
        source_counts=[[rows] * 8 + [0] * 248 for _ in range(16)],
        groups=[[destination, 0] for destination in [1, 2, 3, 4, *range(8, 16)]],
        alignment=256,
        ranks_per_node=8,
        max_cross_transfers=8,
        max_choices=9,
        ms_per_route=0.00021709311598291,
        route_ms=8.8964859e-06,
        transfer_ms=1.0149759999999999,
        transfer_ms_local=1.0149759999999999,
        control_ms=0.4880269986154805,
        min_gain_ms=0.4880269986154805,
    )
    return value


def _active_pools(value):
    home = value["home_experts"]
    totals = [
        sum(row[e] for row in value["source_counts"])
        for e in range(len(value["source_counts"][0]))
    ]
    return {
        owner: [e for e in range(owner * home, (owner + 1) * home) if totals[e]]
        for owner in range(len(value["source_counts"]))
        if any(totals[owner * home : (owner + 1) * home])
    }


def _literal_rows_oracle(value, selected):
    counts = [[0] * len(value["source_counts"][0]) for _ in value["source_counts"]]
    pools, home = _active_pools(value), value["home_experts"]
    slots = home + value["replica_slots"]
    for source, row in enumerate(value["source_counts"]):
        for index in range(max(row, default=0)):
            ids, routes = [], []
            for owner, pool in pools.items():
                if index >= row[pool[0]]:
                    continue
                choices = [owner] + sorted(d for d, o in selected if o == owner)
                destination = choices[(index + owner + source) % len(choices)]
                for expert in pool:
                    ids.append(expert)
                    slot = (
                        expert % home
                        if destination == owner
                        else home + pool.index(expert)
                    )
                    routes.append(destination * slots + slot)
                    counts[destination][expert] += 1
            assert (
                guard_reference(
                    ids,
                    routes,
                    home=home,
                    slots=slots,
                    ranks_per_server=value["ranks_per_node"],
                )
                == routes
            )
    return counts


def assert_feasible(value, result, *, enumerate_rows=True):
    pools = _active_pools(value)
    selected = result["selected_groups"]
    assert len({destination for destination, _ in selected}) == len(selected)
    expected_pairs = sorted(
        [destination, expert]
        for destination, owner in selected
        for expert in pools[owner]
    )
    assert result["admitted_pairs"] == expected_pairs
    assert result["report"]["admitted_count"] == len(expected_pairs)
    assert result["best_length"] == len(selected)
    for destination, owner in selected:
        assert destination not in pools
        assert len(pools[owner]) <= value["replica_slots"]
        if len(pools) > 1:
            assert (
                destination // value["ranks_per_node"]
                == owner // value["ranks_per_node"]
            )
    for owner in pools:
        assert 1 + sum(o == owner for _, o in selected) <= value["max_choices"]
    before = [
        sum(row[e] for row in value["source_counts"])
        for e in range(len(value["source_counts"][0]))
    ]
    after = [
        sum(row[e] for row in result["execution_counts"]) for e in range(len(before))
    ]
    assert after == before
    alignment = value["alignment"]
    assert result["loads"] == [
        sum((n + alignment - 1) // alignment * alignment for n in row)
        for row in result["execution_counts"]
    ]
    moved = [0] * len(value["source_counts"])
    for destination, row in enumerate(result["execution_counts"]):
        for expert, rows in enumerate(row):
            owner = expert // value["home_experts"]
            if owner != destination:
                moved[owner] += rows
                moved[destination] += rows
    assert result["route_queues"] == [rows * value["route_ms"] for rows in moved]
    if enumerate_rows:
        assert result["execution_counts"] == _literal_rows_oracle(value, selected)


def test_rr_occupancy_is_exact_and_rebalances_all_previously_selected_destinations():
    value = state(rows=13)
    value.update(
        resident_pairs=[
            [destination, expert] for destination in range(1, 4) for expert in range(2)
        ],
        max_choices=3,
        max_transfers=0,
        alignment=1,
    )
    original = copy.deepcopy(value)
    result = run_group_admission(value)
    assert len(result["selected_groups"]) == 2
    assert_feasible(value, result)
    assert value == original
    # Three final choices redistribute every expert over all three ranks.
    assert sorted(n for n in (row[0] for row in result["execution_counts"]) if n) == [
        17,
        17,
        18,
    ]
    result["execution_counts"][0][0] = -999
    result["path"][0]["experts"].clear()
    assert_feasible(value, run_group_admission(value))


def test_r26_original_costs_keep_complete_intra_groups_and_reject_partial_cross_gain():
    value = r26_state()
    counts = [sum(row[e] for row in value["source_counts"]) for e in range(256)]
    assert counts_digest(counts) == R26_COUNTS_SHA256
    result = run_group_admission(value)
    assert result["selected_groups"] == [[1, 0], [2, 0], [3, 0], [4, 0]]
    assert result["report"]["admitted_count"] == result["report"]["new_transfers"] == 32
    assert result["report"]["new_cross_transfers"] == 0
    assert len(result["path"]) == 5 and result["path"][-1]["destination"] == 8
    assert result["path"][-1]["estimated_global_gain_ms"] < result["best_gain_ms"]
    assert result["report"]["predicted_net_gain_ms"] > value["min_gain_ms"]
    assert_feasible(value, result, enumerate_rows=False)


def test_fixed_r26_candidates_longer_pool_can_admit_a_whole_cross_group():
    # Candidate sensitivity only. The actual native proposer also changes its
    # local fanout with rows; this is not a prediction for a production launch.
    short = r26_state()
    value = r26_state(rows=3804)
    assert {key: item for key, item in value.items() if key != "source_counts"} == {
        key: item for key, item in short.items() if key != "source_counts"
    }
    result = run_group_admission(value)
    assert [8, 0] in result["selected_groups"]
    assert [pair for pair in result["admitted_pairs"] if pair[0] >= 8] == [
        [8, e] for e in range(8)
    ]
    assert result["report"]["new_cross_transfers"] == 8
    assert_feasible(value, result, enumerate_rows=False)


def test_r26_legacy_35_pair_prefix_cannot_form_any_cross_execution_group():
    value = r26_state()
    counts = [sum(row[e] for row in value["source_counts"]) for e in range(256)]
    candidates = [
        [destination, expert, 5799 if destination == 1 else 5798, False]
        for destination in range(1, 5)
        for expert in reversed(range(8))
    ]
    candidates += [
        [destination, expert, 1812, False]
        for destination in range(8, 16)
        for expert in range(8)
    ]
    selected, decisions, report = select_critical_migrations(
        [sum(counts[r * 16 : (r + 1) * 16]) for r in range(16)],
        candidates,
        value["ms_per_route"],
        value["transfer_ms"],
        256,
        home_experts=16,
        expert_counts=counts,
        alignment=256,
        min_gain_ms=value["min_gain_ms"],
        control_ms=value["control_ms"],
        route_ms=value["route_ms"],
        replica_slots=16,
        transfer_mode="disjoint_rounds",
        relief_horizon=4,
        ranks_per_node=8,
    )
    cross = sorted(pair for pair in selected if pair[0] >= 8)
    assert len(selected) == 35 and cross == [(8, 0), (9, 0), (10, 0)]
    assert report["evaluated_prefixes"] == 64 and len(decisions) == 35
    assert report["best_gain_ms"] == 124.18484621538038
    for offset in range(40):
        destinations = [0, 1, 2, 3, 4, 8, 9, 10]
        expert0 = destinations[offset % 8]
        others = [0, 1, 2, 3, 4][offset % 5]
        routes = [expert0 * 32 + (0 if expert0 == 0 else 16)]
        routes += [
            others * 32 + (expert if others == 0 else 16 + expert)
            for expert in range(1, 8)
        ]
        guarded = guard_reference(
            list(range(8)), routes, home=16, slots=32, ranks_per_server=8
        )
        assert all(route // 32 < 8 for route in guarded)


@pytest.mark.parametrize("warm", [False, True])
@pytest.mark.parametrize("limit", [0, 1])
def test_total_and_cross_copy_budgets_never_split_a_complete_group(warm, limit):
    value = state(world=2)
    value["resident_pairs"] = [[1, expert] for expert in range(2)] if warm else []
    value["max_transfers"] = limit
    value["max_cross_transfers"] = limit
    result = run_group_admission(value)
    assert bool(result["selected_groups"]) is warm
    assert result["report"]["new_transfers"] == 0
    assert_feasible(value, result)


@pytest.mark.parametrize("limit", [0, 1, 2])
def test_max_admissions_counts_warm_and_cold_expert_pairs_instead_of_groups(limit):
    value = state(world=2)
    value["resident_pairs"] = [[1, expert] for expert in range(2)]
    value["max_admissions"] = limit
    result = run_group_admission(value)
    assert bool(result["selected_groups"]) is (limit == 2)
    assert result["report"]["admitted_count"] == (2 if limit == 2 else 0)


def test_zero_cross_budget_does_not_prevent_same_server_group_copies():
    value = state()
    value["max_cross_transfers"] = 0
    result = run_group_admission(value)
    assert result["selected_groups"] == [[1, 0]]
    assert result["report"]["new_transfers"] == 2
    assert result["report"]["new_cross_transfers"] == 0
    assert_feasible(value, result)


def test_physical_choice_capacity_includes_home_and_cannot_drop_a_priced_destination():
    value = state(world=16, rows=100)
    value.update(
        max_choices=9,
        max_transfers=0,
        alignment=1,
        route_ms=0.0,
        resident_pairs=[[d, e] for d in range(1, 16) for e in range(2)],
    )
    result = run_group_admission(value)
    assert len(result["selected_groups"]) == 8
    assert_feasible(value, result, enumerate_rows=False)


def test_multiple_active_owners_have_disjoint_destinations_and_only_intra_copies():
    value = state(world=8, rows=15)
    value["source_counts"] = [[15] * 4 + [0] * 12 for _ in range(8)]
    value["groups"] = [[d, o] for d in range(8) for o in range(2)]
    value["resident_pairs"] = [[d, e] for d in range(8) for e in range(4)]
    value["max_transfers"] = 0
    value["alignment"] = 1
    result = run_group_admission(value)
    assert sorted(result["selected_groups"]) == [[2, 0], [3, 1]]
    assert_feasible(value, result)


def test_every_cold_expert_pays_full_link_price_and_route_fee_is_not_accumulated_per_step():
    value = state(world=2)
    result = run_group_admission(value)
    assert result["plan_copy_ms"] == 2 * value["transfer_ms"]
    assert result["copy_queues"] == [0.2, 0.2]
    assert result["server_copy_queues"] == [0.2, 0.2]
    assert result["server_copy_counts"] == [2, 2]
    assert_feasible(value, result)
    warm = copy.deepcopy(value)
    warm["resident_pairs"] = [[1, 0]]
    result = run_group_admission(warm)
    assert result["plan_copy_ms"] == value["transfer_ms"]
    assert result["report"]["new_transfers"] == 1


def test_original_marginal_copy_and_gain_floor_semantics_are_preserved():
    value = state(world=2)
    value["copy_marginal_ms"] = 0.025
    result = run_group_admission(value)
    assert result["plan_copy_ms"] == 0.125
    gain = result["best_gain_ms"]
    value["min_gain_ms"] = gain - value["control_ms"]
    assert run_group_admission(value)["selected_groups"] == []
    value["min_gain_ms"] -= 0.001
    assert run_group_admission(value)["selected_groups"] == [[1, 0]]


@pytest.mark.parametrize(
    "defect",
    [
        "scope_missing",
        "scope_wrong",
        "unequal_pool",
        "bad_counts",
        "bool_count",
        "overflow_count",
        "alignment",
        "choices",
        "cold_budget",
        "cross_budget",
        "pair_budget",
        "horizon",
        "nonfinite_price",
        "huge_price",
        "groups_container",
        "resident_container",
    ],
)
def test_reference_rejects_unsupported_or_malformed_inputs_without_mutation(defect):
    value = state()
    if defect == "scope_missing":
        value.pop("routing_scope")
    elif defect == "scope_wrong":
        value["routing_scope"] = "arbitrary_model_rows"
    elif defect == "unequal_pool":
        value["source_counts"][0][0] += 1
    elif defect == "bad_counts":
        value["source_counts"][0].pop()
    elif defect == "bool_count":
        value["source_counts"][0][0] = True
    elif defect == "overflow_count":
        value["source_counts"][0][0] = (1 << 31) + 1
    elif defect == "alignment":
        value["alignment"] = 4097
    elif defect == "choices":
        value["max_choices"] = 0
    elif defect == "cold_budget":
        value["max_transfers"] = -1
    elif defect == "cross_budget":
        value["max_cross_transfers"] = True
    elif defect == "pair_budget":
        value["max_admissions"] = -1
    elif defect == "horizon":
        value["horizon"] = 1 << 53
    elif defect == "nonfinite_price":
        value["transfer_ms"] = float("inf")
    elif defect == "huge_price":
        value["control_ms"] = 1 << 2000
    elif defect == "groups_container":
        value["groups"] = iter(value["groups"])
    else:
        value["resident_pairs"] = iter(value["resident_pairs"])
    with pytest.raises(ValueError):
        run_group_admission(value)


def test_seeded_controlled_pool_geometry_preserves_every_expert_and_guard():
    rng = random.Random(20261130)
    for _ in range(32):
        value = state(world=rng.choice([2, 4, 8]), home=rng.choice([1, 2, 4]), rows=0)
        for source in range(len(value["source_counts"])):
            rows = rng.randrange(1, 20)
            value["source_counts"][source][: value["home_experts"]] = [rows] * value[
                "home_experts"
            ]
        value["alignment"] = rng.choice([1, 2, 8, 16])
        value["horizon"] = rng.choice([1, 2, 4])
        value["max_choices"] = rng.randrange(1, len(value["source_counts"]) + 2)
        value["resident_pairs"] = [
            [destination, expert]
            for destination, _ in value["groups"]
            for expert in range(value["home_experts"])
            if rng.random() < 0.4
        ]
        before = copy.deepcopy(value)
        result = run_group_admission(value)
        assert_feasible(value, result)
        assert value == before
        assert "row correlation" in result["report"]["limitations"][0]


def test_optional_r26_actual_report_replays_the_identical_scalar_counterexample():
    path = Path(
        "/home/user/vllm-workspace/generated/probeep-collective-audit-20261126/"
        "10.121.35.79/probeep_native_single_owner_cross_20261130_r26/native-pipeline.rank0.json"
    )
    if not path.is_file():
        pytest.skip("optional immutable R26 native receipt is unavailable")
    receipt = json.loads(path.read_text())["cases"][0]
    report = receipt["cold_control"][0]["admission"]
    assert report["plan_counts_sha256"] == R26_COUNTS_SHA256
    assert receipt["cross_evidence"]["admitted_cross_pairs"] == [
        [8, 0],
        [9, 0],
        [10, 0],
    ]
    assert receipt["cross_evidence"]["owner_cross_route_entries"] == 0
    value = r26_state(receipt["rows"])
    result = run_group_admission(value)
    assert result["report"]["admitted_count"] == 32
    assert all(destination < 8 for destination, _ in result["selected_groups"])


def test_subtile_pool_does_not_create_a_padded_gain_even_with_ready_copies():
    value = state(rows=13)
    value.update(
        resident_pairs=[
            [destination, expert] for destination in range(1, 4) for expert in range(2)
        ],
        max_choices=3,
        max_transfers=0,
    )
    result = run_group_admission(value)
    assert result["selected_groups"] == []
    assert result["report"]["predicted_net_gain_ms"] == 0.0
    assert_feasible(value, result)


@pytest.mark.parametrize(
    "field,limit",
    [
        ("max_cross_transfers", 3),
        ("max_transfers", 35),
        ("max_admissions", 35),
        ("max_choices", 5),
    ],
)
def test_profitable_long_cross_group_is_never_partially_admitted_under_a_hard_cap(
    field, limit
):
    value = r26_state(3804)
    value[field] = limit
    result = run_group_admission(value)
    assert result["selected_groups"] == [[1, 0], [2, 0], [3, 0], [4, 0]]
    assert result["report"]["admitted_count"] == 32
    assert result["report"]["new_cross_transfers"] == 0
    assert_feasible(value, result, enumerate_rows=False)


def test_partially_ready_bank_requires_the_whole_group_and_charges_every_missing_expert():
    value = state(world=2)
    value.update(resident_pairs=[[1, 0]], max_transfers=1, max_cross_transfers=1)
    result = run_group_admission(value)
    assert result["admitted_pairs"] == [[1, 0], [1, 1]]
    assert (
        result["report"]["new_transfers"]
        == result["report"]["new_cross_transfers"]
        == 1
    )
    assert result["plan_copy_ms"] == value["transfer_ms"]
    value["max_cross_transfers"] = 0
    assert run_group_admission(value)["admitted_pairs"] == []


def test_candidate_and_residency_input_order_does_not_change_the_search_tiebreak():
    value = state()
    value["resident_pairs"] = [[1, 0], [2, 1]]
    expected = run_group_admission(value)
    value["groups"].reverse()
    value["resident_pairs"].reverse()
    assert run_group_admission(value) == expected
