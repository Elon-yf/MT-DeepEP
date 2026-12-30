"""The served late-profile path must bind the same strict admission backend."""

import ast
import copy
import inspect
import json
import math
import os
import textwrap
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from probeep_runtime import (
    musa_experts,
    native_admission,
    normal_admission,
    sglang_prefill,
)
from probeep_runtime.test_resident_cross_routing import _dynamic_cross_sync_fixture


def _constructor_admission(value, extension, costs=None):
    # Execute the constructor's actual admission prefix; do not create a
    # second constructor or require accelerator allocations on this CPU host.
    function = ast.parse(
        textwrap.dedent(inspect.getsource(musa_experts.MusaExpertRuntime.__init__))
    ).body[0]
    end = next(
        index
        for index, node in enumerate(function.body)
        if isinstance(node, ast.Assign)
        and any(
            isinstance(target, ast.Attribute) and target.attr == "normal_prefetch_costs"
            for target in node.targets
        )
    )
    scope = dict(
        vars(musa_experts),
        self=value,
        normal_admission=costs,
        ffn_mode="fp8",
        migration_budget=None,
        planner_extension=extension,
        replica_policy="transfer",
    )
    exec(  # noqa: S102 - execute production AST, never external input
        compile(
            ast.Module(body=function.body[:end], type_ignores=[]),
            "actual-runtime-admission-construction",
            "exec",
        ),
        scope,
    )


def _late_profile(value, extension, profile):
    source = Path(musa_experts.__file__).with_name("sglang_prefill.py")
    tree = ast.parse(source.read_text())
    pricing = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "normal_admission_costs"
    )
    block = next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Try)
        and any(
            isinstance(call, ast.Call)
            and isinstance(call.func, ast.Name)
            and call.func.id == "normal_admission_costs"
            for statement in node.body
            for call in ast.walk(statement)
        )
    )
    scope = dict(
        vars(native_admission),
        runtime=value,
        kernels=extension,
        admission_profile=profile,
        current_normal_root_forward=sglang_prefill.current_normal_root_forward,
        normal_admission=normal_admission,
        math=math,
        json=json,
        os=os,
        _report_admission_refused=lambda error: pytest.fail(str(error)),
    )
    exec(  # noqa: S102 - execute production AST, never external input
        compile(
            ast.Module(body=[pricing, block], type_ignores=[]),
            "actual-served-late-admission-profile",
            "exec",
        ),
        scope,
    )


def _priced_runtime(monkeypatch):
    value = _dynamic_cross_sync_fixture(monkeypatch)
    value.hidden = value.intermediate = 2
    value.normal_alignment = 1
    packed = torch.empty(2, 2, 2, dtype=torch.float8_e4m3fn)
    scales = torch.empty(2, 1, 1, dtype=torch.float32)
    value.fp8_transfer_banks = (((packed, scales),), ())
    costs = {
        "ms_per_route": 0.001,
        "transfer_ms": 0.1,
        "control_ms": 0.01,
        "route_ms": 0.00001,
        "min_gain_ms": 0.001,
    }
    profile = {
        "schema": 1,
        "scope": "measured_musa_normal_fp8",
        "evidence": "CPU contract fixture; no device calibration claim",
        "shape": {
            "world": 2,
            "home": 2,
            "slots": 3,
            "hidden": 2,
            "intermediate": 2,
            "alignment": 1,
            "bytes_per_expert": 8,
        },
        "costs": costs,
    }
    return value, profile


def test_served_deferred_profile_binds_native_and_actual_sync_receives_it(monkeypatch):
    monkeypatch.setenv("DEEPEP_RANKS_PER_SERVER", "1")
    value, profile = _priced_runtime(monkeypatch)
    backend_calls = []

    def native(state):
        backend_calls.append(copy.deepcopy(state))
        return {"winner": [1, 2], "gain": 0.5}

    extension = SimpleNamespace(cpu_search_abi=1, run_normal_disjoint_search=native)
    _constructor_admission(value, extension)
    assert value.normal_admission is value.normal_admission_search is None
    assert value._normal_frame_costs is None
    _late_profile(value, extension, profile)
    assert value.normal_admission == profile["costs"]
    wrapped_search = value.normal_admission_search
    assert inspect.unwrap(wrapped_search) is native
    # The existing observation owner creates this lazily on the first price query.
    expected_costs = value._normal_admission_costs()
    assert value._normal_frame_costs is not None

    requested, assigned = [[2], [-1]], [[0, 0, 1], [0, 0, 0]]
    demand, expert_counts = [[0, 0, 3, 0], [1, 0, 0, 1]], [1, 1, 3, 1]
    value.normal_placement = {"replica_expert": value.replicas}
    value.counts = torch.tensor(demand, dtype=torch.int32)
    value.dynamic_plan_calls = 0
    value._normal_plan_host_metadata = (
        0,
        value.normal_placement,
        (requested, assigned, None, expert_counts, demand),
    )
    value._derive_cross_server_requests = lambda rows, counts: rows
    value._cross_server_enabled_now = lambda: True
    value.normal_cross_server_enabled = True
    value._active_static_plan_key = None
    value.normal_no_migration_fast_exit = False
    expected = value.cache.prepare(requested, 0)
    calls = []

    def admit(cache, rows, assigned_rows, counts, version, costs, **kwargs):
        search = kwargs["native_search"]
        calls.append((costs, search))
        assert sglang_prefill.current_normal_root_forward() is not None
        first = search({"loads": [3, 1]})
        second = search({"loads": [3, 1]})
        assert first == second == {"winner": [1, 2], "gain": 0.5}
        assert first is not second
        return expected, {
            "admitted_count": 1,
            "predicted_net_gain_ms": 0.5,
            "admitted_pairs": [(0, 2)],
        }

    monkeypatch.setattr(musa_experts, "admit_normal_replicas", admit)
    with sglang_prefill.normal_root_forward_scope(SimpleNamespace()) as root:
        value.sync_weights(
            0, replicas_host=tuple(map(tuple, requested)), collect_migration_bytes=False
        )
        assert root.admission_search_cache.report()["hits"] == 1
    assert calls == [(expected_costs, wrapped_search)]
    assert backend_calls == [{"loads": [3, 1]}]
    assert value.cache.generation == expected.generation + 1


@pytest.mark.parametrize("abi", [None, 0, True, 2])
@pytest.mark.parametrize("already_priced", [False, True])
def test_late_profile_rejects_old_abi_without_partial_admission_state(
    monkeypatch, abi, already_priced
):
    value, profile = _priced_runtime(monkeypatch)
    extension = SimpleNamespace(
        cpu_search_abi=abi, run_normal_disjoint_search=lambda state: None
    )
    if already_priced:
        previous = SimpleNamespace(
            cpu_search_abi=1, run_normal_disjoint_search=lambda state: None
        )
        _constructor_admission(value, previous, dict(profile["costs"]))
    else:
        _constructor_admission(value, extension)
    before = (
        value.normal_admission,
        value.normal_admission_search,
        value._normal_frame_costs,
        value._normal_frame_context,
    )
    with pytest.raises(RuntimeError, match="requires planner CPU search ABI 1"):
        _late_profile(value, extension, profile)
    after = (
        value.normal_admission,
        value.normal_admission_search,
        value._normal_frame_costs,
        value._normal_frame_context,
    )
    assert all(current is original for current, original in zip(after, before))
