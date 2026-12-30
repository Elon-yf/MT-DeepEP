"""Behavior tests for opt-in, host-only execution audit evidence."""

from types import SimpleNamespace

import pytest

from probeep_runtime import official_path_trace as trace


@pytest.fixture(autouse=True)
def isolated_trace(monkeypatch):
    monkeypatch.setenv("PROBEEP_NORMAL_PATH_TRACE", "1")
    monkeypatch.setattr(trace, "_DISTRIBUTED_COVERAGE", ())
    trace.reset()
    yield
    assert trace._EXECUTION.get() is None


def test_disabled_audit_does_not_inspect_runtime(monkeypatch, capsys):
    class Forbidden:
        def __getattribute__(self, name):
            raise AssertionError("disabled audit must not inspect runtime")

    monkeypatch.setenv("PROBEEP_NORMAL_PATH_TRACE", "0")
    assert trace.begin_execution(Forbidden()) is None
    assert trace.finish_execution(None, Forbidden()) is None
    assert not capsys.readouterr().out


@pytest.mark.parametrize(
    "reason, path",
    [
        ("deepep_arm", "direct"),
        ("gate_frozen_official", "fallback"),
        ("natural_safe_fallback", "fallback"),
    ],
)
def test_official_exits_are_visible_without_runtime(reason, path):
    token = trace.begin_execution()
    trace.execution_identity("probeep" if path == "fallback" else "deepep", 17)
    trace.note(reason, rank=8, layer=3)
    record = trace.finish_execution(token)
    assert record["path_state"] == path
    assert record["status"] == "completed"
    assert record["rank"] == 8 and record["batch_identity"] == 17
    assert record["planner_calls"] == 0 and record["migration_bytes"] == 0
    assert record["timing_scope"] == "host_submission_not_device_completion"


@pytest.mark.parametrize(
    "copied, mode, path",
    [
        (24, "official_normal_replica_slots", "migrating"),
        (0, "official_normal_replica_slots", "resident"),
        (0, "official_normal_prefetched_slots", "resident"),
        (0, "official_normal_counts_gate", "fallback"),
        (None, "official_normal_virtual_slots", "unknown"),
        (0, "official_normal_virtual_slots", "fallback"),
        (0, "official_normal_replica_slots", "unknown"),
    ],
)
def test_runtime_path_has_real_deltas_not_lifetime_totals(copied, mode, path):
    runtime = SimpleNamespace(
        dynamic_plan_calls=10,
        static_plan_calls=3,
        normal_stage_counters={"metadata_all_gather": 7, "planner_plan": 2},
        normal_route_ns={"owner": 0, "slots": 0, "cached": 0, "map": 0},
    )
    token = trace.begin_execution(runtime)
    trace.note("probeep_body", rank=1, layer=2)
    trace.execution_identity("probeep", 19)
    runtime.dynamic_plan_calls += 1
    runtime.normal_stage_counters["metadata_all_gather"] += 1
    runtime.normal_stage_counters["planner_plan"] += 1
    if path == "resident":
        runtime.normal_route_ns["slots"] += 1
    elif path == "fallback":
        runtime.normal_route_ns["owner"] += 1
    trace.collective_submitted("layout_gate_all_reduce")
    trace.runtime_completed(mode, copied)
    record = trace.finish_execution(token, runtime)
    assert record["path_state"] == path
    assert record["migration_bytes"] == copied
    assert record["planner_calls"] == 1
    assert record["runtime_counter_deltas"]["stage:metadata_all_gather"] == 1
    assert record["wrapper_collective_submissions"] == {"layout_gate_all_reduce": 1}


def test_unknown_device_bytes_are_never_read_back():
    class DeviceOnly:
        def item(self):
            raise AssertionError("audit must not cause a host readback")

    token = trace.begin_execution()
    trace.runtime_completed("official_normal_replica_slots", DeviceOnly())
    record = trace.finish_execution(token)
    assert record["migration_bytes"] is None
    assert record["path_state"] == "unknown"


def test_nested_calls_restore_parent_and_preserve_failure_status():
    parent = trace.begin_execution()
    trace.note("deepep_arm", rank=0, layer=1)
    child = trace.begin_execution()
    trace.note("gate_probe_official", rank=1, layer=2)
    failed = trace.finish_execution(child, error="RuntimeError")
    assert failed["status"] == "failed"
    assert failed["error_type"] == "RuntimeError"
    result = trace.finish_execution(parent)
    assert result["reasons"] == ["deepep_arm"]
    assert result["rank"] == 0


def test_rejected_plan_api_does_not_count_as_planner_execution():
    runtime = SimpleNamespace(
        dynamic_plan_calls=5, static_plan_calls=0, normal_stage_counters={"planner_plan": 0}
    )
    token = trace.begin_execution(runtime)
    runtime.dynamic_plan_calls += 1
    trace.runtime_completed("official_normal_counts_gate", 0)
    record = trace.finish_execution(token, runtime)
    assert record["planner_calls"] == 0
    assert record["planner_api_calls"] == 1


def test_counter_reset_stays_unknown_not_negative():
    runtime = SimpleNamespace(dynamic_plan_calls=10, static_plan_calls=3, normal_stage_counters={})
    token = trace.begin_execution(runtime)
    runtime.dynamic_plan_calls = 0
    trace.runtime_completed("official_normal_counts_gate", 0)
    record = trace.finish_execution(token, runtime)
    assert record["planner_calls"] is None
    assert record["runtime_counter_deltas"]["dynamic_plan_calls"] is None


def test_resident_layout_fingerprint_changes_only_with_committed_placement():
    cache = SimpleNamespace(
        world_size=2, replica_slots=1, residents=((2,), (-1,)), generation=3, weight_version=0
    )
    runtime = SimpleNamespace(cache=cache, placement_generation=3, placement_version=0)
    first = trace.resident_placement_state(runtime)
    assert first["replica_count"] == 1
    assert first["cache_generation"] == first["placement_generation"] == 3
    assert len(first["layout_sha256"]) == 64
    assert trace.resident_placement_state(runtime) == first
    cache.residents = ((3,), (-1,))
    assert trace.resident_placement_state(runtime)["layout_sha256"] != first["layout_sha256"]


def test_device_only_placement_provenance_stays_unknown():
    class DeviceTable:
        def tolist(self):
            raise AssertionError("no device readback allowed")

    runtime = SimpleNamespace(cache=SimpleNamespace(residents=DeviceTable()))
    assert trace.resident_placement_state(runtime) is None


@pytest.mark.parametrize("legacy_gather", [False, True])
@pytest.mark.parametrize("tensor_operand", [False, True])
def test_existing_gather_owner_counts_actual_calls_once(monkeypatch, legacy_gather, tensor_operand):
    import torch
    import atexit
    import torch.distributed as dist
    from probeep_runtime import diagnostic_capture

    calls = []
    sentinel = object()
    monkeypatch.setattr(atexit, "register", lambda callback: None)
    monkeypatch.setattr(diagnostic_capture, "file_switch", lambda env: {})

    def original(name):
        def execute(*args, **kwargs):
            calls.append((name, args, kwargs))
            return sentinel

        return execute

    for name in trace.DISTRIBUTED_AUDIT_APIS:
        monkeypatch.setattr(dist, name, original(name))
    env = {
        "PROBEEP_NORMAL_PATH_TRACE": "1",
        "PROBEEP_NORMAL_GATHER_AUDIT": "1" if legacy_gather else "0",
    }
    assert diagnostic_capture.install_gather_audit(env)
    assert diagnostic_capture.install_gather_audit(env)
    token = trace.begin_execution()
    trace.note("deepep_arm", rank=0, layer=1)
    trace.collective_submitted("layout_gate_all_reduce")
    payload = torch.tensor([1], dtype=torch.int32) if tensor_operand else "payload"
    assert dist.all_reduce(payload, group="meta", async_op=True) is sentinel
    assert dist.all_gather_into_tensor("out", "in", group="meta") is sentinel
    assert dist.batch_isend_irecv(("op",)) is sentinel
    record = trace.finish_execution(token)
    assert calls == [
        ("all_reduce", (payload,), {"group": "meta", "async_op": True}),
        ("all_gather_into_tensor", ("out", "in"), {"group": "meta"}),
        ("batch_isend_irecv", (("op",),), {}),
    ]
    assert record["extra_collective"] == 2
    assert record["p2p_batch_submissions"] == 1
    assert record["distributed_api_submissions"]["all_reduce"] == 1
    assert record["distributed_operand_devices"]["all_reduce"] == {
        "cpu" if tensor_operand else "non_tensor_or_unknown": 1
    }
    for sites in record["distributed_api_call_sites"].values():
        assert sum(sites.values()) == 1
        assert all("test_execution_path_audit.py:" in site for site in sites)
    assert record["collective_coverage"] == "declared_python_distributed_apis_not_native_device_ops"


def test_partial_observer_coverage_cannot_claim_complete_count():
    trace.register_distributed_coverage(["all_reduce"])
    token = trace.begin_execution()
    trace.note("deepep_arm", rank=0, layer=1)
    trace.distributed_submitted("all_reduce")
    record = trace.finish_execution(token)
    assert record["extra_collective"] is None
    assert record["distributed_api_submissions"] == {"all_reduce": 1}


def test_native_cpu_dispatch_counts_are_snapshotted_without_gpu_reads():
    runtime = SimpleNamespace(home=2, slots=3)
    token = trace.begin_execution()
    counts = [3, 2, 7]
    trace.dispatch_observed(runtime, counts)
    counts[0] = 99
    record = trace.finish_execution(token)
    assert record["received_expert_rows_reported"] == (3, 2, 7)
    assert record["received_home_rows_reported"] == 5
    assert record["received_replica_rows_reported"] == 7
    assert record["dispatch_observations"] == 1
    assert record["replica_hit_tokens"] is None
    assert "padding_semantics_not_inferred" in record["received_rows_scope"]


@pytest.mark.parametrize("counts", [[1, 2], [1, -1, 2], [1, True, 2], None])
def test_unverified_dispatch_counts_remain_unknown(counts):
    token = trace.begin_execution()
    runtime = SimpleNamespace(home=2, slots=3)
    trace.dispatch_observed(runtime, [1, 2, 3])
    trace.dispatch_observed(runtime, counts)
    record = trace.finish_execution(token)
    assert record["received_expert_rows_reported"] is None
    assert record["received_home_rows_reported"] is None
    assert record["received_replica_rows_reported"] is None
    assert record["dispatch_observations"] == 2


def test_device_dispatch_counts_are_not_materialized():
    class DeviceOnly:
        def tolist(self):
            raise AssertionError("do not copy device dispatch counts to host")

    token = trace.begin_execution()
    trace.dispatch_observed(SimpleNamespace(home=2, slots=3), DeviceOnly())
    record = trace.finish_execution(token)
    assert record["received_expert_rows_reported"] is None


def test_forward_context_records_native_active_role():
    from enum import Enum

    Mode = Enum("Mode", ["EXTEND", "IDLE"])
    token = trace.begin_execution()
    trace.execution_forward_context(SimpleNamespace(forward_mode=Mode.EXTEND, batch_size=1), 12)
    row = trace.finish_execution(token)
    assert row["forward_mode"] == "EXTEND"
    assert row["forward_batch_size"] == 1 and row["forward_epoch"] == 12


def test_missing_forward_context_does_not_invent_dp_placement():
    token = trace.begin_execution()
    trace.execution_forward_context(None, 0)
    row = trace.finish_execution(token)
    assert row["forward_mode"] is None and row["forward_epoch"] is None


def test_invalid_forward_metadata_stays_unknown():
    token = trace.begin_execution()
    trace.execution_forward_context(SimpleNamespace(forward_mode=object(), batch_size=True), "12")
    row = trace.finish_execution(token)
    assert row["forward_mode"] is None and row["forward_batch_size"] is None
    assert row["forward_epoch"] is None


def test_native_padding_backup_preserves_zero_idle_role():
    from enum import IntEnum

    Mode = IntEnum("Mode", {"IDLE": 0, "EXTEND": 1})
    token = trace.begin_execution()
    frame = SimpleNamespace(
        forward_mode=Mode.EXTEND,
        batch_size=1,
        _original_forward_mode=Mode.IDLE,
        _original_batch_size=0,
    )
    trace.execution_forward_context(frame, 42)
    row = trace.finish_execution(token)
    assert row["forward_mode"] == "IDLE" and row["forward_batch_size"] == 0
    assert row["forward_mode_after_padding"] == "EXTEND"
    assert row["forward_batch_size_after_padding"] == 1
    assert row["forward_context_scope"] == "native_pre_padding_backup"


def test_inactive_forward_audit_does_not_inspect_context():
    class Forbidden:
        def __getattribute__(self, name):
            raise AssertionError("inactive audit inspected forward context")

    trace.execution_forward_context(Forbidden(), 0)
