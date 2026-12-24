"""CPU contracts for actual control and retired-copy observation producers."""

from types import SimpleNamespace

import pytest
import torch

from probeep_runtime import musa_experts as runtime_module
from probeep_runtime.expert_migration import FittedNoiseGate
from probeep_runtime.musa_experts import MusaExpertRuntime


BANK = 25_165_824
CONTEXT = ("dp4", (1812, 1812, 1812, 1812), "direct_p2p", "bf16")


@pytest.fixture
def measured_runtime(monkeypatch):
    clock = SimpleNamespace(seconds=1.0)
    monkeypatch.setattr(runtime_module, "time", SimpleNamespace(
        perf_counter_ns=lambda: round(clock.seconds * 1e9),
        perf_counter=lambda: clock.seconds, monotonic=lambda: clock.seconds))
    monkeypatch.setenv("PROBEEP_NORMAL_COPY_PRICE", "1")
    monkeypatch.setenv("PROBEEP_CROSS_SERVER_ASYNC", "1")
    monkeypatch.setenv("PROBEEP_GAIN_FLOOR_WINDOW", "32")
    monkeypatch.setenv("PROBEEP_GAIN_FLOOR_MIN_SAMPLES", "8")

    def forbidden(*args, **kwargs):
        pytest.fail("frame pricing must not allocate/query/synchronize a GPU event")

    monkeypatch.setattr(torch, "musa", SimpleNamespace(
        Event=forbidden, synchronize=forbidden, current_stream=forbidden), raising=False)
    runtime = MusaExpertRuntime.__new__(MusaExpertRuntime)
    runtime.rank, runtime.world, runtime.home, runtime.slots = 1, 2, 2, 3
    runtime._normal_frame_context = CONTEXT
    runtime.normal_admission = dict(min_gain_ms=0.488, control_ms=0.05, horizon=4)
    runtime.normal_admission_report = dict(new_transfers=0)
    runtime.normal_stage_counters = {}
    runtime._normal_plan_cache_hit = False
    runtime._normal_bank_bytes_cached = BANK
    runtime.uses_cross_server_now = lambda: True
    runtime.replica_fp8_weights = ((torch.zeros(1, 1), torch.ones(1, 1)),)
    runtime._cross_publish_weight_version = 7
    runtime._cross_ready_slots = set()
    runtime._cross_ready_experts = {}
    runtime._cross_posted_pairs = {}
    runtime._cross_pending_batches = []
    runtime._cross_publish_payload_bytes = lambda slot: BANK
    runtime.stream = SimpleNamespace(wait_event=lambda event: None)
    return runtime, clock


def control_frame(runtime, clock, elapsed_ms, copied=0):
    window = runtime._normal_copy_price_events_start()
    clock.seconds += elapsed_ms / 1000
    runtime._normal_copy_price_events_finish(window, copied)
    return window


def copy_state(runtime, clock, *, work=None, event=None, context=CONTEXT, version=7):
    return dict(works=[work] if work is not None else [],
        transfers=((1, 2, 0), (0, 2, 2)), destination_banks=runtime.replica_fp8_weights,
        weight_version=version, posting_complete=True, completion_event=event,
        deadline=float("inf"), copy_cost_context=context,
        copy_cost_started_at=clock.seconds, copy_cost_plane="cross")


def test_zero_copy_sync_windows_charge_control_without_inflating_original_floor(measured_runtime):
    runtime, clock = measured_runtime
    original = dict(runtime.normal_admission)
    for index, elapsed in enumerate([0.2, 16.0] * 4):
        control_frame(runtime, clock, elapsed)
        costs = runtime._normal_admission_costs()
        assert costs["min_gain_ms"] == 0.488
        if index < 7:
            assert costs["control_ms"] == original["control_ms"]
    assert costs["control_ms"] == pytest.approx(32.4)
    assert runtime.normal_admission == original
    report = runtime._normal_frame_observations().report()
    assert report["accepted_control"] == 8 and report["accepted_copy"] == 0
    assert runtime._normal_measured_copy_price() is None


@pytest.mark.parametrize("reuse,context", [(True, CONTEXT), (False, ("different_shape",))])
def test_control_price_does_not_pool_plan_reuse_or_other_contexts(measured_runtime, reuse, context):
    runtime, clock = measured_runtime
    for _ in range(8):
        control_frame(runtime, clock, 2.0)
    runtime._normal_plan_cache_hit = reuse
    runtime._normal_frame_context = context
    for _ in range(8):
        control_frame(runtime, clock, 40.0)
    costs = runtime._normal_admission_costs()
    assert costs["min_gain_ms"] == 0.488
    assert costs["control_ms"] == pytest.approx(8.0 if reuse else 160.0)
    runtime._normal_frame_context = CONTEXT
    assert runtime._normal_admission_costs()["control_ms"] == pytest.approx(8.0)
    assert runtime._normal_frame_observations().report()["accepted_copy"] == 0


@pytest.mark.parametrize("hits,repetitions", [(0, 4), (4, 3), (8, 2), (10, 1)])
def test_control_cost_uses_observed_replan_budget_and_never_undercuts_profile(
        measured_runtime, hits, repetitions):
    runtime, clock = measured_runtime
    runtime.normal_stage_counters = dict(plan_cache_consensus=10, layout_cache_hit=hits)
    for _ in range(8):
        control_frame(runtime, clock, 2.0)
    runtime._normal_plan_cache_hit = True
    for _ in range(8):
        control_frame(runtime, clock, 0.2)
    assert runtime._normal_admission_costs()["control_ms"] == pytest.approx(
        2.0 * repetitions + 0.2 * (4 - repetitions))
    runtime.normal_admission["control_ms"] = 99.0
    assert runtime._normal_admission_costs()["control_ms"] == 99.0


@pytest.mark.parametrize("plan_samples,reuse_samples", [(7, 8), (8, 7), (8, 8)])
def test_horizon_charges_both_used_control_classes_only_after_both_qualify(
        measured_runtime, plan_samples, reuse_samples):
    runtime, clock = measured_runtime
    runtime.normal_stage_counters = dict(plan_cache_consensus=10, layout_cache_hit=10)
    for _ in range(plan_samples):
        control_frame(runtime, clock, 2.0)
    runtime._normal_plan_cache_hit = True
    for _ in range(reuse_samples):
        control_frame(runtime, clock, 5.0)
    costs = runtime._normal_admission_costs()
    expected = 17.0 if plan_samples == reuse_samples == 8 else 0.05
    assert costs["control_ms"] == pytest.approx(expected)
    assert costs["min_gain_ms"] == 0.488
    assert runtime.normal_admission["control_ms"] == 0.05


@pytest.mark.parametrize("deferred,transfers,copied,expected", [
    (False, 0, 0, 1), (False, None, None, 0), (False, 1, BANK, 0),
    (True, None, None, 1), (True, 1, BANK, 1)])
def test_sync_window_never_becomes_copy_evidence(measured_runtime, monkeypatch,
                                               deferred, transfers, copied, expected):
    runtime, clock = measured_runtime
    monkeypatch.setenv("PROBEEP_CROSS_SERVER_ASYNC", "1" if deferred else "0")
    runtime.normal_admission_report = None if transfers is None else dict(new_transfers=transfers)
    control_frame(runtime, clock, 16.0, copied)
    report = runtime._normal_frame_observations().report()
    assert report["accepted_control"] == expected and report["accepted_copy"] == 0
    assert runtime._normal_admission_costs()["min_gain_ms"] == 0.488


def test_control_window_freezes_context_and_phase_at_entry(measured_runtime):
    runtime, clock = measured_runtime
    window = runtime._normal_copy_price_events_start()
    runtime._normal_frame_context, runtime._normal_plan_cache_hit = ("next_layer",), True
    clock.seconds += 0.016
    runtime._normal_copy_price_events_finish(window, 0)
    context = runtime._normal_frame_observations().report()["contexts"][0]
    assert context["context"] == (CONTEXT, "plan")
    assert context["control"]["median_ms"] == pytest.approx(16.0)


def test_landed_copy_waits_for_work_and_event_then_observes_actual_received_bytes_once(measured_runtime):
    runtime, clock = measured_runtime
    calls, complete = [], SimpleNamespace(work=False, event=False)
    work = SimpleNamespace(is_completed=lambda: complete.work,
                           wait=lambda: calls.append("wait") or True)
    event = SimpleNamespace(query=lambda: complete.event)
    runtime.stream = SimpleNamespace(wait_event=lambda value: calls.append("wait_event"))
    state = copy_state(runtime, clock, work=work, event=event)
    runtime._cross_pending_batches = [state]
    assert runtime._reap_cross_server_publishes() == 0
    assert not calls and runtime._normal_frame_observations().report()["accepted_copy"] == 0
    complete.work = True
    assert runtime._reap_cross_server_publishes() == 0 and not calls
    assert runtime._normal_frame_observations().report()["accepted_copy"] == 0
    complete.event = True
    runtime._normal_frame_context = ("next_layer",)
    clock.seconds += 0.016
    assert runtime._reap_cross_server_publishes() == BANK
    assert calls == ["wait", "wait_event"]
    assert runtime._cross_ready_slots == {(1, 2)}
    assert runtime._reap_cross_server_publishes() == 0
    runtime._normal_observe_landed_copy(state, [(1, 2, 0, BANK)])
    report = runtime._normal_frame_observations().report()
    assert report["accepted_copy"] == 1
    assert report["contexts"][0]["context"] == (CONTEXT, "cross")
    assert report["contexts"][0]["copies"][0]["copied_bytes"] == BANK
    assert runtime._normal_frame_observations().copy_ms((CONTEXT, "cross"), BANK) is None


@pytest.mark.parametrize("defect", ["stale", "not_posted", "failed_work", "zero_receive", "unknown_context"])
def test_unqualified_retirement_never_fits_a_copy_frame(measured_runtime, defect):
    runtime, clock = measured_runtime
    work = SimpleNamespace(is_completed=lambda: True, wait=lambda: defect != "failed_work")
    state = copy_state(runtime, clock, work=work)
    if defect == "stale":
        state["weight_version"] = 6
    elif defect == "not_posted":
        state["posting_complete"] = False
    elif defect == "zero_receive":
        state["transfers"] = ((0, 2, 2),)
    elif defect == "unknown_context":
        state["copy_cost_context"] = None
    runtime._cross_pending_batches = [state]
    clock.seconds += 0.016
    if defect in ("not_posted", "failed_work"):
        with pytest.raises(RuntimeError):
            runtime._reap_cross_server_publishes()
    else:
        runtime._reap_cross_server_publishes()
    assert runtime._normal_frame_observations().report()["accepted_copy"] == 0
    assert runtime._normal_admission_costs()["min_gain_ms"] == 0.488


def test_qualified_copy_floor_uses_original_estimator_and_price_waits_for_eight(measured_runtime):
    runtime, clock = measured_runtime
    reference = FittedNoiseGate(window=32, min_samples=8)
    for index, elapsed in enumerate([0.2, 16.0] * 4):
        state = copy_state(runtime, clock)
        clock.seconds += elapsed / 1000
        runtime._confirm_completed_cross_server_works(state)
        runtime._normal_observe_landed_copy(state, [(1, 2, 0, BANK)])
        reference.record_frame(elapsed)
        assert runtime._normal_admission_costs()["min_gain_ms"] == pytest.approx(
            reference.floor_ms(fallback=0.488))
        if index < 7:
            assert runtime._normal_gate_copy_price("cross") is None
    assert runtime._normal_gate_copy_price("cross") is not None
    assert runtime._normal_frame_observations().copy_ms((CONTEXT, "cross"), BANK) == pytest.approx(8.1)
    assert runtime._normal_admission_costs()["min_gain_ms"] == pytest.approx(15.8)


def test_different_positive_copy_sizes_do_not_manufacture_noise(measured_runtime):
    runtime, clock = measured_runtime
    for _ in range(8):
        for copied, elapsed in [(BANK, 0.2), (BANK * 2, 16.0)]:
            state = copy_state(runtime, clock)
            clock.seconds += elapsed / 1000
            runtime._confirm_completed_cross_server_works(state)
            runtime._normal_observe_landed_copy(state, [(1, 2, 0, copied)])
    assert runtime._normal_admission_costs()["min_gain_ms"] == 0.488
    report = runtime._normal_frame_observations().report()
    assert report["accepted_copy"] == 16 and len(report["contexts"][0]["copies"]) == 2


@pytest.mark.parametrize("plane", ["intra", "cross"])
def test_adaptive_copy_price_cannot_leak_between_exact_demand_contexts(measured_runtime, plane):
    runtime, clock = measured_runtime
    runtime._normal_cross_server_active = plane == "cross"
    for _ in range(8):
        runtime._normal_accept_copy_cost(CONTEXT, plane, BANK, 4.0)
    assert runtime._normal_gate_copy_price(plane) == pytest.approx(4.0)
    assert runtime._normal_measured_copy_price() == pytest.approx(4.0)
    runtime._normal_frame_context = ("new_demand",)
    assert runtime._normal_gate_copy_price(plane) is None
    assert runtime._normal_measured_copy_price() is None
    assert runtime._normal_admission_costs()["min_gain_ms"] == 0.488
    runtime._normal_frame_context = CONTEXT
    assert runtime._normal_gate_copy_price(plane) == pytest.approx(4.0)


def test_late_landed_copy_prices_its_captured_context_not_current_next_layer(measured_runtime):
    runtime, clock = measured_runtime
    runtime._normal_cross_server_active = True
    for index in range(8):
        state = copy_state(runtime, clock)
        runtime._confirm_completed_cross_server_works(state)
        runtime._normal_frame_context = ("next_context",)
        clock.seconds += 0.004
        runtime._normal_observe_landed_copy(state, [(1, 2, 0, BANK)])
        assert runtime._normal_gate_copy_price("cross") is None
    runtime._normal_frame_context = CONTEXT
    assert runtime._normal_gate_copy_price("cross") == pytest.approx(4.0)


@pytest.mark.parametrize("copied,elapsed", [(0, 1.0), (None, 1.0), (-1, 1.0),
    (BANK, 0.0), (BANK, float("nan")), (BANK, float("inf"))])
def test_invalid_physical_copy_measurement_cannot_fit_price_or_floor(measured_runtime, copied, elapsed):
    runtime, _ = measured_runtime
    for _ in range(8):
        runtime._normal_accept_copy_cost(CONTEXT, "cross", copied, elapsed)
    assert runtime._normal_frame_observations().report()["accepted_copy"] == 0
    assert runtime._normal_gate_copy_price("cross") is None
    assert runtime._normal_admission_costs()["min_gain_ms"] == 0.488


@pytest.mark.parametrize("plane", [None, "mixed", ""])
def test_unknown_or_mixed_physical_plane_cannot_fit_either_link(measured_runtime, plane):
    runtime, _ = measured_runtime
    for _ in range(8):
        runtime._normal_accept_copy_cost(CONTEXT, plane, BANK, 4.0)
    assert runtime._normal_frame_observations().report()["accepted_copy"] == 0
    assert runtime._normal_gate_copy_price("intra") is None
    assert runtime._normal_gate_copy_price("cross") is None
    assert runtime._normal_admission_costs()["min_gain_ms"] == 0.488


@pytest.mark.parametrize("succeeds", [True, False])
def test_synchronous_publisher_observes_only_after_completed_transfer_call(
        measured_runtime, monkeypatch, succeeds):
    runtime, clock = measured_runtime
    monkeypatch.setenv("PROBEEP_CROSS_SERVER_ASYNC", "0")
    transfers = ((1, 2, 0),)
    runtime._global_cross_transfers = lambda: transfers
    runtime._cross_publish_bookkeeping = lambda **kwargs: None
    runtime._cross_publish_todo = lambda items, **kwargs: items
    calls = []

    def transfer(update, *, defer_wait, migration_batch):
        assert defer_wait is False and migration_batch is True
        assert update.transfers == list(transfers)
        assert runtime._normal_frame_observations().report()["accepted_copy"] == len(calls)
        clock.seconds += 0.004
        if not succeeds:
            raise RuntimeError("copy did not complete")
        calls.append("completed")

    runtime.transfer_weight_batch = transfer
    if succeeds:
        for _ in range(8):
            assert runtime._publish_cross_server_pairs(transfers) == BANK
        observations = runtime._normal_frame_observations()
        assert observations.report()["accepted_copy"] == 8
        assert observations.copy_ms((CONTEXT, "intra"), BANK) == pytest.approx(4.0)
        assert runtime._normal_gate_copy_price("intra") == pytest.approx(4.0)
        assert runtime._normal_admission_costs()["min_gain_ms"] == 0.488
    else:
        with pytest.raises(RuntimeError, match="copy did not complete"):
            runtime._publish_cross_server_pairs(transfers)
        assert runtime._normal_frame_observations().report()["accepted_copy"] == 0
        assert not runtime._cross_ready_slots


@pytest.mark.parametrize("transfers,expected", [
    (((1, 2, 0),), "intra"), (((3, 2, 0),), "cross"),
    (((1, 2, 0), (3, 2, 0)), None), ((), None)])
def test_publish_frame_only_has_a_priceable_plane_when_all_edges_share_one_link(
        measured_runtime, monkeypatch, transfers, expected):
    runtime, _ = measured_runtime
    runtime.world = 4
    monkeypatch.setenv("DEEPEP_RANKS_PER_SERVER", "2")
    assert runtime._cross_publish_cost_plane(transfers) == expected


def test_mixed_link_synchronous_publish_completes_bytes_and_ready_without_fitting_either_link(
        measured_runtime, monkeypatch):
    runtime, clock = measured_runtime
    runtime.world = 4
    monkeypatch.setenv("DEEPEP_RANKS_PER_SERVER", "2")
    monkeypatch.setenv("PROBEEP_CROSS_SERVER_ASYNC", "0")
    transfers = ((1, 2, 0), (3, 2, 0))
    runtime._global_cross_transfers = lambda: transfers
    runtime._cross_publish_bookkeeping = lambda **kwargs: None
    runtime._cross_publish_todo = lambda items, **kwargs: items
    calls = []

    def transfer(update, *, defer_wait, migration_batch):
        assert defer_wait is False and migration_batch is True
        assert update.transfers == list(transfers)
        clock.seconds += 0.004
        calls.append("completed")

    runtime.transfer_weight_batch = transfer
    for _ in range(8):
        assert runtime._publish_cross_server_pairs(transfers) == 2 * BANK
    assert len(calls) == 8 and runtime._cross_ready_slots == {(1, 2), (3, 2)}
    assert runtime._normal_frame_observations().report()["accepted_copy"] == 0
    assert runtime._normal_gate_copy_price("intra") is None
    assert runtime._normal_gate_copy_price("cross") is None
    assert runtime._normal_admission_costs()["min_gain_ms"] == 0.488
