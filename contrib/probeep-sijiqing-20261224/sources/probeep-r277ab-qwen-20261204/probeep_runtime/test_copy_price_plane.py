"""The gate's copy price is per plane, because the two planes are two links.

`_normal_gate_copy_ms` was one scalar.  Whichever plane happened to finish a
migration window last set the price for the *next* decision on either plane, so
a same-node window (~0.44 ms for one 24 MiB bank) priced a cross-rack publish
whose measured link term is 1.015 ms on the 2p1d pair.  The observable damage:
`break_even_routes` came out 6511 on the c1 hotspot cell, which is 0.437 ms of
copy price, when the same formula at the honest link price demands 9171 routes.

`None` is the correct answer for a plane that has not been measured yet: the
cost surface then charges its own measured link term instead of borrowing the
other plane's sample.
"""
from __future__ import annotations

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from probeep_runtime.musa_experts import MusaExpertRuntime

BANK = 25_171_968  # bytes per FP8 expert bank, frozen world16 profile
INTRA_MS = 0.44
CROSS_MS = 1.015


CONTEXT = (16, 16, 32, 1812, "same_actual_demand")


def _runtime(*, cross: bool) -> MusaExpertRuntime:
    from probeep_runtime.frame_observations import QualifiedFrameCosts

    runtime = MusaExpertRuntime.__new__(MusaExpertRuntime)
    runtime._normal_cross_server_active = cross
    runtime._normal_frame_context = CONTEXT
    runtime._normal_frame_costs = QualifiedFrameCosts(window=32, min_samples=8)
    runtime._normal_bank_bytes = lambda: BANK
    return runtime


def _qualified_frames(runtime, plane, elapsed, copied=BANK, count=8):
    for _ in range(count):
        runtime._normal_accept_copy_cost(CONTEXT, plane, copied, elapsed)


def test_intra_window_does_not_price_the_cross_plane() -> None:
    runtime = _runtime(cross=False)
    _qualified_frames(runtime, "intra", INTRA_MS)
    assert runtime._normal_measured_copy_price() == INTRA_MS
    assert runtime._normal_gate_copy_price("intra") == INTRA_MS
    assert runtime._normal_gate_copy_price("cross") is None


def test_unmeasured_cross_plane_stays_none_so_the_surface_prices_the_link() -> None:
    runtime = _runtime(cross=True)
    assert runtime._normal_measured_copy_price() is None
    assert runtime._normal_gate_copy_price("cross") is None


def test_cross_window_prices_only_the_cross_plane() -> None:
    runtime = _runtime(cross=True)
    _qualified_frames(runtime, "cross", CROSS_MS)
    assert runtime._normal_measured_copy_price() == CROSS_MS
    assert runtime._normal_gate_copy_price("cross") == CROSS_MS
    assert runtime._normal_gate_copy_price("intra") is None


def test_copy_counts_are_per_plane() -> None:
    runtime = _runtime(cross=False)
    _qualified_frames(runtime, "intra", INTRA_MS, copied=2 * BANK)
    assert runtime._normal_gate_copies("intra") == 2.0
    assert runtime._normal_gate_copies("cross") == 0.0


def test_deferred_cross_publish_is_not_sampled() -> None:
    runtime = _runtime(cross=True)
    runtime.normal_stage_counters = {}
    for _ in range(8):
        # Posted endpoint bytes are not evidence of a successful Work retirement.
        runtime._normal_observe_landed_copy(dict(posting_complete=True,
            works_confirmed=False, copy_cost_context=CONTEXT,
            copy_cost_started_at=0.0, copy_cost_plane="cross"), [(1, 2, 0, BANK)])
    assert runtime._normal_measured_copy_price() is None
    assert runtime._normal_gate_copy_price("cross") is None
    report = runtime._normal_frame_observations().report()
    assert report["accepted_copy"] == 0 and report["accepted_control"] == 0
    assert runtime.normal_stage_counters == {}


def test_a_landed_cross_copy_is_sampled_once_the_publish_is_reaped(monkeypatch) -> None:
    from types import SimpleNamespace
    import pytest
    import torch
    from probeep_runtime import musa_experts

    runtime = _runtime(cross=True)
    runtime.rank, runtime.home = 1, 2
    runtime.replica_fp8_weights = ((torch.zeros(1, 1), torch.ones(1, 1)),)
    runtime._cross_publish_weight_version = 0
    runtime._cross_ready_slots, runtime._cross_ready_experts = set(), {}
    runtime._cross_publish_payload_bytes = lambda slot: BANK
    clock = SimpleNamespace(now=1.0)
    monkeypatch.setattr(musa_experts, "time", SimpleNamespace(monotonic=lambda: clock.now))
    for index in range(8):
        state = dict(posting_complete=True, weight_version=0,
            destination_banks=runtime.replica_fp8_weights, transfers=((1, 2, 0),),
            works=[SimpleNamespace(is_completed=lambda: True, wait=lambda: True)],
            deadline=float("inf"), copy_cost_context=CONTEXT,
            copy_cost_started_at=clock.now, copy_cost_plane="cross")
        runtime._cross_pending_batches = [state]
        clock.now += CROSS_MS / 1000
        assert runtime._reap_cross_server_publishes() == BANK
        assert state["works_confirmed"] and state["copy_cost_observed"]
        assert runtime._reap_cross_server_publishes() == 0
        if index < 7:
            assert runtime._normal_measured_copy_price() is None
    assert runtime._normal_measured_copy_price() == pytest.approx(CROSS_MS)
    report = runtime._normal_frame_observations().report()
    assert report["accepted_copy"] == 8 and report["accepted_control"] == 0
    assert report["contexts"][0]["context"] == (CONTEXT, "cross")
    assert report["contexts"][0]["copies"][0]["copied_bytes"] == BANK
    assert report["contexts"][0]["copies"][0]["source"] == "qualified_positive_bytes_copy_elapsed_ms"


def test_each_physical_plane_needs_eight_qualified_frames_of_its_own():
    runtime = _runtime(cross=True)
    _qualified_frames(runtime, "intra", INTRA_MS, count=7)
    _qualified_frames(runtime, "cross", CROSS_MS, count=1)
    assert runtime._normal_gate_copy_price("intra") is None
    assert runtime._normal_gate_copy_price("cross") is None
    _qualified_frames(runtime, "intra", INTRA_MS, count=1)
    assert runtime._normal_gate_copy_price("intra") == INTRA_MS
    assert runtime._normal_gate_copy_price("cross") is None
    _qualified_frames(runtime, "cross", CROSS_MS, count=7)
    assert runtime._normal_gate_copy_price("cross") == CROSS_MS
    assert runtime._normal_frame_observations().floor_ms((CONTEXT, "intra"), 0.488) == 0.488
    assert runtime._normal_frame_observations().floor_ms((CONTEXT, "cross"), 0.488) == 0.488

def _world16_surface() -> dict:
    import json

    root = pathlib.Path(__file__).resolve().parents[3]
    profile = json.loads(
        (root / "tools" / "normal_admission_profile_world16_slots32.json").read_text())
    from probeep_runtime import normal_admission

    return normal_admission.surface_for_world(profile, 16, 16)["costs"]


def test_cross_plane_pays_the_cross_link_term_not_the_local_one() -> None:
    from probeep_runtime import admission_policy

    surface = _world16_surface()
    intra = admission_policy.Costs.from_surface(surface, plane="intra")
    cross = admission_policy.Costs.from_surface(surface, plane="cross")
    assert intra.copy_price == surface["transfer_ms_local"]
    assert cross.copy_price == surface["transfer_ms"]
    assert cross.copy_price - intra.copy_price == (
        surface["transfer_ms"] - surface["transfer_ms_local"])


def test_the_c1_break_even_was_6511_only_because_the_plane_was_wrong() -> None:
    """Pinned to the cell that produced the number the ticket debates.

    c1 hotspot refused with `credible_routes 1700 < break_even 6511`.  6511 is
    the *same-node* price; the cross link demands 8179, so the gate was already
    more permissive than the link it was judging and still refused.
    """
    from probeep_runtime import admission_policy

    surface = _world16_surface()
    intra = admission_policy.Costs.from_surface(surface, plane="intra")
    cross = admission_policy.Costs.from_surface(surface, plane="cross")
    assert round(intra.break_even_routes) == 6511
    assert round(cross.break_even_routes) == 8179
