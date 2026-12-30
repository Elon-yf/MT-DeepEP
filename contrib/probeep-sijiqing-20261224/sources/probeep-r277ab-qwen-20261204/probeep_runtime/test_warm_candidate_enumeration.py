"""Warm proposal enumeration never discounts authoritative admission prices."""

import copy
from collections import defaultdict
from types import SimpleNamespace

import pytest
import torch

from probeep_runtime import admission_policy
from probeep_runtime.group_admission import run_group_admission
from probeep_runtime.prefill_metadata import CrossReadinessMetadata
from probeep_runtime.replica_cache import ReplicaCache
from probeep_runtime.test_resident_cross_routing import _dynamic_cross_sync_fixture

COSTS = dict(
    ms_per_route=0.00021709311598291,
    transfer_ms=1.0149759999999999,
    control_ms=0.4880269986154805,
    min_gain_ms=0.4880269986154805,
    route_ms=8.8964859e-06,
    horizon=4,
    ranks_per_node=2,
)


class GroupProposalPlanner:
    """Model the actual cold group-price veto, without a device planner."""

    def __init__(self):
        self.calls = []

    def plan_counts(
        self, counts, rank, *, group_copy_rows, group_fixed_rows, group_alignment
    ):
        self.calls.append(
            dict(
                group_copy_rows=group_copy_rows,
                group_fixed_rows=group_fixed_rows,
                group_alignment=group_alignment,
            )
        )
        padded = lambda rows: (
            (rows + group_alignment - 1) // group_alignment * group_alignment
        )
        totals = counts.sum(0)
        experts = (totals > 0).nonzero().flatten().tolist()
        assert len(experts) == 2 and experts[0] // 2 == experts[1] // 2
        owner = experts[0] // 2
        destination = owner ^ 1
        relief = sum(
            padded(int(totals[expert])) - padded(int(totals[expert]) // 2)
            for expert in experts
        )
        # The native kernel enters its cold-price pruning only for a positive
        # copy hint. A ready-bank hint broadens enumeration; it grants no copy.
        enumerate_group = (
            group_copy_rows == 0 or relief - 2 * group_copy_rows - group_fixed_rows > 0
        )
        replicas = torch.full((4, 2), -1, dtype=torch.int32)
        assigned = torch.zeros((4, 4), dtype=torch.int32)
        assigned[owner, :2] = torch.tensor(
            [
                int(totals[expert]) // 2 if enumerate_group else int(totals[expert])
                for expert in experts
            ]
        )
        if enumerate_group:
            replicas[destination] = torch.tensor(experts)
            assigned[destination, 2:] = torch.tensor(
                [int(totals[expert]) // 2 for expert in experts]
            )
        slots = torch.full((4, 4), -1, dtype=torch.int32)
        slots[:, :2] = torch.arange(8, dtype=torch.int32).view(4, 2)
        slots[:, 2:] = replicas
        return dict(replica_expert=replicas, slot_expert=slots, slot_count=assigned)

    def ordinal(self, topk):
        return None

    def export_cached_state(self):
        return "fixture-current-counts-route-state"


def _fixture(monkeypatch):
    monkeypatch.setenv("PROBEEP_PLAN_TIMING", "0")
    monkeypatch.setenv("PROBEEP_PLAN_TRACE", "0")
    monkeypatch.setenv("PROBEEP_NORMAL_PREFETCH", "0")
    monkeypatch.setenv("PROBEEP_NORMAL_GATE_PERIOD", "1")
    monkeypatch.setenv("PROBEEP_CROSS_SERVER_PLAN_MODE", "python")
    monkeypatch.setenv("DEEPEP_RANKS_PER_SERVER", "2")
    value = _dynamic_cross_sync_fixture(monkeypatch)
    value.world, value.home, value.slots, value.rank = 4, 2, 4, 0
    value.tokens = 500
    value.selected = torch.tensor([[0, 1]] * value.tokens, dtype=torch.int64)
    value.routed = torch.full_like(value.selected, -999)
    value.counts = torch.tensor([[500, 500, 0, 0, 0, 0, 0, 0]] * 4, dtype=torch.int32)
    value.replicas = torch.empty((4, 2), dtype=torch.int32)
    value.route_map = torch.arange(16)
    value.cache = ReplicaCache(4, 2, 2)
    value.cache.commit(value.cache.prepare([[-1, -1], [0, 1], [-1, -1], [-1, -1]], 0))
    value.placement_generation, value.placement_version = value.cache.generation, 0
    # The simulated source is rank zero; only rank one owns these copy events.
    value._cross_ready_slots = set()
    value._cross_ready_experts = {}
    value.normal_cross_server_enabled = True
    value.normal_cross_server_trace = False
    value.normal_admission = dict(COSTS)
    value._normal_admission_costs = lambda: value.normal_admission
    value.normal_alignment = 256
    value.normal_admission_search = None
    value.normal_group_admission_search = run_group_admission
    owner = CrossReadinessMetadata(4, 8, 2, 2, "cpu", 0)
    with monkeypatch.context() as scope:
        def gather(gathered, local, group):
            gathered.copy_(local.repeat(4))
            gathered.view(4,-1)[1,8:12] = torch.tensor([0,0,1,0],dtype=torch.int32)
        scope.setattr(torch.distributed, "all_gather_into_tensor", gather)
        value._cross_global_ready_experts = owner.collect(
            value.counts[0], value.counts, None, source_rows=value.tokens)
    value.cross_readiness_metadata = owner
    value.gpu_replica_cache = value.normal_prefetch_cache = None
    value._normal_cross_deferred_registered = False
    value.planner_extension = SimpleNamespace(owner_group_costed=True)
    value.planner = GroupProposalPlanner()
    value.dynamic_plan_calls = value.normal_gate_shared_plan_reuse_calls = 0
    value.normal_counts_gate_enabled = False
    value.normal_stage_counters = defaultdict(int)
    value._plan_marks, value.fixed_planner = None, False
    value._normal_gate_counts_ready = True
    value._normal_gate_planner_topk = value.selected
    value._cross_server_enabled_now = value.uses_cross_server_now = lambda: True
    # Isolate proposal eligibility; retain the real Python cross fill and the
    # entire authoritative selector, cache preparation, commit and routing path.
    value._derive_cross_server_requests = lambda rows, counts: rows
    return value


def test_physical_ready_group_reaches_full_price_admission_and_routes_immediately(
    monkeypatch,
):
    value = _fixture(monkeypatch)
    assert admission_policy.gate_has_ready_replicas(value)
    original_costs = copy.deepcopy(value.normal_admission)
    priced_calls = []
    actual_select = value.normal_group_admission_search

    def observe(state):
        priced_calls.append(copy.deepcopy(state))
        return actual_select(state)

    value.normal_group_admission_search = observe
    value._plan_impl(native_only=True)
    hint = value.planner.calls[-1]
    assert value.sync_weights(0, replicas_host=value._cross_plan_replicas_host) == 0
    # A zero proposal hint must never alter final cold-copy/control/floor prices.
    assert len(priced_calls) == 1
    priced = priced_calls[0]
    assert priced["transfer_ms"] == COSTS["transfer_ms"]
    assert priced["ms_per_route"] == COSTS["ms_per_route"]
    assert priced["control_ms"] == COSTS["control_ms"]
    assert priced["min_gain_ms"] == COSTS["min_gain_ms"]
    assert priced["horizon"] == 4
    assert value.normal_admission == original_costs
    assert hint["group_copy_rows"] == 0, (
        "ready group was vetoed at the cold-copy proposal price"
    )
    assert hint["group_fixed_rows"] == pytest.approx(
        (COSTS["control_ms"] + COSTS["min_gain_ms"]) / (COSTS["ms_per_route"] * 4)
    )
    report = value.normal_admission_report
    assert set(map(tuple, report["admitted_pairs"])) == {(1, 0), (1, 1)}
    assert report["new_transfers"] == 0
    assert any(not resident for _, _, _, resident in report["candidates"]), (
        "cold controls missing"
    )
    assert all(decision["resident"] for decision in report["decisions"])
    assert not value._normal_cross_deferred_registered
    routes = value.normal_route_ids()
    assert (routes // value.slots == 0).all()  # owner source fills its own quota
    value.rank = 1
    assert value._route_resident_cross_layout(value.selected)
    routes = value.normal_route_ids()
    assert ((routes == 6) | (routes == 7)).all()  # replica source uses this ready bank immediately
    physical = torch.tensor(
        [
            expert
            for rank, row in enumerate(value.cache.residents)
            for expert in [rank * 2, rank * 2 + 1, *row]
        ]
    )
    torch.testing.assert_close(physical[routes], value.selected)


@pytest.mark.parametrize(
    "fault",
    [
        "missing_stamp",
        "wrong_expert",
        "stale_version",
        "stale_generation",
        "pending_weights",
    ],
)
def test_unverified_warm_bank_preserves_cold_proposal_price(monkeypatch, fault):
    value = _fixture(monkeypatch)
    if fault == "missing_stamp":
        value._cross_global_ready_experts.clear()
    elif fault == "wrong_expert":
        value._cross_global_ready_experts = {(1, 2): (1, 0), (1, 3): (0, 0)}
    elif fault == "stale_version":
        value._cross_global_ready_experts = {(1, 2): (0, 1), (1, 3): (1, 1)}
    elif fault == "stale_generation":
        value.placement_generation += 1
    else:
        value.normal_weight_pending_update = object()
    assert not admission_policy.gate_has_ready_replicas(value)
    value._plan_impl(native_only=True)
    hint = value.planner.calls[-1]
    assert hint["group_copy_rows"] == pytest.approx(
        COSTS["transfer_ms"] / (COSTS["ms_per_route"] * 4)
    )
    assert value.normal_admission == COSTS
    assert (value.replicas[1] == -1).all()


@pytest.mark.parametrize("current_experts", [[2, 3], [4, 5]])
def test_previous_hotspot_ready_bank_cannot_discount_new_cold_proposal(
    monkeypatch, current_experts
):
    value = _fixture(monkeypatch)
    previous_residents = value.cache.residents
    value.selected.copy_(torch.tensor([current_experts] * value.tokens))
    value.counts.zero_()
    value.counts[:, current_experts] = value.tokens
    value._normal_gate_planner_topk = value.selected
    # Old physical banks are genuinely ready; their experts have zero demand.
    assert admission_policy.gate_has_ready_replicas(value)
    assert all(value.counts[:, expert].sum() == 0 for expert in (0, 1))
    value._plan_impl(native_only=True)
    hint = value.planner.calls[-1]
    assert hint["group_copy_rows"] == pytest.approx(
        COSTS["transfer_ms"] / (COSTS["ms_per_route"] * 4)
    ), "an unrelated old warm bank disabled current cold proposal pricing"
    assert value.cache.residents == previous_residents
    assert value.normal_admission == COSTS
    assert not ((value.replicas == 0) | (value.replicas == 1)).any()


def test_out_of_domain_ready_expert_is_not_a_current_demand_certificate(monkeypatch):
    value = _fixture(monkeypatch)
    assert admission_policy.gate_has_ready_replicas(value)
    assert not admission_policy.gate_has_ready_replicas(value, expert_demand=[])
