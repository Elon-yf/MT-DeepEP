"""Real cached cross-route helper: completed copies must become usable safely."""

import contextlib
import json
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist

from probeep_runtime.musa_experts import MusaExpertRuntime
from probeep_runtime.replica_cache import ReplicaCache


def runtime():
    value = MusaExpertRuntime.__new__(MusaExpertRuntime)
    value.world, value.home, value.slots, value.rank = 2, 2, 3, 0
    value.device = torch.device("cpu")
    value.cache = ReplicaCache(2, 2, 1)
    value.cache.commit(value.cache.prepare([[2], [-1]], weight_version=0))
    value.placement_generation = value.cache.generation
    value.placement_version = 0
    value.tokens = 3
    value.selected = torch.tensor([[2, 0], [2, -1], [2, 3]], dtype=torch.int64)
    value.topk = value.selected.shape[1]
    value.routed = torch.full_like(value.selected, -999)
    value._normal_cross_server_active = True
    value._normal_cross_admitted = None
    value._normal_cross_has_choices = False
    value._cross_ready_slots = {(0, 2)}
    value._cross_ready_experts = {}
    value._cross_ready_version = 0
    value._cross_posted_pairs = {}
    value._cross_pending_batches = []
    value._cross_published_total = 0
    value.metadata = None
    value.reuse_metadata = value._reuse_cpu_vote = None
    value._normal_plan_cache_vote = torch.empty(1, dtype=torch.int32, device=value.device)
    value.normal_route_ns = dict(owner=0, slots=0, cached=0, map=0)
    return value


@pytest.mark.xfail(strict=True, reason="cross admission prices origin counts instead of execution rows")
def test_cross_admission_rows_match_actual_uniform_router():
    value = MusaExpertRuntime.__new__(MusaExpertRuntime)
    value.world, value.home, value.slots = 16, 16, 32
    value.device = torch.device("cpu")
    experts = [0, 1, 2, 3, 128, 129, 130, 131]
    topk = torch.tensor([experts] * 906)
    requested = [[-1] * 16 for _ in range(16)]
    table = torch.full((256, 2), -1, dtype=torch.int32)
    table[:, 0] = torch.arange(256) // 16 * 32 + torch.arange(256) % 16
    count = torch.ones(256, dtype=torch.int64)
    for expert in experts:
        destination = (9 + expert) if expert < 128 else (1 + expert - 128)
        requested[destination][0] = expert
        table[expert, 1] = destination * 32 + 16
        count[expert] = 2
    value._normal_cross_route_choices, value._normal_cross_route_counts = table, count
    demand = [[906 if expert in experts else 0 for expert in range(256)] for _ in range(16)]
    assigned, _ = value._normal_cross_assigned(requested, demand)
    actual = torch.zeros(512, dtype=torch.int64)
    for rank in range(16):
        value.rank = rank
        routes = torch.empty_like(topk)
        value._route_normal_cross_choices(topk, routes)
        actual += torch.bincount(routes.flatten(), minlength=512)
    for destination, row in enumerate(requested):
        if row[0] >= 0:
            assert assigned[destination][16] == int(actual[destination * 32 + 16])


@pytest.mark.xfail(strict=True, reason="sparse cohort candidate rows must match actual physical execution")
def test_sparse_cohort_pricing_matches_actual_execution_rows():
    value = MusaExpertRuntime.__new__(MusaExpertRuntime)
    value.rank, value.world, value.home, value.slots, value.device = 0, 16, 16, 32, torch.device("cpu")
    topk = torch.tensor([[128 if token % 2 == 0 else 136, *range(129, 136)]
                         for token in range(128)])
    table = torch.full((256, 2), -1, dtype=torch.int32)
    table[:, 0] = torch.arange(256) // 16 * 32 + torch.arange(256) % 16
    table[128, 1] = 16
    count = torch.ones(256, dtype=torch.int64)
    count[128] = 2
    value._normal_cross_route_choices, value._normal_cross_route_counts = table, count
    routes = torch.empty_like(topk)
    value._route_normal_cross_choices(topk, routes)
    routed = routes[topk == 128]
    requested = [[-1] * 16 for _ in range(16)]
    requested[0][0] = 128
    demand = [[0] * 256 for _ in range(16)]
    demand[0] = torch.bincount(topk.flatten(), minlength=256).tolist()
    assigned, _ = value._normal_cross_assigned(requested, demand)
    assert assigned[0][16] == int((routed == table[128, 1]).sum())


def test_cross_choice_keeps_owner_groups_under_topk_column_permutation():
    from musa_normal_group_check import guard_reference
    value = MusaExpertRuntime.__new__(MusaExpertRuntime)
    value.home, value.device = 16, torch.device("cpu")
    topk = torch.tensor([[0, 128, 1, 129, 2, 130, 3, 131]] * 227)
    table = torch.full((256, 2), -1, dtype=torch.int32)
    table[:, 0] = torch.arange(256) // 16 * 32 + torch.arange(256) % 16
    count = torch.ones(256, dtype=torch.int64)
    for expert in (0, 1, 2, 3, 128, 129, 130, 131):
        destination = 1 if expert < 16 else 9
        table[expert, 1] = destination * 32 + 16 + expert % 16
        count[expert] = 2
    value._normal_cross_route_choices, value._normal_cross_route_counts = table, count
    order = torch.tensor([0, 2, 4, 6, 1, 3, 5, 7])
    for rank in range(16):
        value.rank = rank
        routes = torch.empty_like(topk)
        grouped = torch.empty_like(topk)
        value._route_normal_cross_choices(topk, routes)
        value._route_normal_cross_choices(topk[:, order], grouped)
        assert torch.equal(grouped, routes[:, order])
        for ids, planned in zip(topk.tolist(), routes.tolist()):
            # The independent existing guard uses the supplied physical stride.
            remapped = [r // 32 * 20 + r % 32 for r in planned]
            assert guard_reference(ids, remapped) == remapped
        assert bool(((routes // 32) != topk // 16).any())


def assert_same_experts(value, routes):
    physical_expert = torch.tensor([0, 1, 2, 2, 3, -1])
    valid = value.selected >= 0
    torch.testing.assert_close(physical_expert[routes[valid]], value.selected[valid])
    assert (routes[~valid] == -1).all()


def test_full_publish_budget_still_allows_replacing_a_slot(monkeypatch):
    monkeypatch.setenv("PROBEEP_CROSS_SERVER_MAX_PAIRS", "1")
    value = runtime()
    value._cross_ready_version = 0
    value._cross_posted_pairs = {(0, 2): (2, 0)}
    assert value._cross_publish_todo(((0, 2, 2),)) == []
    assert value._cross_publish_todo(((0, 2, 3),)) == [(0, 2, 3)]


@pytest.mark.parametrize("ranks_per_server", [1, 2], ids=["remote", "local"])
def test_only_commonly_published_slots_enter_distributed_routes(monkeypatch, ranks_per_server):
    from probeep_runtime.admission_policy import gate_has_ready_replicas
    monkeypatch.setenv("DEEPEP_RANKS_PER_SERVER", str(ranks_per_server))
    for rank in (0, 1):
        value = runtime()
        value.rank = rank
        value.normal_cross_server_enabled = True
        value.cross_readiness_metadata = object()
        if rank == 0:
            value._cross_ready_experts[(0, 2)] = (2, 0)
        for snapshot, expected in [({}, False), ({(0, 2): (2, 0)}, True),
                                   ({(0, 2): (2, 1)}, False), ({}, False)]:
            value._cross_global_ready_experts = snapshot
            assert value._route_resident_cross_layout(value.selected) is expected
            assert bool((value.normal_route_ids() == 2).any()) is expected
            assert gate_has_ready_replicas(value) is expected
            assert_same_experts(value, value.normal_route_ids())


def test_two_owner_locality_keeps_every_slot_quota_and_bf16_partials(monkeypatch):
    monkeypatch.setenv("DEEPEP_RANKS_PER_SERVER", "2")
    v = runtime()
    v.world, v.home, v.slots, v.tokens, v.topk = 4, 4, 8, 12, 4
    v.cache = ReplicaCache(4, 4, 4)
    layout = [[-1]*4, [1,0,-1,-1], [-1]*4, [8,9,-1,-1]]
    v.cache.commit(v.cache.prepare(layout, weight_version=0))
    v.placement_generation = v.cache.generation
    v.selected = torch.tensor([[0,8,9,1],[9,1,0,8]]*6)
    v.routed = torch.empty_like(v.selected)
    v._cross_global_ready_experts = {(d,4+j):(e,0) for d,row in enumerate(layout)
                                     for j,e in enumerate(row) if e >= 0}
    v.normal_admission_report = {"row_geometry_proof":"dense_distinct_topk_complete_pool"}
    lookup = torch.tensor([e for d,row in enumerate(layout) for e in (*range(d*4,d*4+4),*row)])
    hist = []
    for geometry in (None, (4,(12,)*4)):
        v._normal_layout_group_rows_key = geometry
        counts = torch.zeros(32, dtype=torch.long)
        for src in range(4):
            v.rank = src
            assert v._route_resident_cross_layout(v.selected)
            routes = v.normal_route_ids()
            assert torch.equal(lookup[routes],v.selected)
            destinations = routes//8
            for owner in (0,2):
                block = destinations[v.selected//4 == owner].view(12,2)
                assert (block[:,0] == block[:,1]).all()
                assert (block//2 == owner//2).all()
                if geometry and src//2 == owner//2:
                    assert (block == src).all()
            counts += routes.flatten().bincount(minlength=32)
        hist.append(counts)
    assert torch.equal(*hist)


def test_ready_slot_must_match_the_requested_expert_and_weight_version():
    value = runtime()
    value._cross_ready_experts[(0, 2)] = (2, 0)
    assert value._cross_slot_ready(0, 2, expert=2, weight_version=0)
    assert not value._cross_slot_ready(0, 2, expert=3, weight_version=0)
    assert not value._cross_slot_ready(0, 2, expert=2, weight_version=1)


def test_device_ready_mask_rejects_replaced_expert_and_stale_version():
    value = runtime()
    value._cross_ready_experts[(0, 2)] = (2, 0)
    placement = torch.tensor([[3], [-1]], dtype=torch.int32)
    assert not value._cross_ready_mask_device(placement).any()
    placement[0, 0] = 2
    assert value._cross_ready_mask_device(placement).tolist() == [[True], [False]]
    value._cross_ready_experts[(0, 2)] = (3, 0)
    assert not value._cross_ready_mask_device(placement).any()
    value.cache.weight_version = 1
    placement[0, 0] = 3
    assert not value._cross_ready_mask_device(placement).any()


def test_publish_budget_limits_new_slots_but_reuses_existing_slot(monkeypatch):
    monkeypatch.setenv("PROBEEP_CROSS_SERVER_MAX_PAIRS", "2")
    value = runtime()
    value._cross_ready_version = 0
    value._cross_posted_pairs = {(0, 2): (2, 0)}
    assert value._cross_publish_todo(((0, 2, 3), (1, 2, 0))) == [
        (0, 2, 3), (1, 2, 0)]
    value._cross_posted_pairs[(1, 2)] = (0, 0)
    assert value._cross_publish_todo(((0, 2, 3), (1, 2, 1))) == [
        (0, 2, 3), (1, 2, 1)]


def test_deferred_publish_preserves_plan_and_consumes_only_ready_replica(monkeypatch, capsys):
    monkeypatch.setenv("PROBEEP_CROSS_SERVER_ASYNC", "1")
    monkeypatch.setenv("PROBEEP_CROSS_SERVER_MAX_PAIRS", "1")
    monkeypatch.setenv("DEEPEP_RANKS_PER_SERVER", "1")
    value = runtime()
    value.cache = ReplicaCache(2, 2, 1)
    update = value.cache.prepare([[2], [-1]], weight_version=0)
    value.cache.commit(update)
    value.placement_generation = value.cache.generation
    value._cross_ready_slots.clear()
    value._cross_ready_version = -1
    value._cross_pending_batches = []
    value._normal_cross_deferred_posts = 0
    value.pending_requests = []
    value.normal_cross_server_trace = True
    value.uses_cross_server_now = lambda: True
    value.metadata = None
    value.fp8_weights = None
    value.fp8_transfer_storage = None
    value.home_fp8_weights = ((torch.zeros((2, 4), dtype=torch.uint8),
                               torch.zeros((2, 1))),)
    replica = torch.zeros((1, 4), dtype=torch.uint8), torch.zeros((1, 1))
    value.replica_fp8_weights = (replica,)
    value.fp8_transfer_banks = (value.home_fp8_weights, value.replica_fp8_weights)
    value.normal_bank_binding = SimpleNamespace(check=lambda runtime: None,
                                               before_write=lambda runtime, **kw: None)
    waited = []
    value.stream = SimpleNamespace(wait_event=waited.append)
    value.normal_cross_migration_stream = object()
    signal = SimpleNamespace(work=False, event=False)
    event = SimpleNamespace(record=lambda stream: None, query=lambda: signal.event)
    monkeypatch.setattr(torch, "musa", SimpleNamespace(
        stream=lambda stream: contextlib.nullcontext(), Event=lambda: event), raising=False)
    gathers, posts = [], []

    def gather(output, source, *, group):
        gathers.append(source.tolist())
        assert source.dtype == torch.int32, "no second arity gather"
        output.view(value.world, -1)[0].copy_(source)

    def post(operations):
        posts.append([(op.op, op.peer) for op in operations])
        return [SimpleNamespace(is_completed=lambda: signal.work, wait=lambda: True)] * len(operations)

    monkeypatch.setattr(dist, "all_gather_into_tensor", gather)
    monkeypatch.setattr(dist, "batch_isend_irecv", post)
    assert value._join_cross_server_publish(update) == 0
    assert gathers == posts == []
    assert value.post_normal_cross_migration() == 0
    assert len(gathers) == len(posts) == 1
    assert gathers[0][:3] == [0, 2, 2]
    assert posts[0] == [(dist.irecv, 1)] * 2 + [(dist.isend, 1)] * 2

    assert not value._route_resident_cross_layout(value.selected)
    assert not (value.normal_route_ids() == 2).any()
    signal.work = True
    assert value._reap_cross_server_publishes() == 0
    assert not value._route_resident_cross_layout(value.selected)
    replica[0][0].fill_(13)
    replica[1][0].fill_(2.0)
    signal.event = True
    assert value._reap_cross_server_publishes() == 8
    assert waited == [event]
    assert value._route_resident_cross_layout(value.selected)
    routes = value.normal_route_ids()
    assert_same_experts(value, routes)
    consumed = replica[0][routes[routes == 2] - value.home].float() * replica[1][0]
    assert consumed.numel() > 0 and torch.all(consumed == 26)
    assert value._reap_cross_server_publishes() == 0
    value._join_cross_server_publish(update)
    assert value.post_normal_cross_migration() == 0
    assert len(gathers) == 2 and len(posts) == 1, "do not send a committed pair twice"
    records = [json.loads(line.split(" ", 1)[1])
               for line in capsys.readouterr().out.splitlines()
               if line.startswith("SGLANG_CROSS_SERVER_COPY ")]
    assert len(records) == 1 and records[0]["bytes"] == 8 and records[0]["deferred"]


@pytest.mark.parametrize("ranks_per_server", [1, 2], ids=["cross_node", "same_node"])
def test_copy_completion_enables_cached_routes_without_replanning(monkeypatch, ranks_per_server):
    monkeypatch.setenv("DEEPEP_RANKS_PER_SERVER", str(ranks_per_server))
    value = runtime()
    assert not value._route_resident_cross_layout(value.selected)
    owner = value.normal_route_ids()
    assert not (owner == 2).any()
    assert_same_experts(value, owner)
    # This tuple is published only after the existing synchronous batch returns.
    value._cross_ready_experts[(0, 2)] = (2, 0)
    assert value._route_resident_cross_layout(value.selected)
    torch.testing.assert_close(value.normal_route_ids(), torch.tensor([[2, 0], [3, -1], [2, 4]]))
    assert_same_experts(value, value.normal_route_ids())
    pointer = value._resident_cross_choice_table.data_ptr()
    value.selected.copy_(torch.tensor([[0, 2], [-1, 2], [3, 2]]))
    assert value._route_resident_cross_layout(value.selected)
    assert value._resident_cross_choice_table.data_ptr() == pointer
    assert_same_experts(value, value.normal_route_ids())
    assert (value.routed == 2).any(), "the published replica must actually receive routes"


@pytest.mark.parametrize("ranks_per_server", [1, 2], ids=["cross_node", "same_node"])
def test_sync_cache_hit_refreshes_routes_when_publication_completes(
    monkeypatch, ranks_per_server
):
    monkeypatch.setenv("DEEPEP_RANKS_PER_SERVER", str(ranks_per_server))
    value = runtime()
    value.normal_prefetch_cache = None
    value.normal_stage_counters = {}
    value._planner_topk = lambda: value.selected
    value.counts = torch.tensor([[0, 0, 3, 0], [1, 0, 0, 1]], dtype=torch.int32)
    value.normal_placement = {"replica_expert": torch.tensor([[2], [-1]])}
    placement = value.normal_placement
    counts = value.counts.clone()
    generation, version = value.cache.generation, value.cache.weight_version
    residents = value.cache.residents
    value.plan = lambda **kwargs: pytest.fail("cached placement replanned")
    value.transfer_weights = lambda *args, **kwargs: pytest.fail("cached weights recopied")
    value.transfer_weight_batch = lambda *args, **kwargs: pytest.fail("cached weights posted")
    value.normal_cross_server_trace = False
    value._cross_publish_weight_version = version
    value.replica_fp8_weights = ((torch.zeros((1, 4), dtype=torch.uint8),
                                 torch.ones((1, 1))),)
    signal = SimpleNamespace(complete=False)
    event = SimpleNamespace(query=lambda: signal.complete)
    waits = []
    value.stream = SimpleNamespace(wait_event=waits.append)
    value._cross_pending_batches = [dict(
        posting_complete=True, destination_banks=value.replica_fp8_weights,
        weight_version=version, transfers=((0, 2, 2),),
        works=[SimpleNamespace(is_completed=lambda: signal.complete, wait=lambda: True)],
        completion_event=event, deadline=float("inf"))]

    def cached_sync():
        value._normal_plan_cache_hit = True
        assert value.sync_weights(version, collect_migration_bytes=True) == 0
        assert value._normal_plan_cache_hit is False
        assert value.normal_placement is placement
        torch.testing.assert_close(value.counts, counts)
        assert value.cache.residents is residents
        assert (value.cache.generation, value.cache.weight_version) == (generation, version)
        return value.normal_route_ids()

    pending_routes = cached_sync()
    assert not (pending_routes == 2).any()
    assert_same_experts(value, pending_routes)
    assert waits == [] and value._cross_ready_experts == {}

    signal.complete = True
    ready_routes = cached_sync()
    assert (ready_routes == 2).any(), "completed publication must become usable on a cache hit"
    assert_same_experts(value, ready_routes)
    assert waits == [event]
    assert value._cross_ready_experts == {(0, 2): (2, version)}
    assert value._cross_pending_batches == []

    value._cross_ready_experts[(0, 2)] = (2, version + 1)
    value.selected.copy_(torch.tensor([[3, 2], [0, -1], [2, 1]]))
    stale_routes = cached_sync()
    assert not (stale_routes == 2).any(), "a stale completion must revoke the cached choice"
    assert_same_experts(value, stale_routes)
    assert value.normal_stage_counters["layout_cache_hit"] == 3


@pytest.mark.parametrize("transfer", [False, True], ids=["resident", "cold_copy"])
@pytest.mark.parametrize("consumer", ["native_dynamic", "generic", "static_host"])
def test_sync_cross_route_map_publication_matches_actual_consumer(monkeypatch, transfer, consumer):
    from probeep_runtime import musa_experts

    monkeypatch.setenv("PROBEEP_CROSS_SERVER_ASYNC", "1")
    monkeypatch.setenv("DEEPEP_RANKS_PER_SERVER", "1")
    value = runtime()
    requested = [[2], [-1]]
    version = 1 if transfer else 0
    expected = value.cache.prepare(requested, version)
    # Pending replicas remain owner-routed in the generic mapping; the native
    # cross router consumes its separate choices instead of this host map.
    expected, _ = value.cache.resolve_ready_routes(expected, requested, 1,
                                                   lambda destination, slot: False)
    value._cross_ready_slots.clear()
    value.ffn_mode = "fp8"
    value.normal_executor = None if consumer == "generic" else object()
    value.dispatch_graph = value.migration_budget = None
    value.replica_policy = "transfer"
    value.normal_admission = object()
    value.normal_alignment = 1
    value.normal_placement = {"replica_expert": torch.tensor(requested)}
    value.replicas = torch.tensor(requested)
    value.counts = torch.tensor([[0, 0, 3, 0], [1, 0, 0, 1]])
    value.dynamic_plan_calls = 0
    assigned = [[0, 0, 1], [0, 0, 0]]
    demand = [[0, 0, 3, 0], [1, 0, 0, 1]]
    value._normal_plan_host_metadata = (0, value.normal_placement,
                                      (requested, assigned, None, [1, 1, 3, 1], demand))
    value._derive_cross_server_requests = lambda rows, counts: rows
    value._cross_server_enabled_now = value.uses_cross_server_now = lambda: True
    value.normal_cross_server_enabled = True
    value._normal_admission_costs = lambda: value.normal_admission
    report = {"admitted_count": 1, "predicted_net_gain_ms": 0.5}
    admission_calls = []

    def admit(cache, rows, assigned_rows, expert_counts, weight_version, costs, **kwargs):
        admission_calls.append((cache, rows, assigned_rows, weight_version, costs))
        return expected, report

    monkeypatch.setattr(musa_experts, "admit_normal_replicas", admit)
    value.replica_gpu_to_host_reads = 0
    value.normal_stage_counters = dict(replica_metadata_read=0, cache_prepare=0,
                                      cache_commit=0, route_map_copy=0)
    value._normal_route_map_hosts = []
    value.route_map = torch.full((6,), 99, dtype=torch.int64)
    value.routed.copy_(value.selected.clamp_min(0) // value.home * value.slots
                       + value.selected.clamp_min(0) % value.home)
    value.routed[value.selected < 0] = -1
    value._normal_cross_has_choices = True
    routes_before = value.normal_route_ids().clone()
    value._active_static_plan_key, value._last_static_sync = "fixed", None
    value._static_execution_routes = {}
    value.transfer_weights = lambda *args, **kwargs: pytest.fail("deferred copy ran early")
    builds, copies = [], []
    original_tensor, original_copy = torch.tensor, torch.Tensor.copy_

    def tensor(data, *args, **kwargs):
        if isinstance(data, (tuple, list)) and tuple(data) == expected.route_map:
            builds.append(tuple(data))
        return original_tensor(data, *args, **kwargs)

    def copy(destination, source, *args, **kwargs):
        if destination is value.route_map:
            copies.append(source)
        return original_copy(destination, source, *args, **kwargs)

    monkeypatch.setattr(torch, "tensor", tensor)
    monkeypatch.setattr(torch.Tensor, "copy_", copy)
    generation = value.cache.generation
    host_rows = tuple(map(tuple, requested)) if consumer == "static_host" else None
    assert value.sync_weights(version, replicas_host=host_rows) == 0
    assert admission_calls == [(value.cache, requested, assigned, version, value.normal_admission)]
    assert value.normal_admission_report is report
    assert value.cache.generation == generation + 1
    assert value.cache.weight_version == version and value.cache.residents == expected.residents
    if transfer:
        assert value._normal_cross_deferred_registered
        assert value._normal_cross_deferred_update == expected
    else:
        assert not getattr(value, "_normal_cross_deferred_registered", False)
        assert value._normal_cross_publish_needed is False
    assert bool(expected.transfers) is transfer
    assert value.normal_stage_counters["cache_commit"] == 1
    torch.testing.assert_close(value.normal_route_ids(), routes_before)
    if consumer == "native_dynamic":
        assert builds == [], "native active-cross routing must not construct a host route map"
        assert copies == [] and value._normal_route_map_hosts == []
        assert value.normal_stage_counters["route_map_copy"] == 0
    else:
        assert builds == [expected.route_map] and len(copies) == 1
        assert value.normal_stage_counters["route_map_copy"] == 1
        torch.testing.assert_close(value.route_map, original_tensor(expected.route_map))
        if consumer == "static_host":
            torch.testing.assert_close(value._active_execution_routes,
                                       value.route_map[value.routed])


def _dynamic_cross_sync_fixture(monkeypatch):
    monkeypatch.setenv("PROBEEP_CROSS_SERVER_ASYNC", "1")
    value = runtime()
    value.ffn_mode, value.normal_executor = "fp8", object()
    value.normal_admission = value.dispatch_graph = value.migration_budget = None
    value.replica_policy = "transfer"
    value.replica_gpu_to_host_reads = 0
    value.normal_stage_counters = dict(replica_metadata_read=0, cache_prepare=0,
                                      cache_commit=0, route_map_copy=0,
                                      no_migration_fast_exit=0)
    value._normal_route_map_hosts = []
    value.route_map = torch.full((value.world * value.slots,), 99, dtype=torch.int64)
    value.replicas = torch.tensor([[2], [-1]])
    value.normal_routes = None
    value.uses_cross_server_now = lambda: value._normal_cross_server_active
    value.transfer_weights = lambda *args, **kwargs: pytest.fail("unexpected weight copy")
    return value


@pytest.mark.parametrize("static", [False, True], ids=["dynamic_host_rows", "static_fixed"])
def test_forward_host_rows_do_not_turn_dynamic_cross_sync_into_static_routes(monkeypatch, static):
    import ast
    import inspect
    import textwrap

    from probeep_runtime import musa_experts

    value = _dynamic_cross_sync_fixture(monkeypatch)
    monkeypatch.setenv("DEEPEP_RANKS_PER_SERVER", "1")
    requested, version = [[2], [-1]], 1
    expected = value.cache.prepare(requested, version)
    expected, _ = value.cache.resolve_ready_routes(expected, requested, 1,
                                                   lambda destination, slot: False)
    value._cross_ready_slots.clear()
    value._active_static_plan_key = "fixed" if static else None
    value._last_static_sync = value._active_execution_routes = None
    value._static_execution_routes = {}
    value._cross_plan_replicas_host = tuple(map(tuple, requested))
    if static:
        value.routed.copy_(torch.tensor([[2, 0], [2, -1], [2, 4]]))
    else:
        value.routed.fill_(value.world * value.slots + 7)
    value._normal_cross_has_choices = False
    value.normal_admission = object()
    value.normal_alignment, value.dynamic_plan_calls = 1, 0
    value.normal_placement = {"replica_expert": value.replicas}
    assigned = [[0, 0, 1], [0, 0, 0]]
    value._normal_plan_host_metadata = (0, value.normal_placement,
        (requested, assigned, None, [1, 1, 3, 1], [[0, 0, 3, 0], [1, 0, 0, 1]]))
    value._derive_cross_server_requests = lambda rows, counts: rows
    value._cross_server_enabled_now = lambda: True
    value.normal_cross_server_enabled = True
    value._normal_admission_costs = lambda: value.normal_admission
    report, admissions = {"admitted_count": 1, "predicted_net_gain_ms": 0.5}, []

    def admit(cache, rows, assigned_rows, expert_counts, weight_version, costs, **kwargs):
        admissions.append((cache, rows, assigned_rows, weight_version, costs))
        return expected, report

    monkeypatch.setattr(musa_experts, "admit_normal_replicas", admit)
    tree = ast.parse(textwrap.dedent(inspect.getsource(MusaExpertRuntime._forward_impl)))
    # Execute the production handoff, including its non-None replicas_host,
    # instead of manually calling sync with the native fixture's old default.
    body, index = next((statements, index) for node in ast.walk(tree)
        for _, statements in ast.iter_fields(node) if isinstance(statements, list)
        for index, statement in enumerate(statements)
        if isinstance(statement, ast.Assign)
        and any(isinstance(target, ast.Name) and target.id == "sync_kwargs"
                for target in statement.targets))
    scope = dict(self=value, migration_estimate=None,
                 collect_migration_bytes=True, weight_version=version)
    generation = value.cache.generation
    exec(compile(ast.Module(body=body[index:index + 3], type_ignores=[]),
                 "actual-forward-host-row-handoff", "exec"), scope)

    assert scope["sync_kwargs"]["replicas_host"] is value._cross_plan_replicas_host
    assert scope["copied"] == 0
    assert admissions == [(value.cache, requested, assigned, version, value.normal_admission)]
    assert value.normal_admission_report is report
    assert value.cache.generation == generation + 1
    assert value.cache.residents == expected.residents and value.cache.weight_version == version
    assert value._normal_cross_deferred_update == expected
    assert value._normal_cross_deferred_registered
    if static:
        assert value.normal_stage_counters["route_map_copy"] == 1
        torch.testing.assert_close(value._active_execution_routes, value.route_map[value.routed])
        assert set(value._static_execution_routes) == {"fixed"}
    else:
        assert value._active_execution_routes is None and value._last_static_sync is None
        assert value._static_execution_routes == {}
        assert value._normal_route_map_hosts == []
        assert value.normal_stage_counters["route_map_copy"] == 0
        assert torch.all(value.route_map == 99)
        expected_routes = value.selected // value.home * value.slots + value.selected % value.home
        expected_routes[value.selected < 0] = -1
        torch.testing.assert_close(value.normal_route_ids(), expected_routes)


@pytest.mark.parametrize("only_expert_two", [False, True], ids=["admit_both", "reject_ready_expert3"])
def test_cache_miss_immediately_routes_ready_physical_replicas_after_final_admission(
    monkeypatch, only_expert_two
):
    import ast
    import inspect
    import textwrap

    from probeep_runtime import musa_experts

    monkeypatch.setenv("DEEPEP_RANKS_PER_SERVER", "1")
    value = _dynamic_cross_sync_fixture(monkeypatch)
    value.slots = 4
    value.cache = ReplicaCache(2, 2, 2)
    value.cache.commit(value.cache.prepare([[2, 3], [-1, -1]], 0))
    value.placement_generation, value.placement_version = value.cache.generation, 0
    value._cross_ready_slots = {(0, 2), (0, 3)}
    value._cross_ready_experts = {(0, 2): (2, 0), (0, 3): (3, 0)}
    value._cross_global_ready_experts = {}
    value.selected = torch.tensor([[2, 3]] * 3)
    value.routed = torch.full_like(value.selected, -999)
    requested = [[3, 2], [-1, -1]]
    assigned = [[0, 0, 500, 500], [0, 0, 0, 0]]
    expert_counts = [1, 1, 1000, 1000]
    demand = [[0, 0, 1000, 1000], [1, 1, 0, 0]]
    costs = dict(ms_per_route=.001, transfer_ms=1., transfer_ms_local=1.,
                 control_ms=.01, route_ms=.00001, min_gain_ms=.001,
                 horizon=4, ranks_per_node=1)
    original_costs = dict(costs)
    value.normal_admission, value.normal_alignment = costs, 1
    value._normal_admission_costs = lambda: costs
    resident = lambda destination, slot, expert: value._cross_slot_ready(
        destination, slot, expert=expert, weight_version=0)
    actual_admit = musa_experts.admit_normal_replicas
    _, preprice = actual_admit(value.cache, requested, assigned, expert_counts, 0,
        costs, alignment=1, apply=False, resident_fn=resident)
    assert set(map(tuple, preprice["admitted_pairs"])) == {(0, 2), (0, 3)}
    value._normal_cross_admitted = set(map(tuple, preprice["admitted_pairs"]))

    tree = ast.parse(textwrap.dedent(inspect.getsource(MusaExpertRuntime._plan_impl)))
    anchor = next(node for node in ast.walk(tree) if isinstance(node, ast.Assign)
        and any(isinstance(target, ast.Name) and target.id == "pairs" for target in node.targets))
    statements = next(items for parent in ast.walk(tree) for _, items in ast.iter_fields(parent)
                      if isinstance(items, list) and anchor in items)
    start = statements.index(anchor)
    end = next(index for index in range(start, len(statements))
        if isinstance(statements[index], ast.Assign)
        and any(isinstance(target, ast.Attribute) and target.attr == "_normal_cross_has_choices"
                for target in statements[index].targets))
    scope = dict(self=value, requested=requested, ranks_per_server_choices=1,
                 admitted_now=value._normal_cross_admitted)
    exec(compile(ast.Module(body=statements[start:end + 1], type_ignores=[]),
                 "actual-python-plan-ready-pairs", "exec"), scope)
    value.dynamic_plan_calls = 0
    value.replicas = torch.tensor(requested)
    value.normal_placement = {"replica_expert": value.replicas}
    value.route_map = torch.arange(8)
    value.counts = torch.tensor(demand)
    value._normal_plan_host_metadata = (0, value.normal_placement,
        (requested, assigned, None, expert_counts, demand))
    value._derive_cross_server_requests = lambda rows, counts: rows
    value._cross_server_enabled_now = lambda: True
    value.normal_cross_server_enabled = True
    value.normal_cross_server_trace = False
    value.normal_no_migration_fast_exit = False
    value._planner_topk = lambda: value.selected
    final_admitted = {(0, 2)} if only_expert_two else {(0, 2), (0, 3)}

    def authoritative_admit(cache, rows, assigned_rows, counts, version, current_costs, **kwargs):
        assert rows == requested and current_costs == original_costs
        # Restrict the authoritative candidate set at the existing boundary;
        # compute its report at unchanged costs and preserve the full logical map.
        final_rows = [[expert if (destination, expert) in final_admitted else -1 for expert in row]
                      for destination, row in enumerate(rows)]
        _, report = actual_admit(cache, final_rows, assigned_rows, counts, version,
                                current_costs, **kwargs)
        approved = {(item["destination"], item["expert"]) for item in report["decisions"]}
        assert approved == final_admitted
        update = cache.prepare_admitted(rows, approved, version,
                                        resident_fn=kwargs.get("resident_fn"))
        return update, dict(report, admitted_pairs=sorted(approved))

    monkeypatch.setattr(musa_experts, "admit_normal_replicas", authoritative_admit)
    assert value.sync_weights(0, replicas_host=tuple(map(tuple, requested))) == 0
    value.placement_generation = value.cache.generation
    generation = value.cache.generation
    missed = value.normal_route_ids().clone()
    assert value.cache.residents == ((2, 3), (-1, -1))
    assert not getattr(value, "_normal_cross_deferred_registered", False)
    assert value._normal_cross_publish_needed is False
    assert value.normal_admission_report["admitted_count"] == len(final_admitted)
    assert set(map(tuple, value.normal_admission_report["admitted_pairs"])) == final_admitted
    assert costs == original_costs
    value._normal_plan_cache_hit = True
    assert value.sync_weights(0, collect_migration_bytes=False) is None
    hit = value.normal_route_ids().clone()
    assert value.cache.generation == generation
    if only_expert_two:
        assert torch.all(hit[:, 1] == 5), "old ready expert3 must not bypass final admission"
    expected = torch.tensor([[2, 5], [4, 5], [2, 5]] if only_expert_two
                            else [[2, 3], [4, 5], [2, 3]])
    torch.testing.assert_close(hit, expected)
    torch.testing.assert_close(missed, expected,
        msg="a cache miss must use admitted ready physical replicas before its next cache hit")


@pytest.mark.parametrize("generic", [False, True], ids=["local_native", "local_generic"])
def test_deferred_cross_map_materializes_once_before_mapped_routes(monkeypatch, generic):
    value = _dynamic_cross_sync_fixture(monkeypatch)
    value.routed.copy_(torch.tensor([[2, 0], [2, -1], [2, 4]]))
    expected = value.cache.prepare(value.replicas.tolist(), 0)
    assert value.sync_weights(0) == 0
    assert value.normal_stage_counters["route_map_copy"] == 0
    assert value._normal_route_map_hosts == []
    value._normal_cross_server_active = False
    if generic:
        value.normal_executor = None
    expected_routes = torch.tensor(expected.route_map)[value.routed.clamp_min(0)]
    expected_routes[value.selected < 0] = -1

    torch.testing.assert_close(value.normal_route_ids(), expected_routes)
    assert_same_experts(value, value.normal_route_ids())
    assert value.normal_route_ns["map"] == 2
    assert value.normal_stage_counters["route_map_copy"] == 1
    assert len(value._normal_route_map_hosts) == 1
    assert value._normal_pending_route_map is None


def test_cross_to_local_reorders_logical_map_despite_unchanged_residents(monkeypatch):
    value = _dynamic_cross_sync_fixture(monkeypatch)
    value.world, value.home, value.slots = 4, 1, 3
    value.cache = ReplicaCache(4, 1, 2)
    value.route_map = torch.full((12,), 99, dtype=torch.int64)
    value.selected, value.routed = torch.tensor([[1]]), torch.tensor([[2]])
    value.replicas = torch.tensor([[2, 1], [-1, -1], [-1, -1], [-1, -1]])
    assert value.sync_weights(0) == 0
    residents, generation = value.cache.residents, value.cache.generation
    assert value._normal_route_map_host[:3] == (0, 1, 2)
    assert value.normal_stage_counters["route_map_copy"] == 0

    value._normal_cross_server_active = False
    value.normal_no_migration_fast_exit = True
    value.replicas[0].copy_(torch.tensor([1, -1]))
    value.routed.fill_(1)
    expected = value.cache.prepare(value.replicas.tolist(), 0)
    assert expected.residents == residents and expected.transfers == ()
    assert expected.route_map[:3] == (0, 2, 2)
    assert value.sync_weights(0) == 0

    assert value.cache.residents == residents
    assert value.cache.generation == generation + 1
    assert value.normal_stage_counters["no_migration_fast_exit"] == 0
    assert value.normal_stage_counters["cache_commit"] == 2
    routes = value.normal_route_ids()
    assert routes.tolist() == [[2]]
    assert value.cache.residents[0][int(routes.item()) - value.home] == 1
    torch.testing.assert_close(value.route_map, torch.tensor(expected.route_map))


@pytest.mark.parametrize("stale_field", ["generation", "weight_version"])
def test_mapped_consumer_rejects_stale_deferred_cross_transaction(monkeypatch, stale_field):
    value = _dynamic_cross_sync_fixture(monkeypatch)
    assert value.sync_weights(0) == 0
    pending = value._normal_pending_route_map
    setattr(value.cache, stale_field, getattr(value.cache, stale_field) + 1)
    value._normal_cross_server_active = False

    with pytest.raises(RuntimeError, match="does not match committed placement"):
        value.normal_route_ids()

    assert value._normal_pending_route_map is pending
    assert value._normal_route_map_hosts == []
    assert value.normal_stage_counters["route_map_copy"] == 0
    assert torch.all(value.route_map == 99)


@pytest.mark.parametrize("coarse_key", [None, (3, 2.0, 3, True)],
                         ids=["no_gate_signature", "same_tokens_share_decision"])
def test_real_plan_cache_compares_committed_counts_when_hot_experts_change(
    monkeypatch, coarse_key
):
    monkeypatch.setenv("PROBEEP_NORMAL_PREFETCH", "0")
    monkeypatch.setenv("PROBEEP_NORMAL_GATE_PERIOD", "1")
    monkeypatch.setenv("PROBEEP_PLAN_SKIP_COUNTS_GATHER", "0")
    monkeypatch.setenv("PROBEEP_PLAN_TIMING", "0")
    monkeypatch.setenv("PROBEEP_PLAN_TRACE", "0")
    value = runtime()
    value._normal_cross_server_active = False
    value._normal_cross_has_choices = False
    value._cross_pending_batches = []
    value.replica_policy = "transfer"
    value.planner_extension = None
    value.normal_admission = None
    value.normal_prefetch_cache = None
    value.dynamic_plan_calls = 0
    value.normal_counts_gate_enabled = False
    value.normal_gate_shared_plan_reuse_calls = 0
    value.normal_stage_counters = {"planner_plan": 0, "shared_plan_reuse": 0}
    value._plan_marks = None
    value.fixed_planner = False
    value.replicas = torch.empty((2, 1), dtype=torch.int32)
    value.counts = torch.empty((2, 4), dtype=torch.int32)
    value.uses_cross_server_now = lambda: False
    value._cross_server_enabled_now = lambda: False
    planned_counts, reused_states = [], []

    def plan_counts(counts, rank, **kwargs):
        planned_counts.append(counts.clone())
        return dict(
            slot_expert=torch.arange(6, dtype=torch.int32).view(2, 3),
            replica_expert=torch.full((2, 1), int(counts.sum(0).argmax()),
                                      dtype=torch.int32),
            slot_count=torch.zeros((2, 3), dtype=torch.int32))

    def route_current(topk, rank, target, **kwargs):
        target.copy_(topk // value.home * value.slots + topk % value.home)

    def route_shared(topk, rank, target, state, **kwargs):
        reused_states.append(state)
        route_current(topk, rank, target)

    value.planner = SimpleNamespace(
        plan_counts=plan_counts,
        ordinal=lambda topk: None,
        export_cached_state=lambda: planned_counts[-1].clone(),
        route_cached=route_current,
        route_cached_state=route_shared)

    def handoff(expert):
        value.selected.copy_(torch.tensor([[expert, 2], [expert, 2], [expert, 2]]))
        counts = torch.zeros_like(value.counts)
        counts[:, expert] = 3
        counts[:, 2] = 3
        value.counts.copy_(counts)
        # The current gate has just observed these counts. They cannot certify
        # that the placement cached by the previous plan still matches them.
        value._normal_gate_counts_tensor = counts.clone()
        value._normal_gate_counts_key = coarse_key
        value._normal_gate_counts_ready = True
        value._normal_gate_planner_topk = value.selected
        value.plan(native_only=True)
        torch.testing.assert_close(value._normal_layout_cache_counts, counts)
        return counts

    first = handoff(0)
    assert len(planned_counts) == 1 and not value._normal_plan_cache_hit
    committed = value._normal_layout_cache_counts
    handoff(0)
    assert len(planned_counts) == 1 and value._normal_plan_cache_hit
    assert len(reused_states) == 1
    moved = handoff(1)
    assert not torch.equal(first, moved)
    assert len(planned_counts) == 2, "same shape/share must not reuse a different expert layout"
    assert not value._normal_plan_cache_hit
    torch.testing.assert_close(committed, first)
    torch.testing.assert_close(planned_counts[-1], moved)
    handoff(1)
    assert len(planned_counts) == 2 and value._normal_plan_cache_hit
    assert len(reused_states) == 2


@pytest.mark.parametrize("local_hits", [(True, False), (False, True), (True, True)],
                         ids=["rank0_hit_only", "rank1_hit_only", "all_hit"])
@pytest.mark.parametrize("cpu_control", [False, True], ids=["metadata_vote", "gloo_vote"])
def test_plan_cache_reuse_requires_all_ranks_before_collective_gate(monkeypatch, local_hits, cpu_control):
    from collections import defaultdict

    monkeypatch.setenv("PROBEEP_NORMAL_PREFETCH", "0")
    monkeypatch.setenv("PROBEEP_NORMAL_GATE_PERIOD", "1")
    monkeypatch.setenv("PROBEEP_PLAN_SKIP_COUNTS_GATHER", "0")
    monkeypatch.setenv("PROBEEP_PLAN_TRACE", "0")
    counts = torch.tensor([[3, 0, 3, 0], [3, 0, 3, 0]], dtype=torch.int32)
    values = []
    for rank in range(2):
        value = runtime()
        value.rank = rank
        value._normal_cross_server_active = False
        value.replica_policy = "transfer"
        value.planner_extension = value.normal_admission = value.normal_prefetch_cache = None
        value.dynamic_plan_calls = value.normal_gate_shared_plan_reuse_calls = 0
        value.normal_counts_gate_enabled = False
        value.normal_stage_counters = defaultdict(int)
        value._plan_marks, value.fixed_planner = None, False
        value.replicas = torch.empty((2, 1), dtype=torch.int32)
        value.counts = counts.clone()
        value.uses_cross_server_now = value._cross_server_enabled_now = lambda: False

        def route(topk, rank, target, *args, **kwargs):
            target.copy_(topk // 2 * 3 + topk % 2)

        value.planner = SimpleNamespace(
            plan_counts=lambda *args, **kwargs: dict(
                slot_expert=torch.arange(6, dtype=torch.int32).view(2, 3),
                replica_expert=torch.tensor([[2], [0]], dtype=torch.int32),
                slot_count=torch.zeros((2, 3), dtype=torch.int32)),
            ordinal=lambda topk: None, export_cached_state=lambda: counts.clone(),
            route_cached=route, route_cached_state=route)
        value._normal_gate_counts_ready = True
        value._normal_gate_planner_topk = value.selected
        value._plan_impl(native_only=True)
        assert value._normal_layout_cache_valid
        values.append(value)

    metadata_group, control_group = object(), object() if cpu_control else None
    collective_calls, gate_calls = [[], []], [0, 0]
    vote_ptrs = [value._normal_plan_cache_vote.data_ptr() for value in values]
    vote_calls = [[], []]
    active_rank = 0

    def all_reduce(flags, *, op, group):
        collective_calls[active_rank].append((tuple(flags.shape), flags.dtype, op, group))
        if flags.numel() == 1:
            assert flags is values[active_rank]._normal_plan_cache_vote
            assert flags.data_ptr() == vote_ptrs[active_rank]
            assert group is (control_group if cpu_control else metadata_group)
            if op == dist.ReduceOp.MIN:
                vote_calls[active_rank].append(flags.data_ptr())
                # The cache vote remains independent of the priced gate vote.
                flags.fill_(int(all(local_hits)))
            else:
                assert cpu_control and op == dist.ReduceOp.SUM
                flags.mul_(2)
        else:
            # Both ranks have identical counts/costs for the real cheap gate.
            flags.mul_(2)

    monkeypatch.setattr(dist, "is_available", lambda: True)
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "all_reduce", all_reduce)
    for rank, value in enumerate(values):
        active_rank = rank
        value.metadata, value.reuse_metadata = metadata_group, control_group
        if cpu_control:
            value._reuse_cpu_vote = value._normal_plan_cache_vote
        value._normal_layout_cache_valid = local_hits[rank]
        value._normal_gate_counts_ready = True
        value._normal_gate_planner_topk = value.selected
        value.normal_counts_gate_enabled = True
        value.normal_admission = dict(ms_per_route=1.0, transfer_ms=0.01,
                                      control_ms=0.01, route_ms=0.0, min_gain_ms=0.0)
        value._normal_admission_costs = lambda value=value: value.normal_admission
        value._normal_copy_plane = lambda: "intra"

        def gate(value=value, rank=rank):
            gate_calls[rank] += 1
            return MusaExpertRuntime._normal_counts_cheap_gate(value)

        value._normal_counts_cheap_gate = gate
        value._plan_impl(native_only=True)

    torch.testing.assert_close(values[0].counts, values[1].counts)
    assert collective_calls[0] == collective_calls[1], (
        f"rank-local cache hits selected different PG operations: {collective_calls}")
    assert [value._normal_plan_cache_hit for value in values] == [all(local_hits)] * 2
    assert gate_calls == ([0, 0] if all(local_hits) else [1, 1])
    for rank, value in enumerate(values):
        active_rank = rank
        value._normal_layout_cache_valid = local_hits[rank]
        value._normal_gate_counts_ready = True
        value._normal_gate_planner_topk = value.selected
        value._plan_impl(native_only=True)
        assert value._normal_plan_cache_vote.data_ptr() == vote_ptrs[rank]
        if cpu_control:
            assert value._normal_plan_cache_vote is value._reuse_cpu_vote
    assert vote_calls == [[vote_ptrs[rank]] * 2 for rank in range(2)]
    assert collective_calls[0] == collective_calls[1]


@pytest.mark.parametrize("fault", ["expert", "version", "generation", "not_ready", "not_admitted"])
def test_unverified_or_stale_banks_stay_on_current_owner_routes(fault):
    value = runtime()
    value._cross_ready_experts[(0, 2)] = (2, 0)
    assert value._route_resident_cross_layout(value.selected)
    if fault == "expert":
        value._cross_ready_experts[(0, 2)] = (3, 0)
    elif fault == "version":
        value._cross_ready_experts[(0, 2)] = (2, 1)
    elif fault == "generation":
        value.cache.generation += 1
    elif fault == "not_ready":
        value._cross_ready_slots.clear()
    else:
        value._normal_cross_admitted = set()
    value.selected.copy_(torch.tensor([[3, 2], [0, -1], [2, 1]]))
    assert not value._route_resident_cross_layout(value.selected)
    owner = value.normal_route_ids()
    assert not (owner == 2).any()
    assert_same_experts(value, owner)


def test_cold_sync_publication_survives_cache_commit(monkeypatch):
    monkeypatch.setenv("PROBEEP_CROSS_SERVER_ASYNC", "0")
    monkeypatch.setenv("PROBEEP_CROSS_SERVER_MAX_PAIRS", "1")
    value = runtime()
    value.cache = ReplicaCache(2, 2, 1)
    update = value.cache.prepare([[2], [-1]], weight_version=7)
    value._cross_ready_slots.clear()
    value._cross_ready_version = None
    value._cross_publish_weight_version = update.weight_version
    value._global_cross_transfers = lambda: update.transfers
    value._normal_gain_floor_tracker = lambda: SimpleNamespace(record_frame=lambda elapsed: None)
    value._cross_publish_payload_bytes = lambda slot: 24
    value._reap_cross_server_publishes = lambda: 0
    value.transfer_weight_batch = lambda *a, **kw: 24
    assert value._publish_cross_server_pairs(update.transfers) == 24
    value.cache.commit(update)
    # Publication precedes commit in sync_layout. The first landed bytes must
    # survive that commit and suppress another copy of the same expert.
    assert value._cross_publish_todo(update.transfers) == []
    assert value._cross_slot_ready(0, 2, expert=2, weight_version=7)
    assert value._cross_posted_pairs == {(0, 2): (2, 7)}


@pytest.mark.parametrize("transfer_fails", [False, True])
@pytest.mark.parametrize("trace_reports", [False, True])
def test_synchronous_publisher_exposes_expert_version_only_after_copy(
    monkeypatch, capsys, transfer_fails, trace_reports
):
    monkeypatch.setenv("PROBEEP_CROSS_SERVER_ASYNC", "0")
    value = runtime()
    value._cross_ready_slots.clear()
    value._cross_publish_weight_version = 0
    value._cross_posted_pairs = {}
    value._cross_server_pair_cap = lambda: 0
    value._global_cross_transfers = lambda: ((0, 2, 2),)
    value._cross_publish_todo = lambda transfers, **kw: list(transfers)
    value._normal_gain_floor_tracker = lambda: SimpleNamespace(record_frame=lambda elapsed: None)
    value._cross_publish_payload_bytes = lambda slot: 24
    value._reap_cross_server_publishes = lambda: 0
    value.normal_cross_server_trace = trace_reports
    value.diagnostic_layer = 2

    def copy(update, *, defer_wait, migration_batch):
        assert defer_wait is False
        assert migration_batch is True
        assert value._cross_ready_experts == {}
        assert value._cross_ready_slots == set()
        if transfer_fails:
            raise RuntimeError("copy failed")
        return 24

    value.transfer_weight_batch = copy
    if transfer_fails:
        with pytest.raises(RuntimeError, match="copy failed"):
            value._publish_cross_server_pairs(((0, 2, 2),))
        assert value._cross_ready_experts == {} and value._cross_ready_slots == set()
        assert not value._route_resident_cross_layout(value.selected)
    else:
        assert value._publish_cross_server_pairs(((0, 2, 2),)) == 24
        assert value._cross_ready_experts == {(0, 2): (2, 0)}
        assert value._route_resident_cross_layout(value.selected)
        assert (value.normal_route_ids() == 2).any()
    records = [
        line
        for line in capsys.readouterr().out.splitlines()
        if line.startswith("SGLANG_CROSS_SERVER_COPY ")
    ]
    assert len(records) == int(trace_reports and not transfer_fails)
    if records:
        import json

        event = json.loads(records[0].split(" ", 1)[1])
        assert event["schema"] == "probeep_copy_event_v1"
        assert event["publication_sequence"] == 0 and event["weight_version"] == 0
        assert event["source"] == 1 and event["destination"] == 0
        assert event["bytes"] == 24 and event["status"] == "published"
        assert event["byte_scope"] == "unique_replica_payload_excludes_protocol_and_padding"


def test_failed_replacement_revokes_old_ready_expert(monkeypatch):
    monkeypatch.setenv("PROBEEP_CROSS_SERVER_ASYNC", "0")
    value = runtime()
    value._cross_ready_experts[(0, 2)] = (2, 0)
    assert value._route_resident_cross_layout(value.selected)
    value._cross_publish_weight_version = 0
    value._cross_posted_pairs = {}
    value._cross_server_pair_cap = lambda: 0
    value._global_cross_transfers = lambda: ((0, 2, 3),)
    value._cross_publish_todo = lambda transfers, **kw: list(transfers)

    def failed_copy(*args, **kwargs):
        raise RuntimeError("partial replacement")

    value.transfer_weight_batch = failed_copy
    with pytest.raises(RuntimeError, match="partial replacement"):
        value._publish_cross_server_pairs(((0, 2, 3),))
    assert (0, 2) not in value._cross_ready_slots
    assert (0, 2) not in value._cross_ready_experts
    assert (0, 2) not in value._cross_posted_pairs
    assert value._cross_published_total == 0
    assert not value._route_resident_cross_layout(value.selected)
    assert_same_experts(value, value.normal_route_ids())


def test_source_rank_phase_avoids_identical_replica_choice_bias():
    owner = replica = 0
    for rank in (0, 1):
        value = runtime()
        value.rank = rank
        value._cross_ready_experts[(0, 2)] = (2, 0)
        assert value._route_resident_cross_layout(value.selected)
        routes = value.normal_route_ids()
        relevant = routes[value.selected == 2]
        owner += int((relevant == 3).sum())
        replica += int((relevant == 2).sum())
        assert_same_experts(value, routes)
    assert owner == replica == 3


@pytest.mark.parametrize("use_cpu_control", [False, True])
def test_real_forward_uses_published_residents_without_plan_or_copy(monkeypatch, use_cpu_control):
    from probeep_runtime import musa_experts

    monkeypatch.setenv("PROBEEP_NORMAL_REUSE_ALIGNED", "0")
    monkeypatch.setenv("PROBEEP_NORMAL_REUSE_ON_NO_ADMISSION", "0")
    value = runtime()
    value._cross_ready_experts[(0, 2)] = (2, 0)
    value.data_graph = None
    value.ffn_mode = "fp8"
    value.normal_admission = None
    value.replan_interval = 100
    value.eager_forward_count = 1
    value.placement_age = 1
    value.placement_reuse_calls = 0
    value.native_normal_calls = 0
    value.metadata = object()
    value._normal_event_reset = lambda: None
    value._normal_stage_timing = lambda *args: None
    value._normal_imbalance_gate = lambda **kwargs: False
    value._planner_topk = lambda: value.selected
    value.planner = SimpleNamespace(
        route_cached=lambda *args: pytest.fail("stale planner route used")
    )
    value.plan = lambda **kwargs: pytest.fail("resident window replanned")
    value.sync_weights = lambda *args, **kwargs: pytest.fail("resident window copied weights")
    votes = []
    control = object() if use_cpu_control else None
    value.reuse_metadata = control
    value._reuse_cpu_vote = torch.empty(1, dtype=torch.int32) if use_cpu_control else None

    def vote(tensor, *, op, group):
        assert op == musa_experts.dist.ReduceOp.MIN
        assert group is (control if use_cpu_control else value.metadata)
        if use_cpu_control:
            assert tensor is value._reuse_cpu_vote and tensor.device.type == "cpu"
        votes.append(int(tensor))

    monkeypatch.setattr(musa_experts.dist, "all_reduce", vote)

    def stage(activations, indices, gates, *, borrow_inputs):
        assert borrow_inputs is True
        value.source, value.selected, value.gates = activations, indices, gates
        value._normal_no_migration = False

    value.stage = stage
    physical_weights = torch.tensor([2.0, 3.0, 5.0, 5.0, 7.0, float("nan")])
    home_weights = torch.tensor([2.0, 3.0, 5.0, 7.0])

    def execute(activations, routes, gates):
        assert_same_experts(value, routes)
        return (physical_weights[routes.clamp_min(0)] * gates * (routes >= 0)).sum(
            dim=1, keepdim=True
        ) * activations

    for indices in (value.selected.clone(), torch.tensor([[0, 2], [-1, 2], [3, 2]])):
        activations = torch.ones(3, 1)
        gates = torch.ones(3, 2)
        output, copied = value._forward_impl(
            activations,
            indices,
            gates,
            weight_version=0,
            native_forward=execute,
            normal_gate_decision=False,
        )
        expected = (home_weights[indices.clamp_min(0)] * (indices >= 0)).sum(dim=1, keepdim=True)
        torch.testing.assert_close(output, expected)
        assert copied == 0
        assert value.last_execution_mode == "official_normal_replica_slots"
    assert value.placement_reuse_calls == 2
    assert value.normal_route_ns["slots"] == 2
    assert votes == [1, 1]




@pytest.mark.parametrize("transfers", [
    ((0, 2, 0), (0, 2, 2)), ((0, 2, 2), (0, 2, 2)),
    ((0, 1, 2),), ((2, 2, 0),), ((0, 2, 4),),
    ((0, 2, torch.tensor(2)),),
])
def test_normal_write_plan_fails_before_ipc_or_p2p(transfers):
    from probeep_runtime.replica_cache import ReplicaUpdate
    value = runtime()
    value.normal_executor = object()
    calls = []
    value.weight_ipc = SimpleNamespace(copy_local=lambda plan: calls.append("ipc"))
    value.transfer_weight_batch = lambda *a, **kw: calls.append("p2p")
    update = ReplicaUpdate(0, 0, (), (), transfers)
    with pytest.raises(ValueError):
        value.transfer_weights(update)
    assert calls == []
    # Direct native-batch callers must not bypass the same target validation.
    with pytest.raises(ValueError):
        MusaExpertRuntime.transfer_weight_batch(value, update)
    assert calls == []


def test_disjoint_local_and_remote_targets_keep_one_full_plan():
    from probeep_runtime.replica_cache import ReplicaUpdate
    value = runtime()
    value.slots = 4
    value.normal_executor = object()
    value.home_fp8_weights = ((torch.zeros(2, 1), torch.zeros(2, 1)),)
    value._cross_server_enabled_now = lambda: False
    calls = []
    plan = ((0, 2, 0), (0, 3, 2))
    value.weight_ipc = SimpleNamespace(ranks_per_server=1,
        copy_local=lambda transfers: calls.append(("ipc_plan", transfers)) or 8)
    value.transfer_weight_batch = lambda update: calls.append(("p2p", update.transfers)) or 16
    assert value.transfer_weights(ReplicaUpdate(0, 0, (), (), plan)) == 24
    assert calls == [("ipc_plan", plan), ("p2p", ((0, 3, 2),))]


@pytest.mark.parametrize("field", ["weight_ipc", "gpu_replica_cache", "normal_prefetch_cache"])
def test_cross_writer_conflict_fails_before_any_copy_or_union(field):
    from probeep_runtime.replica_cache import ReplicaUpdate
    value = runtime()
    value.normal_cross_server_enabled = True
    value.uses_cross_server_now = lambda: True
    setattr(value, field, object())
    calls = []
    value._global_cross_transfers = lambda: calls.append("union")
    with pytest.raises(RuntimeError, match="already has"):
        value._publish_cross_server_pairs(((0, 2, 2),))
    with pytest.raises(RuntimeError, match="already has"):
        value.transfer_weights(ReplicaUpdate(0, 0, (), (), ((0, 2, 2),)))
    assert calls == []


@pytest.mark.parametrize("field", [None, "weight_ipc", "gpu_replica_cache", "normal_prefetch_cache", "executor_cache"])
def test_formal_cross_binding_rejects_existing_ipc_owner(field):
    import ast
    from pathlib import Path
    from probeep_runtime.expert_migration import may_create_ipc_plane, validate_cross_replica_writer
    path = Path(__file__).with_name("sglang_prefill.py")
    owner = next(n for n in ast.parse(path.read_text()).body
                 if isinstance(n, ast.ClassDef) and n.name == "OfficialNormalExecutor")
    method = next(n for n in owner.body if isinstance(n, ast.FunctionDef)
                  and n.name == "_init_replica_data_plane")
    scope = {"may_create_ipc_plane": may_create_ipc_plane,
             "validate_cross_replica_writer": validate_cross_replica_writer}
    exec(compile(ast.Module(body=[method], type_ignores=[]), "actual-formal-bank-binding", "exec"), scope)
    value = runtime()
    value.normal_cross_server_enabled = True
    value.uses_cross_server_now = lambda: True
    executor = SimpleNamespace(runtime=value, gpu_replica_cache=None)
    if field == "executor_cache":
        executor.gpu_replica_cache = object()
    elif field:
        setattr(value, field, object())
    if field:
        with pytest.raises(RuntimeError):
            scope["_init_replica_data_plane"](executor, SimpleNamespace(layer_id=1))
    else:
        assert scope["_init_replica_data_plane"](executor, SimpleNamespace(layer_id=1)) is None


class _CompletedWork:
    def is_completed(self):
        return True

    def wait(self):
        return True


def _fp8_transfer_fixture(monkeypatch, rank, fused):
    """Real publisher and op builder; only the network post is a host recorder."""
    from probeep_runtime import musa_experts

    monkeypatch.setenv("PROBEEP_CROSS_SERVER_ASYNC", "1")
    monkeypatch.setenv("PROBEEP_CROSS_SERVER_DIRECT_P2P", "1")
    value = runtime()
    value.world, value.home, value.slots, value.rank = 16, 16, 32, rank
    value.cache = ReplicaCache(16, 16, 16)
    value._cross_ready_slots = set()
    value._cross_ready_experts = {}
    value._cross_publish_weight_version = 0
    value._cross_posted_pairs = {}
    value._cross_pending_batches = []
    value.pending_requests = []
    value.normal_executor = object()
    value.normal_cross_server_trace = False
    value._cross_migration_stream = lambda: None
    value._reap_cross_server_publishes = lambda: 0
    value.fp8_transfer_storage = value.fp8_weights = None
    value.fp8_weight_p2p, value.packed_replica_transfer = True, False
    value.metadata = None
    w13 = (torch.arange(16 * 4 * 2).reshape(16, 4, 2) % 15).float().to(torch.float8_e4m3fn)
    s13 = torch.arange(16 * 4).reshape(16, 4, 1).float() + 1
    w2 = (torch.arange(16 * 2 * 2).reshape(16, 2, 2) % 13).float().to(torch.float8_e4m3fn)
    s2 = torch.arange(16 * 2).reshape(16, 2, 1).float() + 2
    r13, rs13, r2, rs2 = (torch.zeros_like(t) for t in (w13, s13, w2, s2))
    gate, up = w13.chunk(2, dim=1)
    gs, us = s13.chunk(2, dim=1)
    rg, ru = r13.chunk(2, dim=1)
    rgs, rus = rs13.chunk(2, dim=1)
    value.home_fp8_weights = ((gate, gs), (up, us), (w2, s2))
    value.replica_fp8_weights = ((rg, rgs), (ru, rus), (r2, rs2))
    canonical_home, canonical_replica = ((w13, s13), (w2, s2)), ((r13, rs13), (r2, rs2))
    value.fp8_transfer_banks = (canonical_home, canonical_replica) if fused else None
    transfers = tuple((1, 16 + index, index) for index in range(4))
    value._global_cross_transfers = lambda: transfers
    value._cross_publish_todo = lambda plan, **kw: list(plan)
    operations = []
    def operation(tensor, peer, *, group):
        operations.append(tensor.detach())
        return _CompletedWork()
    monkeypatch.setattr(musa_experts.dist, "isend", operation)
    monkeypatch.setattr(musa_experts.dist, "irecv", operation)
    monkeypatch.setattr(musa_experts.dist, "P2POp", lambda op, tensor, peer, group:
                        SimpleNamespace(op=op, tensor=tensor, peer=peer, group=group))
    return value, transfers, operations, canonical_home, canonical_replica


@pytest.mark.parametrize("fused", [False, True])
def test_async_publication_uses_canonical_fused_transfer_parts(monkeypatch, fused):
    source, plan, sent, home, replicas = _fp8_transfer_fixture(monkeypatch, 0, fused)
    source._publish_cross_server_pairs(plan)
    state = source._cross_pending_batches[0]
    expected_source = home if fused else source.home_fp8_weights
    expected_parts = 2 if fused else 3
    assert len(state["works"]) == len(sent) == 4 * 2 * expected_parts, dict(
        expected_parts=expected_parts, staged_parts=[len(parts) for parts in state["staging"]],
        native_work_count=len(state["works"]))
    assert state["source_banks"] is expected_source
    assert state["destination_banks"] is source.replica_fp8_weights
    assert len(state["staging"]) == 4
    assert all(len(parts) == expected_parts for parts in state["staging"])
    for index, parts in enumerate(state["staging"]):
        for staged, original in zip(parts, expected_source):
            assert torch.equal(staged[0].view(torch.uint8), original[0][index].view(torch.uint8))
            assert torch.equal(staged[1], original[1][index])
    staged_views = [tensor for parts in state["staging"] for pair in parts
                    for tensor in (pair[0].view(torch.uint8), pair[1])]
    assert [tensor.data_ptr() for tensor in sent] == [tensor.data_ptr() for tensor in staged_views]

    destination, plan, received, _, canonical_replica = _fp8_transfer_fixture(monkeypatch, 1, fused)
    destination._publish_cross_server_pairs(plan)
    ticket = destination._cross_pending_batches[0]
    assert ticket["destination_banks"] is destination.replica_fp8_weights
    assert len(ticket["works"]) == len(received) == len(sent)
    expected_replica = canonical_replica if fused else destination.replica_fp8_weights
    assert len(expected_replica) == expected_parts
    receive_views = [tensor for index in range(4) for packed, scale in expected_replica
                     for tensor in (packed[index].view(torch.uint8), scale[index])]
    assert [tensor.data_ptr() for tensor in received] == [tensor.data_ptr() for tensor in receive_views]
    for sender, receiver in zip(sent, received):
        assert sender.shape == receiver.shape and sender.dtype == receiver.dtype
    # Fusing changes message boundaries but neither the total payload nor scale bytes.
    expected_bytes = sum(t[0].numel() * t.element_size() for pair in home for t in pair)
    assert sum(t.numel() * t.element_size() for t in sent) == 4 * expected_bytes


@pytest.mark.parametrize("fused", [False, True])
@pytest.mark.parametrize("malformed", ["missing", "extra"])
def test_staged_transfer_rejects_missing_parts_before_native_post(monkeypatch, fused, malformed):
    from probeep_runtime.musa_experts import _CrossPublishUpdate
    value, _, operations, canonical_home, _ = _fp8_transfer_fixture(monkeypatch, 0, fused)
    selected = canonical_home if fused else value.home_fp8_weights
    selected = selected[:-1] if malformed == "missing" else (*selected, selected[0])
    incomplete = [tuple((packed[:1].clone(), scale[:1].clone())
                        for packed, scale in selected)]
    with pytest.raises(ValueError, match="part|bank|staging"):
        value.transfer_weight_batch(_CrossPublishUpdate(transfers=((1, 16, 0),)),
            defer_wait=True, migration_batch=True, staging_batches=incomplete)
    assert operations == []


@pytest.mark.parametrize("failure", [None, "partial_post", "no_handle"])
def test_async_producer_owns_endpoints_before_first_post(monkeypatch, failure):
    monkeypatch.setenv("PROBEEP_CROSS_SERVER_ASYNC", "1")
    value = runtime()
    value._cross_ready_slots = set()
    value._cross_ready_experts = {}
    value._cross_publish_weight_version = 0
    value._cross_posted_pairs = {}
    value._cross_pending_batches = []
    value.pending_requests = []
    value.home_fp8_weights = ((torch.tensor([[11.], [22.]]), torch.ones(2, 1)),)
    value.replica_fp8_weights = ((torch.zeros(1, 1), torch.zeros(1, 1)),)
    source_banks, destination_banks = value.home_fp8_weights, value.replica_fp8_weights
    value._cross_server_pair_cap = lambda: 0
    value._global_cross_transfers = lambda: ((0, 2, 2),)
    value._cross_publish_todo = lambda transfers, **kw: list(transfers)
    sets = [[(torch.empty(1), torch.empty(1))]]
    value._cross_server_staging_sets = lambda count: sets
    value._cross_publish_payload_bytes = lambda slot: 8
    def post(update, *, defer_wait, staging_batches, bank_ticket,
             migration_batch):
        assert defer_wait
        assert migration_batch is True
        assert len(staging_batches) == len(update.transfers)
        assert len(value._cross_pending_batches) == 1
        state = value._cross_pending_batches[0]
        assert bank_ticket is state
        assert state["source_banks"] is source_banks
        assert state["destination_banks"] is destination_banks
        assert state["staging"] == []
        assert staging_batches == [None]
        assert state["posting_complete"] is False
        assert not value._cross_ready_slots
        if failure != "no_handle":
            value.pending_requests.append(_CompletedWork())
        if failure == "partial_post":
            raise RuntimeError("partial native post")
    value.transfer_weight_batch = post
    if failure:
        with pytest.raises(RuntimeError):
            value._publish_cross_server_pairs(((0, 2, 2),))
        state = value._cross_pending_batches[0]
        assert state["posting_failed"] and not state["posting_complete"]
        assert state["destination_banks"] is destination_banks
        assert state["staging"] == []
        assert value.pending_requests == []
        assert not value._drain_cross_server_publishes()
        with pytest.raises(RuntimeError, match="post failed"):
            value._reap_cross_server_publishes()
        assert not value._cross_ready_slots and not value._cross_ready_experts
    else:
        assert value._publish_cross_server_pairs(((0, 2, 2),)) == 8
        assert value._cross_pending_batches == []
        assert value._cross_ready_experts == {(0, 2): (2, 0)}


def test_next_layer_collective_retires_writer_at_its_owning_layer(monkeypatch):
    monkeypatch.setattr(MusaExpertRuntime, "_cross_publish_runtimes", {})
    first, next_layer = runtime(), runtime()
    for value in (first, next_layer):
        del value._cross_ready_slots
        value.metadata = object()
        value._cross_publish_weight_version = 0
        value.replica_fp8_weights = ((torch.ones(1), torch.ones(1)),)
        value._cross_publish_payload_bytes = lambda slot: 8
        value.normal_cross_server_trace = False
        value._cross_publish_bookkeeping()
    state = dict(works=[_CompletedWork()], transfers=[(0, 2, 2)],
                 weight_version=0, posting_complete=True,
                 destination_banks=first.replica_fp8_weights,
                 completion_event=None, deadline=float("inf"), posted_at=None)
    first._cross_pending_batches.append(state)
    next_layer._wait_cross_server_publishes_before_collective()
    assert first._cross_pending_batches == []
    assert first._cross_ready_experts == {(0, 2): (2, 0)}
    assert not next_layer._cross_ready_experts
    assert next_layer._cross_pending_batches == []


def test_fresh_cross_capable_layer_drains_previous_writer_before_readiness_collect(monkeypatch):
    monkeypatch.setenv("PROBEEP_NORMAL_PREFETCH", "0")
    monkeypatch.setenv("PROBEEP_NORMAL_GATE_PERIOD", "1")
    monkeypatch.setenv("PROBEEP_PLAN_SKIP_COUNTS_GATHER", "0")
    monkeypatch.setenv("PROBEEP_CROSS_SERVER_ASYNC_DIAGNOSTIC", "0")
    monkeypatch.setattr(MusaExpertRuntime, "_cross_publish_runtimes", {})
    first, next_layer = runtime(), runtime()
    metadata = object()
    del first._cross_ready_slots
    first.metadata = metadata
    first._cross_publish_weight_version = 0
    first.replica_fp8_weights = ((torch.ones(1), torch.ones(1)),)
    first._cross_publish_payload_bytes = lambda slot: 8
    first.normal_cross_server_trace = False
    first._cross_publish_bookkeeping()
    first._cross_pending_batches.append(dict(
        works=[_CompletedWork()], transfers=[(0, 2, 2)],
        weight_version=0, posting_complete=True,
        destination_banks=first.replica_fp8_weights,
        completion_event=None, deadline=float("inf"), posted_at=None))

    # A new layer has not produced a placement or posted any local copy yet.
    next_layer.metadata = metadata
    next_layer.normal_cross_server_enabled = True
    next_layer._normal_cross_server_active = False
    next_layer._cross_pending_batches = []
    next_layer.replica_policy = "transfer"
    next_layer.planner_extension = None
    next_layer.normal_admission = None
    next_layer.planner = object()
    next_layer.dynamic_plan_calls = 0
    next_layer._plan_marks = None
    next_layer.counts = torch.empty((2, 4), dtype=torch.int32)
    next_layer._normal_gate_histogram = torch.ones(4, dtype=torch.int32)
    next_layer._normal_gate_planner_topk = next_layer.selected

    class CollectReached(Exception):
        pass

    def collect(histogram, counts, group, *, runtime, prepare, source_rows):
        assert runtime is next_layer and group is metadata and prepare is None
        assert source_rows == next_layer.tokens
        assert not first._cross_pending_batches, "previous layer writer overlaps readiness collective"
        assert first._cross_ready_experts == {(0, 2): (2, 0)}
        assert not next_layer._cross_ready_experts, "completion belongs to the writer's bank"
        raise CollectReached

    next_layer.cross_readiness_metadata = SimpleNamespace(collect=collect)
    with pytest.raises(CollectReached):
        next_layer._plan_impl(native_only=True)
    assert next_layer.dynamic_plan_calls == 1
    assert not next_layer._normal_cross_server_active


def test_completed_old_bank_ticket_cannot_publish_into_replacement():
    value = runtime()
    old_banks = ((torch.ones(1), torch.ones(1)),)
    value.replica_fp8_weights = ((torch.zeros(1), torch.zeros(1)),)
    value._cross_ready_slots = set()
    value._cross_publish_weight_version = 0
    state = {"works": [_CompletedWork()], "weight_version": 0,
             "destination_banks": old_banks, "posting_complete": True, "transfers": [(0, 2, 2)]}
    value._cross_pending_batches = [state]
    assert value._reap_cross_server_publishes() == 0
    assert not value._cross_ready_slots and not value._cross_ready_experts
    assert value._cross_pending_batches == []


@pytest.mark.parametrize("missing", ["posting_complete", "destination_banks"])
def test_completed_work_with_missing_ticket_metadata_never_publishes(missing):
    value = runtime()
    value._cross_ready_slots = set()
    value._cross_publish_weight_version = 0
    value.replica_fp8_weights = ((torch.zeros(1), torch.zeros(1)),)
    state = {"works": [_CompletedWork()], "weight_version": 0,
             "posting_complete": True, "destination_banks": value.replica_fp8_weights,
             "transfers": [(0, 2, 2)]}
    del state[missing]
    value._cross_pending_batches = [state]
    with pytest.raises(RuntimeError):
        value._reap_cross_server_publishes()
    assert value._cross_pending_batches == [state]
    assert not value._cross_ready_slots and not value._cross_ready_experts


def test_deferred_publish_commits_expert_and_version_stamp():
    value = runtime()
    value._cross_publish_weight_version = 7
    value._cross_pending_batches = [{
        "works": [_CompletedWork()],
        "transfers": [(0, 2, 2)],
        "weight_version": 7,
        "posted_at": None,
    }]
    value.replica_fp8_weights = ((torch.ones(1), torch.ones(1)),)
    value._cross_pending_batches[0].update(destination_banks=value.replica_fp8_weights, posting_complete=True)
    value._cross_publish_payload_bytes = lambda slot: 16
    value.normal_cross_server_trace = False
    assert value._reap_cross_server_publishes() == 16
    assert value._cross_ready_slots == {(0, 2)}
    assert value._cross_ready_experts == {(0, 2): (2, 7)}


def test_deferred_publish_stale_ticket_never_exposes_slot():
    value = runtime()
    value._cross_publish_weight_version = 8
    value._cross_ready_slots = set()
    value._cross_ready_experts = {}
    value._cross_pending_batches = [{
        "works": [_CompletedWork()],
        "transfers": [(0, 2, 2)],
        "weight_version": 7,
        "posted_at": None,
    }]
    value.replica_fp8_weights = ((torch.ones(1), torch.ones(1)),)
    value._cross_pending_batches[0].update(destination_banks=value.replica_fp8_weights, posting_complete=True)
    value._cross_publish_payload_bytes = lambda slot: 16
    value.normal_cross_server_trace = False
    assert value._reap_cross_server_publishes() == 0
    assert value._cross_ready_slots == set()
    assert value._cross_ready_experts == {}
    assert value._cross_pending_batches == []


@pytest.mark.parametrize("fault", ["invalid_slot", "payload_error", "unknown_version"])
def test_deferred_publish_validates_all_entries_before_commit(fault):
    value = runtime()
    value._cross_ready_slots = set()
    value._cross_publish_weight_version = None if fault == "unknown_version" else 7
    state = {"works": [_CompletedWork()], "transfers": [(0, 2, 2), (0, 3, 3)],
             "weight_version": value._cross_publish_weight_version, "posted_at": None}
    value._cross_pending_batches = [state]
    slots = 1 if fault == "invalid_slot" else 2
    value.replica_fp8_weights = ((torch.ones(slots), torch.ones(slots)),)
    state.update(destination_banks=value.replica_fp8_weights, posting_complete=True)
    def payload(slot):
        if fault == "payload_error" and slot == 1:
            raise RuntimeError("payload accounting failed")
        return 16
    value._cross_publish_payload_bytes = payload
    with pytest.raises((ValueError, RuntimeError)):
        value._reap_cross_server_publishes()
    assert value._cross_ready_slots == set()
    assert value._cross_ready_experts == {}
    assert value._cross_pending_batches == [state]


@pytest.mark.parametrize("release", ["reap_version", "reap_bank", "cancelled_drain"])
@pytest.mark.parametrize("endpoint", [True, False])
def test_obsolete_writer_owns_storage_until_stream_event(release, endpoint):
    value = runtime()
    value._cross_ready_slots.clear()
    value._cross_publish_weight_version = 7
    banks = ((torch.ones(1), torch.ones(1)),)
    value.replica_fp8_weights = tuple(list(banks)) if release == "reap_bank" else banks
    event = SimpleNamespace(done=False)
    event.query = lambda: event.done
    ticket = dict(destination_banks=banks, completion_event=event,
                  works=[_CompletedWork()] if endpoint else [], posting_complete=True,
                  weight_version=6 if release == "reap_version" else 7,
                  transfers=[(0, 2, 2)], staging=[object()])
    value._cross_pending_batches = [ticket]
    value._cross_server_publish_disabled = release == "cancelled_drain"
    assert value._reap_cross_server_publishes() == 0
    assert value._cross_pending_batches == [ticket]
    event.done = True
    assert value._reap_cross_server_publishes() == 0
    assert value._cross_pending_batches == []
    assert not value._cross_ready_slots and not value._cross_ready_experts


def test_stale_pending_writer_retains_staging_until_completion():
    value = runtime()
    value._cross_ready_slots = set()
    value._cross_publish_weight_version = 8
    work = SimpleNamespace(done=False)
    work.is_completed = lambda: work.done
    work.wait = lambda: True
    staging = object()
    state = {"works": [work], "transfers": [(0, 2, 2)],
             "weight_version": 7, "staging": [staging], "posted_at": None}
    value._cross_pending_batches = [state]
    value.replica_fp8_weights = ((torch.ones(1), torch.ones(1)),)
    value._cross_pending_batches[0].update(destination_banks=value.replica_fp8_weights, posting_complete=True)
    assert value._reap_cross_server_publishes() == 0
    assert value._cross_pending_batches[0]["staging"][0] is staging
    assert value._cross_ready_slots == set()
    work.done = True
    assert value._reap_cross_server_publishes() == 0
    assert value._cross_pending_batches == []
    assert value._cross_ready_experts == {}


def pending_writer(value):
    work = SimpleNamespace(done=False, fail=False)
    def query():
        if work.fail:
            raise RuntimeError("work query failed")
        return work.done
    work.is_completed = query
    state = {"works": [work], "staging": [object()], "transfers": [(0, 2, 2)],
             "weight_version": 0, "deadline": -1, "posted_at": None,
             "posting_complete": True}
    value._cross_pending_batches = [state]
    return work, state


def test_abandon_keeps_pending_storage_and_remains_explicit_error():
    value = runtime()
    work, state = pending_writer(value)
    value._cross_pending_publish = object()
    plan = value._cross_pending_publish
    value._cross_ready_experts[(0, 2)] = (2, 0)
    with pytest.raises(RuntimeError, match="refusing rank-local"):
        value._abandon_cross_server_publish("publish_timeout")
    assert value._cross_server_publish_disabled
    assert not value._normal_cross_server_active
    assert value._cross_pending_batches == [state]
    assert value._cross_pending_publish is plan
    assert value._cross_ready_slots == set() and value._cross_ready_experts == {}
    assert value._reap_cross_server_publishes() == 0
    assert value._cross_pending_batches == [state]
    work.done = True
    assert value._reap_cross_server_publishes() == 0
    assert value._cross_pending_batches == []
    assert value._cross_ready_slots == set() and value._cross_ready_experts == {}


def test_version_rollover_waits_for_old_writer_before_resetting_bookkeeping():
    value = runtime()
    work, state = pending_writer(value)
    value._cross_ready_version = 0
    value._cross_posted_pairs = {(0, 2): (2, 0)}
    value._cross_published_total = 1
    value._cross_ready_experts[(0, 2)] = (2, 0)
    value.cache.invalidate()
    assert value.cache.weight_version != 0
    with pytest.raises(RuntimeError, match="requires completed writer drain"):
        value._cross_publish_bookkeeping()
    assert value._cross_ready_version == 0
    assert value._cross_posted_pairs == {(0, 2): (2, 0)}
    assert value._cross_pending_batches == [state]
    work.done = True
    assert value._cross_publish_bookkeeping() == {}
    assert value._cross_ready_experts == {} and value._cross_ready_slots == set()
    assert value._cross_published_total == 0
    assert value._cross_ready_version == value.cache.weight_version


def test_drain_query_failure_does_not_release_any_ticket():
    value = runtime()
    work, state = pending_writer(value)
    done = {"works": [_CompletedWork()], "staging": [object()],
            "posting_complete": True}
    value._cross_pending_batches = [done, state]
    work.fail = True
    with pytest.raises(RuntimeError, match="work query failed"):
        value._drain_cross_server_publishes()
    assert value._cross_pending_batches == [done, state]


def test_pending_publish_without_handle_is_not_a_completion_proof():
    value = runtime()
    state = {"works": [], "staging": [object()]}
    value._cross_pending_batches = [state]
    assert not value._drain_cross_server_publishes()
    assert value._cross_pending_batches == [state]
    value.replica_fp8_weights = None
    with pytest.raises(RuntimeError, match="posting is not complete"):
        value._reap_cross_server_publishes()
    assert value._cross_pending_batches == [state]


def test_pending_publish_blocks_ipc_retirement():
    value = runtime()
    work, state = pending_writer(value)
    closed = []
    value.weight_ipc = SimpleNamespace(closed=False, close=lambda **kw: closed.append(kw))
    assert value.retire_normal_data_plane() is False
    assert closed == []
    work.done = True
    assert value.retire_normal_data_plane() is False  # not explicitly drained yet
    assert value._drain_cross_server_publishes()
    assert value.retire_normal_data_plane() is True
    assert len(closed) == 1


@pytest.mark.parametrize("event_state", ["pending", "complete", "missing", "error"])
def test_retirement_waits_for_consumer_completion_event(event_state):
    value = runtime()
    calls = []
    def query():
        if event_state == "error":
            raise RuntimeError("consumer query failed")
        return event_state == "complete"
    event = None if event_state == "missing" else SimpleNamespace(query=query)
    value.gpu_replica_cache = SimpleNamespace(
        consumer_active=False, consumer_done_pending=True, consumer_done=event,
        pull_submitted=False)
    cache = value.gpu_replica_cache
    value.weight_ipc = SimpleNamespace(closed=False, close=lambda **kw: calls.append(kw))
    if event_state == "error":
        with pytest.raises(RuntimeError, match="consumer query failed"):
            value.retire_normal_data_plane()
    else:
        assert value.retire_normal_data_plane() is (event_state == "complete")
    if event_state == "complete":
        assert len(calls) == 1
        assert value.gpu_replica_cache is None
        assert not cache.consumer_done_pending
    else:
        assert calls == []
        assert value.gpu_replica_cache is cache
        assert cache.consumer_done_pending


def test_shared_cross_choice_writer_masks_poisoned_padding():
    value = runtime()
    value._cross_ready_experts[(0, 2)] = (2, 0)
    assert value._route_resident_cross_layout(value.selected)
    target = torch.full_like(value.selected, -999)
    value._route_normal_cross_choices(torch.full_like(value.selected, -1), target)
    assert (target == -1).all()


@pytest.mark.parametrize("cpu_control", [False, True], ids=["data_group", "cpu_control_group"])
@pytest.mark.parametrize("local_updates", [(False, True), (True, False), (False, False), (True, True)])
def test_final_cross_admission_agrees_publish_participation_without_changing_owner_routes(
    monkeypatch, cpu_control, local_updates
):
    from probeep_runtime import musa_experts

    monkeypatch.setenv("DEEPEP_RANKS_PER_SERVER", "1")
    monkeypatch.setattr(dist, "is_available", lambda: True)
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    metadata, control = object(), object() if cpu_control else None
    values = [_dynamic_cross_sync_fixture(monkeypatch) for _ in local_updates]
    requested, assigned = [[2], [-1]], [[0, 0, 1], [0, 0, 0]]
    demand, expert_counts = [[0, 0, 3, 0], [1, 0, 0, 1]], [1, 1, 3, 1]
    for rank, value in enumerate(values):
        value.rank = rank
        value.metadata, value.reuse_metadata = metadata, control
        if cpu_control:
            value._reuse_cpu_vote = value._normal_plan_cache_vote
        value.normal_cross_server_enabled = True
        value._cross_server_enabled_now = lambda: True
        value.normal_admission = object()
        value._normal_admission_costs = lambda value=value: value.normal_admission
        value.normal_alignment, value.dynamic_plan_calls = 1, 0
        value.normal_no_migration_fast_exit = True
        value.normal_placement = {"replica_expert": value.replicas}
        value.counts = torch.tensor(demand, dtype=torch.int32)
        value._derive_cross_server_requests = lambda rows, counts: rows
        value._cross_ready_slots.clear()
        value._cross_ready_experts.clear()
        value._active_static_plan_key = None
    pointers = [value._normal_plan_cache_vote.data_ptr() for value in values]
    votes = [[] for _ in values]
    active_rank = 0

    def admit(cache, rows, assigned_rows, counts, version, costs, **kwargs):
        assert cache is values[active_rank].cache
        assert rows == requested and assigned_rows == assigned and counts == expert_counts
        update = cache.prepare_resident(rows, version) if local_updates[active_rank] else None
        assert update is None or not update.transfers
        return update, dict(admitted_count=int(update is not None),
                            predicted_net_gain_ms=0.5 if update is not None else 0.0,
                            admitted_pairs=[(0, 2)] if update is not None else [])

    def all_reduce(vote, *, op, group):
        value = values[active_rank]
        assert op == dist.ReduceOp.MAX
        assert group is (control if cpu_control else metadata)
        assert vote is value._normal_plan_cache_vote
        assert vote.data_ptr() == pointers[active_rank]
        assert vote.dtype == torch.int32 and vote.numel() == 1
        assert vote.device.type == "cpu"
        votes[active_rank].append(int(vote.item()))
        vote.fill_(int(any(local_updates)))

    monkeypatch.setattr(musa_experts, "admit_normal_replicas", admit)
    monkeypatch.setattr(dist, "all_reduce", all_reduce)
    for _ in range(2):
        for rank, value in enumerate(values):
            active_rank = rank
            value._normal_cross_server_active = True
            value._normal_cross_has_choices = False
            value._normal_plan_host_metadata = (0, value.normal_placement,
                (requested, assigned, None, expert_counts, demand))
            value._normal_cross_deferred_registered = False
            generation = value.cache.generation
            assert value.sync_weights(0) == 0
            assert value._normal_cross_server_active is any(local_updates)
            assert not value._normal_cross_deferred_registered, "zero transfers must not schedule a bulk union"
            assert value.cache.generation == generation + int(local_updates[rank])
            assert value.normal_admission_report["admitted_count"] == int(local_updates[rank])
            if not local_updates[rank]:
                assert getattr(value, "_normal_cross_deferred_update", None) is None
            assert getattr(value, "_normal_cross_deferred_update", None) is None or \
                not value._normal_cross_deferred_update.transfers
            expected = value.selected // value.home * value.slots + value.selected % value.home
            expected[value.selected < 0] = -1
            torch.testing.assert_close(value.normal_route_ids(), expected)
            assert not value._cross_ready_experts
            assert value._normal_plan_cache_vote.data_ptr() == pointers[rank]
            if cpu_control:
                assert value._normal_plan_cache_vote is value._reuse_cpu_vote
    assert votes == [[int(local)] * 2 for local in local_updates]


@pytest.mark.parametrize("cpu_control", [False, True], ids=["data_group", "cpu_control_group"])
@pytest.mark.parametrize("states", [(0, 0), (0, 1), (1, 1), (0, 2), (1, 2), (2, 2)])
def test_cross_publish_union_only_for_real_transfers_preserves_ready_routes_and_pending_reap(
    monkeypatch, cpu_control, states
):
    from probeep_runtime import musa_experts

    monkeypatch.setenv("DEEPEP_RANKS_PER_SERVER", "1")
    monkeypatch.setattr(dist, "is_available", lambda: True)
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    metadata, control = object(), object() if cpu_control else None
    values = [_dynamic_cross_sync_fixture(monkeypatch) for _ in states]
    requested, assigned = [[2], [-1]], [[0, 0, 1], [0, 0, 0]]
    demand, expert_counts = [[0, 0, 3, 0], [1, 0, 0, 1]], [1, 1, 3, 1]
    union_calls, reaps, votes, pending = [], [0, 0], [], []
    for rank, value in enumerate(values):
        value.rank = rank
        value.metadata, value.reuse_metadata = metadata, control
        if cpu_control:
            value._reuse_cpu_vote = value._normal_plan_cache_vote
        value.normal_cross_server_enabled = True
        value._cross_server_enabled_now = lambda: True
        value.normal_admission = object()
        value._normal_admission_costs = lambda value=value: value.normal_admission
        value.normal_alignment, value.dynamic_plan_calls = 1, 0
        value.normal_no_migration_fast_exit = True
        value.normal_placement = {"replica_expert": value.replicas}
        value.counts = torch.tensor(demand, dtype=torch.int32)
        value._normal_plan_host_metadata = (0, value.normal_placement,
            (requested, assigned, None, expert_counts, demand))
        value._derive_cross_server_requests = lambda rows, counts: rows
        value._active_static_plan_key = None
        value.home_fp8_weights = ((torch.ones(2, 4), torch.ones(2, 1)),)
        value.replica_fp8_weights = ((torch.ones(1, 4), torch.ones(1, 1)),)
        value._cross_publish_weight_version = 0
        value._normal_cross_deferred_posts = 0
        value._cross_ready_slots.clear()
        if states[rank] == 1:
            value._cross_ready_slots.add((0, 2))
            value._cross_ready_experts[(0, 2)] = (2, 0)
        elif states[rank] == 2:
            value.cache = ReplicaCache(2, 2, 1)
            value.cache.weight_version = 0
        ticket = dict(works=[SimpleNamespace(is_completed=lambda: False)],
            transfers=[(1, 2, 0)], weight_version=0, posting_complete=True,
            destination_banks=value.replica_fp8_weights, completion_event=None,
            deadline=float("inf"), posted_at=None)
        value._cross_pending_batches = [ticket]
        pending.append(ticket)
        original_reap = value._reap_cross_server_publishes

        def reap(rank=rank, original=original_reap):
            reaps[rank] += 1
            return original()

        def union(rank=rank, value=value):
            union_calls.append((rank, value._cross_publish_local_transfers))
            # The union boundary is tested here; no CPU stand-in claims a copy.
            return ()

        value._reap_cross_server_publishes = reap
        value._global_cross_transfers = union
    pointers = [value._normal_plan_cache_vote.data_ptr() for value in values]
    active_rank = 0

    def admit(cache, rows, assigned_rows, counts, version, costs, **kwargs):
        state = states[active_rank]
        update = (None if state == 0 else cache.prepare_resident(rows, version)
                  if state == 1 else cache.prepare(rows, version))
        assert update is None or bool(update.transfers) is (state == 2)
        return update, dict(admitted_count=int(state > 0),
            predicted_net_gain_ms=0.5 if state else 0.0,
            admitted_pairs=[(0, 2)] if state else [])

    def all_reduce(vote, *, op, group):
        assert op == dist.ReduceOp.MAX and group is (control if cpu_control else metadata)
        assert vote is values[active_rank]._normal_plan_cache_vote
        assert vote.data_ptr() == pointers[active_rank]
        votes.append((active_rank, int(vote.item())))
        vote.fill_(max(states))

    monkeypatch.setattr(musa_experts, "admit_normal_replicas", admit)
    monkeypatch.setattr(dist, "all_reduce", all_reduce)
    for rank, value in enumerate(values):
        active_rank = rank
        assert value.sync_weights(0) == 0
        assert value._normal_cross_server_active is (max(states) > 0)
        routes = value.normal_route_ids()
        owner = value.selected // value.home * value.slots + value.selected % value.home
        owner[value.selected < 0] = -1
        if states[rank] == 1:
            assert bool((routes == 2).any()), "ready residents lost their physical routes"
            assert_same_experts(value, routes)
        else:
            torch.testing.assert_close(routes, owner)
        assert value.post_normal_cross_migration() == 0
        assert reaps[rank] > 0, "skipping a union must still service the pending completion owner"
        assert value._cross_pending_batches == [pending[rank]]
    if max(states) < 2:
        assert union_calls == [], "resident-only execution paid an empty bulk union"
    else:
        assert [rank for rank, _ in union_calls] == [0, 1], "all bystanders must join real copies"
        for rank, local in union_calls:
            assert bool(local) is (states[rank] == 2)
    assert votes == list(enumerate(states))


def test_identical_ready_cross_layout_reuses_choice_table_across_cache_commits(monkeypatch):
    from probeep_runtime import musa_experts

    monkeypatch.setenv("DEEPEP_RANKS_PER_SERVER", "1")
    value = runtime()
    value._cross_ready_experts[(0, 2)] = (2, 0)
    value.normal_admission_report = dict(admitted_pairs=[(0, 2)])
    original = musa_experts.choice_table_rows
    builds = []

    def build(*args, **kwargs):
        builds.append(kwargs["max_choices"])
        return original(*args, **kwargs)

    monkeypatch.setattr(musa_experts, "choice_table_rows", build)
    generations, pointers, routes = [], [], []
    for selected in (torch.tensor([[2, 0], [2, -1], [2, 3]]),
                     torch.tensor([[0, 2], [-1, 2], [3, 2]])):
        update = value.cache.prepare_resident([[2], [-1]], 0)
        assert not update.transfers
        value.cache.commit(update)
        value.selected.copy_(selected)
        assert value._route_resident_cross_layout(value.selected, committed_update=update)
        generations.append(value.placement_generation)
        pointers.append(value._resident_cross_choice_table.data_ptr())
        current = value.normal_route_ids().clone()
        assert_same_experts(value, current)
        assert bool((current == 2).any())
        routes.append(current)
    assert generations[1] == generations[0] + 1
    assert not torch.equal(routes[0], routes[1]), "current input tokens must be routed again"
    assert len(builds) == 1, "unchanged residents/ready/admission rebuilt the choice table"
    assert pointers[0] == pointers[1]
