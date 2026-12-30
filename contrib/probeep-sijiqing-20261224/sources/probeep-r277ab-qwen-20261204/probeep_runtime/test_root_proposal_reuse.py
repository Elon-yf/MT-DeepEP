"""CPU ownership and behavior contracts for root-local logical proposals."""
from contextlib import nullcontext
from dataclasses import replace
import gc
import math
from types import SimpleNamespace
import weakref

import pytest
import torch

from probeep_runtime import proposal_reuse as proposals
from probeep_runtime.musa_experts import MusaExpertRuntime


PRICES = dict(group_copy_rows=0.0, group_fixed_rows=100.0, group_alignment=256)


class Root:
    def __init__(self, generation=1):
        self.generation = generation
        self.normal_proposal = None


class Extension:
    owner_group_costed = True
    owner_group_split = (4, 2, 2, 2)

    def __init__(self):
        self.config_calls = 0

    def get_planner_config(self):
        self.config_calls += 1
        return dict(experts=8, topk=2, hidden=4, intermediate=2, world=4,
                    ranks_per_server=2, replica_slots=2, max_tokens=4096,
                    owner_group_split=True)


class BorrowedPlanner:
    """Match the native export's borrowed storage and capacity contract."""
    def __init__(self, capacity=512):
        self.calls = 0
        self.state = dict(tokens=capacity,
            tokens_per_expert_prefix=torch.zeros((4, 8), dtype=torch.int32),
            alloc_prefix=torch.zeros((8, 4), dtype=torch.int32),
            initial_alloc=torch.zeros((8, 4), dtype=torch.int32),
            expert_slot=torch.zeros((4, 8), dtype=torch.int32))

    def export_cached_state(self):
        return dict(self.state)


@pytest.fixture
def family(monkeypatch):
    monkeypatch.setenv('DEEPEP_RANKS_PER_SERVER', '2')
    monkeypatch.setenv('PROBEEP_MUSA_GPU_REPLICA_CACHE', '0')
    state = SimpleNamespace(root=Root(), extension=Extension(), group=object())
    holder = [state.root]
    state.holder = holder

    def runtime(*, counts=None):
        value = MusaExpertRuntime.__new__(MusaExpertRuntime)
        value.normal_root_forward_provider = lambda: holder[0]
        value.device, value.stream = torch.device('cpu'), None
        value.rank, value.world, value.home, value.slots = 0, 4, 2, 4
        value.hidden, value.intermediate, value.topk = 4, 2, 2
        value.tokens, value.planner_capacity, value.normal_alignment = 500, 512, 256
        value.fixed_planner, value.ffn_mode, value.replica_policy = True, 'fp8', 'transfer'
        value.normal_executor = object()
        value.normal_admission = dict(min_gain_ms=0.488, control_ms=0.488, horizon=4)
        value.planner_extension, value.planner = state.extension, BorrowedPlanner()
        value.planner_selected = torch.zeros((512, 2), dtype=torch.int64)
        value._active_static_plan_key, value.static_plans = None, {}
        value.data_graph = value.dispatch_graph = value.migration_budget = None
        value.gpu_replica_cache = value.normal_prefetch_cache = value.normal_prefetch_submit = None
        value.defer_gpu_replica_cache = False
        value.normal_cross_server_enabled, value._normal_cross_server_active = True, True
        value.uses_cross_server_now, value._cross_server_plan_mode = lambda: True, lambda: 'python'
        value._cross_server_placement_limit = lambda: 0
        value.metadata = state.group
        value.counts = (torch.arange(32, dtype=torch.int32).view(4, 8)
                        if counts is None else counts.clone())
        value._normal_counts_host = value.counts
        value.dynamic_plan_calls = 7
        replicas = torch.tensor([[-1, -1], [0, 1], [-1, -1], [-1, -1]], dtype=torch.int32)
        slots = torch.full((4, 4), -1, dtype=torch.int32)
        slots[:, :2] = torch.arange(8, dtype=torch.int32).view(4, 2)
        slots[:, 2:] = replicas
        assigned = torch.arange(16, dtype=torch.int32).view(4, 4)
        value.normal_placement = dict(slot_expert=slots, replica_expert=replicas, slot_count=assigned)
        value._normal_plan_host_metadata = (value.dynamic_plan_calls, value.normal_placement,
            (replicas.tolist(), assigned.tolist(), [10, 20, 30, 40],
             value.counts.sum(0).tolist(), value.counts.tolist()))
        value._cross_plan_replicas_host = ((99,),)
        value._normal_cross_has_choices = True
        value._normal_cross_route_choices = torch.ones(1)
        value._normal_cross_route_counts = torch.ones(1)
        value._normal_cross_admitted = {(3, 7)}
        value._cross_derived_demand = {(3, 7): 999}
        value.cache, value._cross_ready_experts = object(), {(1, 2): (0, 0)}
        value.normal_admission_report = {'admitted_pairs': [(1, 0)]}
        return value

    state.runtime = runtime
    return state


def captured(family):
    producer = family.runtime()
    key = proposals.normal_proposal_key(producer, PRICES)
    assert key is not None and proposals.capture_normal_proposal(producer, key)
    return producer, key


def test_capture_is_independent_of_all_seven_borrowed_tensors_and_host_metadata(family):
    producer, key = captured(family)
    frozen = family.root.normal_proposal
    expected_placement = {name: tensor.clone() for name, tensor in frozen.placement.items()}
    for tensor in producer.normal_placement.values():
        tensor.fill_(777)
    for name in proposals._ROUTE:
        producer.planner.state[name].fill_(888)
    producer._normal_plan_host_metadata[2][0][1][0] = 999
    producer.counts.fill_(999)
    consumer = family.runtime()
    shared = proposals.take_normal_proposal(consumer, proposals.normal_proposal_key(consumer, PRICES))
    assert shared is not None and shared['route_state']['tokens'] == consumer.planner_capacity
    for name, expected in expected_placement.items():
        assert torch.equal(shared['placement'][name], expected)
    assert all(not tensor.any() for name, tensor in shared['route_state'].items() if name != 'tokens')
    assert consumer._cross_plan_replicas_host[1] == (0, 1)
    assert family.root.normal_proposal.key == key and frozen.event is None


def test_each_consumer_has_private_placement_and_mutable_host_metadata(family):
    captured(family)
    first, second = family.runtime(), family.runtime()
    first.dynamic_plan_calls, second.dynamic_plan_calls = 19, 32
    first_cache, first_ready, first_report = first.cache, first._cross_ready_experts, first.normal_admission_report
    a = proposals.take_normal_proposal(first, proposals.normal_proposal_key(first, PRICES))
    b = proposals.take_normal_proposal(second, proposals.normal_proposal_key(second, PRICES))
    for name in proposals._PLACEMENT:
        assert a['placement'][name].data_ptr() != b['placement'][name].data_ptr()
        assert a['placement'][name].data_ptr() != family.root.normal_proposal.placement[name].data_ptr()
        a['placement'][name].fill_(999)
        assert not torch.equal(a['placement'][name], b['placement'][name])
    first._normal_plan_host_metadata[2][0][1][0] = 999
    assert second._normal_plan_host_metadata[2][0][1][0] == 0
    for runtime, shared, generation in [(first, a, 19), (second, b, 32)]:
        assert runtime._normal_plan_host_metadata[:2] == (generation, shared['placement'])
        assert runtime.normal_placement is shared['placement']
        assert runtime._normal_shared_proposal_owner is family.root.normal_proposal
        assert not runtime._normal_cross_has_choices
        assert runtime._normal_cross_route_choices is runtime._normal_cross_route_counts is None
        assert runtime._normal_cross_admitted is None and runtime._cross_derived_demand == {}
        assert runtime._cross_device_requested_cross is None
    assert first.cache is first_cache and first._cross_ready_experts is first_ready
    assert first.normal_admission_report is first_report
    # Native shared_workspace treats these four arrays as read-only inputs.
    assert a['route_state'] is not b['route_state']
    assert all(a['route_state'][name] is b['route_state'][name] for name in proposals._ROUTE)
    a['route_state']['tokens'] = 123
    assert b['route_state']['tokens'] == 512


def test_all_five_metadata_fields_have_private_lists_and_matrix_rows(family):
    captured(family)
    first, second = family.runtime(), family.runtime()
    proposals.take_normal_proposal(first, proposals.normal_proposal_key(first, PRICES))
    proposals.take_normal_proposal(second, proposals.normal_proposal_key(second, PRICES))
    a, b = first._normal_plan_host_metadata[2], second._normal_plan_host_metadata[2]
    frozen = family.root.normal_proposal.host_metadata
    for index in (0, 1, 4):
        assert a[index] is not b[index]
        assert all(left is not right for left, right in zip(a[index], b[index]))
        original = frozen[index][0][0]
        a[index][0][0] += 1
        assert b[index][0][0] == frozen[index][0][0] == original
    for index in (2, 3):
        assert a[index] is not b[index]
        original = frozen[index][0]
        a[index][0] += 1
        assert b[index][0] == frozen[index][0] == original


@pytest.mark.parametrize('change', ['counts', 'rank', 'tokens', 'capacity', 'device_group',
                                  'native_module', 'group_copy_rows', 'group_fixed_rows', 'group_alignment'])
def test_exact_proposal_inputs_must_match(family, change):
    captured(family)
    consumer, prices = family.runtime(), dict(PRICES)
    if change == 'counts':
        # Global expert totals stay equal: source-rank demand is still different.
        consumer.counts.copy_(consumer.counts.flip(0))
    elif change == 'rank':
        consumer.rank = 1
    elif change == 'tokens':
        consumer.tokens = 499
    elif change == 'capacity':
        consumer.planner_capacity = 1024
        consumer.planner_selected = torch.zeros((1024, 2), dtype=torch.int64)
    elif change == 'device_group':
        consumer.metadata = object()
    elif change == 'native_module':
        consumer.planner_extension = Extension()
    else:
        prices[change] += 1
    assert proposals.take_normal_proposal(consumer, proposals.normal_proposal_key(consumer, prices)) is None


def test_exact_counts_are_checked_even_with_the_same_digest_key(family):
    _, key = captured(family)
    consumer = family.runtime()
    consumer.counts.copy_(consumer.counts.flip(0))
    different = proposals.normal_proposal_key(consumer, PRICES)
    forged = replace(different, counts_digest=key.counts_digest)
    assert forged == key
    assert proposals.take_normal_proposal(consumer, forged) is None


@pytest.mark.parametrize('field', ['world', 'home', 'slots', 'hidden', 'intermediate',
                                  'topk', 'normal_alignment'])
def test_all_native_geometry_changes_miss_the_original_proposal(family, field):
    captured(family)
    consumer = family.runtime()
    setattr(consumer, field, getattr(consumer, field) + 1)
    assert proposals.take_normal_proposal(consumer, proposals.normal_proposal_key(consumer, PRICES)) is None


def test_native_float_encoding_ignores_diagnostics_but_distinguishes_warm_enumeration(family):
    runtime = family.runtime()
    base = dict(PRICES, group_copy_rows=1.0)
    a = proposals.normal_proposal_key(runtime, base)
    b = proposals.normal_proposal_key(runtime, dict(base, group_copy_rows=math.nextafter(1.0, 2.0),
                                                   calibration_seed=999, diagnostic_layer=47))
    assert a == b
    runtime.diagnostic_layer = 12
    assert proposals.normal_proposal_key(runtime, base) == a
    assert proposals.normal_proposal_key(runtime, dict(base, group_copy_rows=0.0)) != a


@pytest.mark.parametrize('field,value', [('ffn_mode', 'bf16'), ('replica_policy', 'owner_only'),
    ('fixed_planner', False), ('normal_admission', None), ('normal_executor', None),
    ('gpu_replica_cache', object()), ('normal_prefetch_cache', object()),
    ('normal_prefetch_submit', object()), ('dispatch_graph', object()), ('data_graph', object()),
    ('migration_budget', object()), ('_active_static_plan_key', 'static'),
    ('static_plans', {'static': 1}),
    ('replan_interval', 2)])
def test_unsupported_execution_stays_on_existing_path(family, field, value):
    runtime = family.runtime()
    setattr(runtime, field, value)
    assert proposals.normal_proposal_key(runtime, PRICES) is None
    assert proposals.take_normal_proposal(runtime, None) is None
    assert proposals.capture_normal_proposal(runtime, None) is False


def test_optional_cross_preprice_keeps_its_existing_per_layer_path(family, monkeypatch):
    runtime, key = captured(family)
    monkeypatch.setenv('PROBEEP_CROSS_SERVER_PRICE', '1')
    assert proposals.normal_proposal_key(runtime, PRICES) is None
    assert proposals.take_normal_proposal(runtime, key) is None


@pytest.mark.parametrize('enabled,eligible', [('0', True), ('1', False)])
def test_retired_deferred_flag_only_blocks_an_actually_enabled_gpu_cache(family, monkeypatch, enabled, eligible):
    runtime = family.runtime()
    runtime.defer_gpu_replica_cache = True
    monkeypatch.setenv('PROBEEP_MUSA_GPU_REPLICA_CACHE', enabled)
    assert (proposals.normal_proposal_key(runtime, PRICES) is not None) is eligible


@pytest.mark.parametrize('price', [-1.0, float('nan'), float('inf'), 1e100, True])
def test_unrepresentable_native_price_is_not_a_reuse_key(family, price):
    assert proposals.normal_proposal_key(family.runtime(), dict(PRICES, group_fixed_rows=price)) is None


def test_first_entry_only_and_no_cross_root_or_generation_reuse(family):
    producer, key = captured(family)
    entry = family.root.normal_proposal
    assert proposals.capture_normal_proposal(producer, key) is False
    assert family.root.normal_proposal is entry
    family.root.generation += 1
    assert proposals.take_normal_proposal(producer, key) is None
    family.holder[0] = Root(1)
    assert proposals.take_normal_proposal(producer, key) is None
    assert proposals.take_normal_proposal(producer, proposals.normal_proposal_key(producer, PRICES)) is None
    assert family.holder[0].normal_proposal is None


@pytest.mark.parametrize('stale', ['generation', 'placement', 'counts', 'host_demand', 'inactive'])
def test_stale_capture_is_a_miss_without_partial_publication(family, stale):
    runtime = family.runtime()
    key = proposals.normal_proposal_key(runtime, PRICES)
    if stale == 'generation':
        runtime.dynamic_plan_calls += 1
    elif stale == 'placement':
        runtime.normal_placement = dict(runtime.normal_placement)
    elif stale == 'counts':
        runtime.counts.add_(1)
    elif stale == 'host_demand':
        runtime._normal_plan_host_metadata[2][4][0][0] += 1
    else:
        runtime._normal_cross_server_active = False
    assert not proposals.capture_normal_proposal(runtime, key)
    assert family.root.normal_proposal is None


def test_malformed_snapshot_and_export_are_rejected(family):
    runtime = family.runtime()
    key = proposals.normal_proposal_key(runtime, PRICES)
    family.root.normal_proposal = {'looks_like_an_entry': True}
    with pytest.raises(ValueError, match='malformed root'):
        proposals.take_normal_proposal(runtime, key)
    family.root.normal_proposal = None
    runtime.planner.state['tokens'] = runtime.tokens
    with pytest.raises(ValueError, match='capacity'):
        proposals.capture_normal_proposal(runtime, key)
    assert family.root.normal_proposal is None


def test_clone_failure_never_publishes_a_partial_entry(family, monkeypatch):
    runtime = family.runtime()
    key = proposals.normal_proposal_key(runtime, PRICES)
    original, calls = torch.Tensor.clone, []

    def fail_third(tensor, *args, **kwargs):
        calls.append(tensor)
        if len(calls) == 3:
            raise RuntimeError('injected clone failure')
        return original(tensor, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, 'clone', fail_third)
    with pytest.raises(RuntimeError, match='injected clone'):
        proposals.capture_normal_proposal(runtime, key)
    assert family.root.normal_proposal is None


def test_snapshot_retains_neither_root_forward_batch_weights_nor_source_runtime(family):
    producer, _ = captured(family)
    consumer = family.runtime()
    proposals.take_normal_proposal(consumer, proposals.normal_proposal_key(consumer, PRICES))
    root = family.root
    root.forward_batch, producer.weights = Root(), Root()
    refs = [weakref.ref(value) for value in (root, root.forward_batch, producer.weights, producer)]
    family.root = family.holder[0] = None
    del root, producer
    gc.collect()
    assert all(reference() is None for reference in refs)
    assert consumer._normal_shared_proposal_owner is not None
    assert consumer._normal_plan_host_metadata[2][0][1] == [0, 1]


def test_declared_cross_stream_wait_precedes_clones_and_storage_tracking(family, monkeypatch):
    captured(family)
    calls = []
    event = object()
    family.root.normal_proposal = replace(family.root.normal_proposal, event=event)
    consumer = family.runtime()
    consumer.stream = SimpleNamespace(wait_event=lambda value: calls.append(('wait', value)))
    monkeypatch.setattr(proposals, '_stream_scope', lambda runtime: nullcontext(runtime.stream))
    monkeypatch.setattr(proposals, '_record_stream',
                        lambda tensor, stream: calls.append(('record_stream', stream)))
    original = torch.Tensor.clone

    def clone(tensor, *args, **kwargs):
        calls.append(('clone', tensor.shape))
        return original(tensor, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, 'clone', clone)
    shared = proposals.take_normal_proposal(consumer, proposals.normal_proposal_key(consumer, PRICES))
    assert shared is not None and calls[0] == ('wait', event)
    assert sum(call[0] == 'clone' for call in calls) == 3
    assert sum(call[0] == 'record_stream' for call in calls) == 10
    assert consumer._normal_shared_proposal_owner.event is event


def test_cpu_mode_does_not_require_an_accelerator_stream_attribute(family):
    producer = family.runtime()
    del producer.stream
    assert proposals.capture_normal_proposal(producer, proposals.normal_proposal_key(producer, PRICES))
    consumer = family.runtime()
    del consumer.stream
    assert proposals.take_normal_proposal(consumer, proposals.normal_proposal_key(consumer, PRICES)) is not None


def test_declared_accelerator_uses_current_stream_not_constructor_stream(family, monkeypatch):
    """CPU tensor storage with a declared backend proves stream choice, not GPU semantics."""
    calls = []

    class Device:
        type, index = 'musa', 0

        def __str__(self):
            return 'declared-musa:0'

        def __eq__(self, other):
            return str(other) in ('cpu', 'declared-musa:0')

        def __ne__(self, other):
            return not self == other

    class Stream:
        def __init__(self, name):
            self.name = name

        def wait_event(self, event):
            calls.append(('wait', self.name, event))

    class Event:
        def record(self, stream):
            calls.append(('event_record', stream.name, self))

    producer_current, consumer_current = Stream('current-producer'), Stream('current-consumer')
    constructor = Stream('stale-constructor')
    backend = SimpleNamespace(active=producer_current)
    backend.current_stream = lambda device: backend.active
    backend.stream = lambda stream: nullcontext(stream)
    backend.Event = Event

    class TorchProxy:
        musa = backend

        def device(self, value):
            return Device()

        def __getattr__(self, name):
            return getattr(torch, name)

    monkeypatch.setattr(proposals, 'torch', TorchProxy())
    monkeypatch.setattr(proposals, '_record_stream',
                        lambda tensor, stream: calls.append(('record_storage', stream.name)))
    original_clone = torch.Tensor.clone

    def clone(tensor, *args, **kwargs):
        if tensor.shape in ((4, 4), (4, 2), (4, 8), (8, 4)):
            calls.append(('clone', backend.active.name))
        return original_clone(tensor, *args, **kwargs)

    producer = family.runtime()
    producer.stream = constructor
    key = proposals.normal_proposal_key(producer, PRICES)
    monkeypatch.setattr(torch.Tensor, 'clone', clone)
    assert proposals.capture_normal_proposal(producer, key)
    event = family.root.normal_proposal.event
    event_index = next(index for index, row in enumerate(calls) if row[0] == 'event_record')
    assert sum(row[0] == 'clone' for row in calls[:event_index]) == 7
    assert calls[event_index] == ('event_record', 'current-producer', event)
    backend.active = consumer_current
    consumer = family.runtime()
    consumer.stream = constructor
    calls.clear()
    assert proposals.take_normal_proposal(consumer, proposals.normal_proposal_key(consumer, PRICES)) is not None
    assert calls[0] == ('wait', 'current-consumer', event)
    assert sum(row[0] == 'clone' for row in calls) == 3
    assert sum(row[0] == 'record_storage' for row in calls) == 10
    assert all(row[1] == 'current-consumer' for row in calls)


def test_native_config_is_frozen_once_per_runtime_extension(family):
    runtime = family.runtime()
    start = family.extension.config_calls
    key = proposals.normal_proposal_key(runtime, PRICES)
    assert proposals.capture_normal_proposal(runtime, key)
    assert proposals.take_normal_proposal(runtime, key) is not None
    assert family.extension.config_calls == start + 1


def test_no_root_never_initializes_or_queries_native_proposal_state(family):
    runtime = family.runtime()
    family.holder[0] = None
    assert proposals.normal_proposal_key(runtime, PRICES) is None
    assert family.extension.config_calls == 0
    assert proposals.capture_normal_proposal(runtime, None) is False


@pytest.mark.parametrize('epoch,owner_epoch,valid', [(8, 8, True), (7, 8, False), (9, 8, False)])
def test_current_cpu_counts_mirror_requires_its_actual_completed_epoch(family, epoch, owner_epoch, valid):
    runtime = family.runtime()
    runtime.counts = SimpleNamespace(device=SimpleNamespace(type='musa'))
    runtime._normal_counts_host_epoch = epoch
    runtime.cross_readiness_metadata = SimpleNamespace(
        counts_epoch=owner_epoch, _current_counts_host=runtime._normal_counts_host,
        _counts_source=runtime.counts)
    assert (proposals.normal_proposal_key(runtime, PRICES) is not None) is valid


def test_device_counts_mirror_cannot_be_borrowed_from_a_different_source(family):
    runtime = family.runtime()
    runtime.counts = SimpleNamespace(device=SimpleNamespace(type='musa'))
    runtime._normal_counts_host_epoch = 8
    runtime.cross_readiness_metadata = SimpleNamespace(counts_epoch=8,
        _current_counts_host=runtime._normal_counts_host, _counts_source=object())
    assert proposals.normal_proposal_key(runtime, PRICES) is None


@pytest.mark.parametrize('partial_expiry', [False, True])
def test_two_actual_layer_plans_share_only_the_proposal_and_still_admit_independently(
        family, monkeypatch, partial_expiry):
    from probeep_runtime import musa_experts
    from probeep_runtime.test_warm_candidate_enumeration import _fixture, GroupProposalPlanner

    class Planner(GroupProposalPlanner):
        def __init__(self):
            super().__init__()
            self.state = BorrowedPlanner(512).state

        def export_cached_state(self):
            return dict(self.state)

    monkeypatch.setattr(musa_experts.dist, 'is_initialized', lambda: False)
    layers = [_fixture(monkeypatch), _fixture(monkeypatch)]
    admission_calls = []
    original_admission = musa_experts.admit_normal_replicas

    def admit(cache, *args, **kwargs):
        admission_calls.append(cache)
        return original_admission(cache, *args, **kwargs)

    monkeypatch.setattr(musa_experts, 'admit_normal_replicas', admit)
    for index, runtime in enumerate(layers):
        runtime.normal_root_forward_provider = lambda: family.holder[0]
        runtime.stream = None  # CPU fixture has no accelerator consumer stream.
        runtime.hidden, runtime.intermediate, runtime.topk = 4, 2, 2
        runtime.fixed_planner, runtime.planner_capacity = True, 512
        runtime.planner_selected = torch.full((512, 2), -1, dtype=torch.int64)
        runtime.planner_routed = torch.empty_like(runtime.planner_selected)
        runtime.planner_extension, runtime.planner = family.extension, Planner()
        if index:
            runtime.selected.copy_(runtime.selected.flip(1))  # Same counts, current token cuts differ.
            if partial_expiry:
                runtime._cross_global_ready_experts.pop((1, 2))
        runtime._plan_impl(native_only=True)
        assert runtime.sync_weights(0, replicas_host=runtime._cross_plan_replicas_host) == 0
        if partial_expiry and index:
            resident = next(row[3] for row in runtime.normal_admission_report['candidates']
                            if row[:2] == [1, 0])
            assert resident is False
        else:
            assert runtime.normal_admission_report['admitted_pairs'] == [(1, 0), (1, 1)]
            assert runtime.normal_admission_report['new_transfers'] == 0
            assert runtime._normal_cross_has_choices
            assert (runtime.routed // runtime.slots == 0).all()
            runtime.rank = 1
            assert runtime._route_resident_cross_layout(runtime.selected)
            assert (runtime.routed // runtime.slots == 1).all()
    assert len(admission_calls) == 2 and admission_calls[0] is not admission_calls[1]
    assert sum(len(runtime.planner.calls) for runtime in layers) == 1
    assert sum(runtime.normal_gate_shared_plan_reuse_calls for runtime in layers) == 1
    assert layers[0].cache is not layers[1].cache
