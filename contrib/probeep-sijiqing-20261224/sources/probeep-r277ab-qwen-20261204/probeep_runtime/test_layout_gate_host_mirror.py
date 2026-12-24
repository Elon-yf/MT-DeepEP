"""Reuse the completed counts mirror without changing the actual layout gate."""
import ast
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from probeep_runtime import sglang_prefill as gate_module
from probeep_runtime.prefill_metadata import CrossReadinessMetadata


BASELINE = Path('/home/user/vllm-workspace/generated/probeep-collective-audit-20261126/'
                'optimization-resume/sglang-prefill-before-layout-mirror-20261130.py')
COSTS = dict(ms_per_route=0.00021709311598291, transfer_ms=1.014976,
             transfer_ms_local=0.657, control_ms=0.4880269986154805,
             min_gain_ms=0.4880269986154805, route_ms=8.8964859e-06,
             horizon=4, owner_group_split=True, ranks_per_server=2)


def baseline_gate():
    """The frozen production function uses the same policy owners as the candidate."""
    tree = ast.parse(BASELINE.read_text())
    function = next(node for node in tree.body
                    if isinstance(node, ast.FunctionDef) and node.name == '_normal_layout_gate')
    scope = dict(vars(gate_module))
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(BASELINE), 'exec'), scope)
    return scope['_normal_layout_gate']


@pytest.fixture
def harness(monkeypatch):
    state = SimpleNamespace(counts=None, warm=False, cross=True, mode='python',
                            owners=[], mirror_reads=[], sum_sources=[], bound_sources=[],
                            payload_factories=[], stale=False)
    monkeypatch.setattr(gate_module, '_normal_gate_control_group', lambda _: 'cpu-control')
    monkeypatch.setattr(gate_module, 'cross_server_collective_mode', lambda: state.cross)
    monkeypatch.setattr(gate_module, 'cross_server_plan_mode', lambda: state.mode)
    monkeypatch.setattr(gate_module, 'hot_share_min', lambda key, tokens, default, **kw: default)
    monkeypatch.setattr(gate_module, 'hot_share_available', lambda *args: False)
    monkeypatch.setattr(gate_module.hot_gate_ema, 'enabled', lambda: False)
    monkeypatch.setattr(gate_module.dist, 'get_rank', lambda: 0)
    monkeypatch.setenv('PROBEEP_NORMAL_ADMISSION_HORIZON', '4')
    monkeypatch.setenv('PROBEEP_ADMISSION_SCHEME', 'endogenous')
    monkeypatch.setenv('PROBEEP_ADMISSION_PRICING', '1')
    monkeypatch.setenv('PROBEEP_NORMAL_STAGE_TIMING', '0')
    monkeypatch.setenv('PROBEEP_NORMAL_GATE_EVIDENCE', '0')

    def gather(output, local, **kwargs):
        world, experts = state.counts.shape
        rows = output.view(world, -1)
        rows[:, :experts].copy_(state.counts)
        assert torch.equal(local[:experts], state.counts[0])
        if rows.shape[1] > experts:
            rows[:, experts:].fill_(-1)
            if state.warm:
                rows[1, experts:experts + 2] = torch.tensor([0, 0])
        return SimpleNamespace(wait=lambda: True)

    monkeypatch.setattr(gate_module.dist, 'all_gather_into_tensor', gather)
    monkeypatch.setattr(gate_module.dist, 'all_reduce',
                        lambda *args, **kwargs: SimpleNamespace(wait=lambda: True))

    def metadata(*args, **kwargs):
        owner = CrossReadinessMetadata(*args, **kwargs)
        original = owner.counts_for_step

        def read(counts, *, epoch, source):
            if state.stale:
                epoch -= 1
            mirror = original(counts, epoch=epoch, source=source)
            state.mirror_reads.append((owner, counts, epoch, source, mirror))
            return mirror

        owner.counts_for_step = read
        state.owners.append(owner)
        return owner

    monkeypatch.setattr(gate_module, 'CrossReadinessMetadata', metadata)
    original_sum, original_new_full = torch.Tensor.sum, torch.Tensor.new_full

    def tensor_sum(tensor, *args, **kwargs):
        state.sum_sources.append(tensor)
        return original_sum(tensor, *args, **kwargs)

    def tensor_new_full(tensor, *args, **kwargs):
        state.payload_factories.append(tensor)
        return original_new_full(tensor, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, 'sum', tensor_sum)
    monkeypatch.setattr(torch.Tensor, 'new_full', tensor_new_full)
    original_bound = gate_module.admission_policy.cold_group_profit_bound

    def bound(counts, costs, **kwargs):
        state.bound_sources.append((counts, kwargs['remote_mask']))
        return original_bound(counts, costs, **kwargs)

    monkeypatch.setattr(gate_module.admission_policy, 'cold_group_profit_bound', bound)

    def run(function, counts, *, warm=False, cold=False, priced=True, impl=None):
        state.counts, state.warm = counts, warm
        state.owners.clear()
        state.mirror_reads.clear()
        state.sum_sources.clear()
        state.bound_sources.clear()
        state.payload_factories.clear()
        ids = torch.repeat_interleave(torch.arange(8), counts[0].long()).view(-1, 1)
        if impl is None:
            impl = SimpleNamespace(num_experts=8, group=SimpleNamespace(size=lambda: 4))
        residents = [[-1, -1], [0, -1], [-1, -1], [-1, -1]]
        runtime = SimpleNamespace(rank=0, home=2, normal_cross_server_enabled=True,
            cache=SimpleNamespace(residents=residents, weight_version=0, generation=1),
            placement_version=0, placement_generation=1, _cross_pending_batches=[],
            _cross_ready_slots=set(), _cross_ready_experts={}) if warm else None
        probe = function(ids, impl, batch_id=1234, alignment=128,
            intermediate=2048, replica_slots=4, admission_costs=COSTS if priced else None,
            cold_cache=cold, runtime=runtime)
        return probe, impl, runtime

    state.run = run
    return state


def case_counts(case):
    if case == 'balanced':
        return torch.full((4, 8), 16, dtype=torch.int32)
    if case.startswith('seed'):
        return torch.randint(0, 31, (4, 8), generator=torch.Generator().manual_seed(int(case[4:])),
                             dtype=torch.int32)
    rows = int(case) if case.isdigit() else 256
    counts = torch.zeros((4, 8), dtype=torch.int32)
    counts[:, 0], counts[:, 4] = rows, rows // 2
    return counts


def scalar_values(value):
    if isinstance(value, torch.Tensor):
        return value.tolist()
    if isinstance(value, dict):
        return {key: scalar_values(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [scalar_values(item) for item in value]
    return value


@pytest.mark.parametrize("peer_tag,expected", [(2, False), (3, True)])
def test_missing_route_proof_is_layer_only_and_requires_every_peer(harness, monkeypatch, peer_tag, expected):
    ids = torch.tensor([[0,4],[0,4],[0,-1]])
    counts = torch.bincount(ids[ids >= 0], minlength=8).int().repeat(4,1)
    def gather(out, local, **_):
        rows = out.view(4,-1)
        rows[:, :8] = counts
        rows[:, 8:] = -1
        rows[:, -1] = 3
    def vote(values, **_):
        assert values.tolist() == [0,3,-3,17,-17,3]
        values[-1] = min(peer_tag, int(values[-1]))
        return SimpleNamespace(wait=lambda: True)
    monkeypatch.setattr(gate_module.dist, "all_gather_into_tensor", gather)
    monkeypatch.setattr(gate_module.dist, "all_reduce", vote)
    monkeypatch.setattr(gate_module.admission_policy, "measure", lambda *_a, **_k: pytest.fail("priced an impossible group"))
    impl = SimpleNamespace(num_experts=8, group=SimpleNamespace(size=lambda: 4))
    decision = gate_module._normal_layout_gate(ids, impl, batch_id=17,
        alignment=128, intermediate=2048, replica_slots=6,
        admission_costs=dict(COSTS, allow_masked_group_home=True))
    bypass, same_batch, _, _ = decision.resolve()
    assert same_batch and not bypass  # never a reusable/batch-wide decision
    assert decision.masked_group_rejected is expected


@pytest.mark.parametrize('aggregate', ['0', '1'])
@pytest.mark.parametrize('case,cold,warm', [
    ('balanced', False, False), ('hot', False, False), ('hot', True, False),
    ('hot', False, True), ('1', True, False), ('127', True, False),
    ('128', True, False), ('129', True, False), ('seed3', False, False),
    ('seed17', True, False), ('seed29', False, True)])
def test_cpu_mirror_preserves_entire_original_policy_decision_and_data_handoff(
        harness, case, cold, warm, aggregate, monkeypatch):
    monkeypatch.setenv('PROBEEP_NORMAL_AGGREGATE_RELIEF', aggregate)
    counts = case_counts(case)
    before, _, _ = harness.run(baseline_gate(), counts, warm=warm, cold=cold)
    before.resolve()
    expected = scalar_values(dict(values=before.values, stats=before.stats,
                                  diagnostics=before.diagnostics, readiness=before.cross_readiness))
    after, impl, runtime = harness.run(gate_module._normal_layout_gate, counts, warm=warm, cold=cold)
    after.resolve()
    assert scalar_values(dict(values=after.values, stats=after.stats,
        diagnostics=after.diagnostics, readiness=after.cross_readiness)) == expected
    assert torch.equal(after.counts, counts)
    assert torch.equal(after.histogram, counts[0])
    assert after.values.device.type == 'cpu'
    assert len(harness.mirror_reads) == 1
    owner, actual, epoch, source, mirror = harness.mirror_reads[0]
    assert owner is impl._probeep_cross_readiness_metadata
    assert actual is after.counts and epoch == owner.counts_epoch and source == 'collect'
    assert mirror is owner.counts_host and mirror.data_ptr() != after.counts.data_ptr()
    assert any(tensor is mirror for tensor in harness.sum_sources)
    assert not any(tensor is after.counts for tensor in harness.sum_sources)
    if cold:
        assert len(harness.bound_sources) == 1
        assert harness.bound_sources[0][0] is mirror
        assert harness.bound_sources[0][1].device == mirror.device
    if warm:
        assert runtime._cross_global_ready_experts == {(1, 2): (0, 0)}
    assert len(harness.payload_factories) == 5
    assert all(tensor is not after.histogram for tensor in harness.payload_factories)


@pytest.mark.parametrize('cross,mode,priced', [(False, 'python', True),
    (True, 'native', True), (True, 'python', False)])
def test_gate_without_completed_cross_mirror_retains_original_path(harness, cross, mode, priced):
    harness.cross, harness.mode = cross, mode
    counts = case_counts('hot')
    before, _, _ = harness.run(baseline_gate(), counts, priced=priced)
    before.resolve()
    after, impl, _ = harness.run(gate_module._normal_layout_gate, counts, priced=priced)
    after.resolve()
    assert scalar_values(after.values) == scalar_values(before.values)
    assert scalar_values(after.diagnostics) == scalar_values(before.diagnostics)
    assert not harness.mirror_reads and not hasattr(impl, '_probeep_cross_readiness_metadata')
    if priced:
        assert any(tensor is after.counts for tensor in harness.sum_sources)


def test_gate_does_not_hide_a_stale_mirror_epoch_with_device_fallback(harness):
    harness.stale = True
    with pytest.raises((RuntimeError, ValueError), match='counts'):
        harness.run(gate_module._normal_layout_gate, case_counts('hot'))


def test_reused_metadata_prices_new_count_epoch_and_keeps_prior_data_handoff(harness):
    first_counts, next_counts = case_counts('balanced'), case_counts('hot')
    first, impl, _ = harness.run(gate_module._normal_layout_gate, first_counts)
    owner = impl._probeep_cross_readiness_metadata
    assert owner.counts_epoch == 0
    second, _, runtime = harness.run(gate_module._normal_layout_gate, next_counts, warm=True, impl=impl)
    assert len(harness.mirror_reads) == 1
    _, current, epoch, source, mirror = harness.mirror_reads[0]
    assert epoch == owner.counts_epoch == 1 and source == 'collect' and current is second.counts
    assert torch.equal(mirror, next_counts)
    assert torch.equal(first.counts, first_counts) and torch.equal(second.counts, next_counts)
    assert second.cross_readiness == runtime._cross_global_ready_experts == {(1, 2): (0, 0)}
    with pytest.raises(RuntimeError, match='counts source'):
        owner.counts_for_step(first.counts, epoch=0, source='collect')


def test_layout_gate_removes_only_the_unconsumed_wrapper_topk(harness, monkeypatch):
    monkeypatch.setenv('PROBEEP_NORMAL_AGGREGATE_RELIEF', '1')
    original = torch.topk
    callers = []

    def topk(*args, **kwargs):
        callers.append(sys._getframe(1).f_code.co_name)
        return original(*args, **kwargs)

    monkeypatch.setattr(torch, 'topk', topk)
    counts = case_counts('hot')
    reference, _, _ = harness.run(baseline_gate(), counts)
    reference.resolve()
    expected = scalar_values({"values": reference.values, "stats": reference.stats,
        "diagnostics": reference.diagnostics, "readiness": reference.cross_readiness})
    assert callers == ['_normal_layout_gate', 'measure', 'credible_relief_routes']
    callers.clear()
    candidate, _, _ = harness.run(gate_module._normal_layout_gate, counts)
    candidate.resolve()
    assert scalar_values({"values": candidate.values, "stats": candidate.stats,
        "diagnostics": candidate.diagnostics, "readiness": candidate.cross_readiness}) == expected
    assert callers == ['measure', 'credible_relief_routes']
