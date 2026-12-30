"""Execute the real planner's count handoff boundary on CPU-backed MUSA metadata.

PROBEEP_TEST_PLAN_IMPL_SOURCE can replay an archived runtime method unchanged.
PROBEEP_TEST_COUNTS_INIT_ONLY demonstrates why just initializing prefetch_cache
does not repair its ownership decision; neither setting changes production code.
"""
import ast
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from probeep_runtime import musa_experts


class DeviceCounts:
    """Device metadata with CPU storage; any implicit device decision must fail."""
    device = SimpleNamespace(type="musa")

    def __init__(self, values):
        self.values = values.clone()

    @property
    def shape(self):
        return self.values.shape

    @property
    def dtype(self):
        return self.values.dtype

    def copy_(self, source):
        self.values.copy_(source)
        return self

    def cpu(self):
        raise AssertionError("planner performed an extra device counts readback")

    def detach(self):
        raise AssertionError("planner bypassed the owned CPU count mirror")

    def sum(self, *args, **kwargs):
        raise AssertionError("planner reduced device counts instead of the mirror")


class StrictCountOwner:
    def __init__(self):
        self.counts_epoch = 7
        self.calls, self.collect_calls = [], 0
        self.old_host = torch.full((2, 4), -999, dtype=torch.int32)

    def begin_step(self, expected, collected_here):
        self.expected = expected
        self.expected_collect = collected_here
        self.collected_this_step = False

    def collect(self, histogram, counts, group, *, runtime, prepare, source_rows):
        assert self.expected_collect and group == "ep" and prepare is None
        assert histogram is not None and counts is runtime.counts
        assert type(source_rows) is int
        assert source_rows == runtime.selected.shape[0] == runtime.tokens
        counts.copy_(self.expected)
        self.counts_epoch += 1
        self.host = self.expected.clone()
        self.collected_this_step = True
        self.collect_calls += 1
        return {(0, 2): (2, 0)}

    def counts_for_step(self, counts, *, epoch, source):
        expected_source = "collect" if self.expected_collect else "external"
        assert source == expected_source, "counts source claimed collect without this step's owner collection"
        if source == "collect":
            assert self.collected_this_step and epoch == self.counts_epoch
        else:
            assert not self.collected_this_step and epoch == self.counts_epoch + 1
            self.host = counts.values.clone()
            self.counts_epoch = epoch
        assert torch.equal(self.host, self.expected) and not torch.equal(self.host, self.old_host)
        self.calls.append((source, epoch))
        return self.host


def plan_method():
    archived = os.environ.get("PROBEEP_TEST_PLAN_IMPL_SOURCE")
    if not archived:
        return musa_experts.MusaExpertRuntime._plan_impl
    path = Path(archived)
    tree = ast.parse(path.read_text())
    owner = next(node for node in tree.body if isinstance(node, ast.ClassDef)
                 and node.name == "MusaExpertRuntime")
    method = next(node for node in owner.body if isinstance(node, ast.FunctionDef)
                  and node.name == "_plan_impl")
    if os.environ.get("PROBEEP_TEST_COUNTS_INIT_ONLY") == "1":
        method.body[:0] = ast.parse("prefetch_cache = None").body
    namespace = dict(vars(musa_experts))
    exec(compile(ast.fix_missing_locations(ast.Module(body=[method], type_ignores=[])),
                 str(path), "exec"), namespace)
    return namespace["_plan_impl"]


@pytest.mark.parametrize("path", ["external_given", "explicit_cache_skip", "internal_collect", "prefetch_collect"])
def test_real_plan_uses_only_this_steps_actual_count_producer(monkeypatch, path):
    for name, setting in {
        "PROBEEP_CROSS_SERVER_ASYNC_DIAGNOSTIC": "0", "PROBEEP_NORMAL_GATE_PERIOD": "1",
        "PROBEEP_NORMAL_PREFETCH": "1" if path == "prefetch_collect" else "0",
        "PROBEEP_PLAN_SKIP_COUNTS_GATHER": "1" if path == "explicit_cache_skip" else "0",
    }.items():
        monkeypatch.setenv(name, setting)
    monkeypatch.delenv("PROBEEP_PLANNER_TRACE_LAYER", raising=False)
    monkeypatch.setattr(musa_experts.dist, "is_initialized", lambda: False)
    value = musa_experts.MusaExpertRuntime.__new__(musa_experts.MusaExpertRuntime)
    value.world, value.home, value.slots, value.rank, value.tokens = 2, 2, 3, 0, 2
    value.normal_admission = None
    value.replica_policy = "transfer"
    value.metadata, value.reuse_metadata = "ep", None
    value.dynamic_plan_calls = 0
    value._plan_marks = None
    value.normal_stage_counters = dict(histogram=0, metadata_all_gather=0)
    value.normal_counts_gate_enabled = True
    value._normal_prefetch_protocol_checked = True
    value.planner_extension = None
    value.planner = SimpleNamespace(histogram=lambda topk: torch.ones(4, dtype=torch.int32))
    value.selected = torch.tensor([[0, 2] * 4] * 2, dtype=torch.int64)
    value.routed = torch.full_like(value.selected, -999)
    value._planner_topk = lambda: value.selected
    value._cross_server_plan_mode = lambda: "python"
    owner = value.cross_readiness_metadata = StrictCountOwner()
    value.counts = DeviceCounts(torch.zeros((2, 4), dtype=torch.int32))
    prefetched = []
    def prefetch_collect(histogram, counts, group, prepare):
        assert path == "prefetch_collect" and histogram is not None and group == "ep" and prepare is None
        counts.copy_(owner.expected)
        prefetched.append(True)
    value.normal_prefetch_cache = (SimpleNamespace(counters={"late": 0}, collect_counts=prefetch_collect)
                                   if path == "prefetch_collect" else None)
    gates = []
    def gate():
        assert value._normal_counts_host is owner.host
        assert value._normal_counts_host_epoch == owner.counts_epoch
        assert torch.equal(value._normal_counts_host, owner.expected)
        gates.append(True)
        return True  # Stop at the real cheap-gate boundary, before device-only placement.
    value._normal_counts_cheap_gate = gate
    invoke = plan_method()
    for step in range(2):
        fresh = torch.arange(8, dtype=torch.int32).view(2, 4) + 10 * (step + 1)
        owner.begin_step(fresh, collected_here=path == "internal_collect")
        value.counts.copy_(fresh)
        value._normal_gate_counts_ready = path == "external_given"
        value._normal_gate_planner_topk = value.selected
        value._normal_gate_histogram = (torch.ones(4, dtype=torch.int32)
                                       if path != "external_given" else None)
        value._normal_gate_counts_key = value._normal_plan_sign = "same-coarse-key"
        value._normal_layout_cache_valid = path == "explicit_cache_skip"
        value._normal_layout_cache_counts = None
        invoke(value, native_only=True)
        assert value._normal_counts_gate_no_migration and value.normal_placement is None
    assert owner.calls == [("collect" if path == "internal_collect" else "external", 8),
                           ("collect" if path == "internal_collect" else "external", 9)]
    assert len(gates) == 2 and owner.collect_calls == (2 if path == "internal_collect" else 0)
    assert len(prefetched) == (2 if path == "prefetch_collect" else 0)
