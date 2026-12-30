"""CPU integration of the real EXTEND hooks. All IPC and device clocks are simulated."""

from contextlib import contextmanager, nullcontext
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from threading import Event
from types import SimpleNamespace as NS
from unittest import TestCase
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import probeep_runtime
from probeep_runtime.replica_cache import ReplicaCache
from adapter.async_hotspots import Candidate
from adapter.ep2_attach import Batch, batch_layout, _ReadyBuffers
from adapter.ep2_layer_trace import LayerTrace
from adapter.ep2_sidecar import Landing, Sidecar


class Device:
    def __init__(self):
        self.tick = 0

    class Event:
        def __init__(self, **_):
            self.done = True

        def record(self, stream):
            stream.tick += 1
            self.t = stream.tick

        def query(self):
            return self.done

        def synchronize(self):
            if not self.done:
                raise AssertionError("unexpected wait on a speculative transfer")

        def elapsed_time(self, event):
            return (event.t - self.t) / 1_000_000

    def mark(self):
        e = self.Event(enable_timing=True)
        e.record(self)
        return e

    device = staticmethod(nullcontext)
    stream = staticmethod(nullcontext)

    def wait_event(self, event):
        if not event.query():
            raise AssertionError("unexpected outstanding dependency")

    def current_stream(self, *_):
        return self

    def current_stream_wait(self):
        self.tick += 10


class Predictor:
    def __init__(self, clock):
        self.clock = clock
        self.snapshots = []

    def capture(self, i, rows):
        snap = NS(layer=i, rows=rows.clone(), ready=self.clock.mark())
        self.snapshots.append(snap)
        return snap

    def predict(self, snap):
        return NS(top8=[list(range(8)) for _ in snap.rows],
                  candidates=(Candidate(snap.layer + 1, 1, 64, 3, rows=1),),
                  start=self.clock.mark(), end=self.clock.mark(), candidate_ready=self.clock.mark())


class FFN:
    counts = (0,) * 64 + (1,) + (0,) * 15
    padded = (0,) * 64 + (128,) + (0,) * 15
    recv_rows = 1
    positions = torch.zeros(1, dtype=torch.long)
    input = torch.zeros(128, 1)

    def prepare_routes(self):
        pass

    def stage_input(self):
        pass

    def __call__(self, x):
        return x


class Buffer:
    def __init__(self, clock):
        self.clock = clock

    def get_dispatch_layout(self, selected, experts, *, async_finish):
        hist = torch.bincount(selected[selected >= 0], minlength=experts).int()
        return None, None, hist, None, self.clock

    def dispatch(self, x):
        return x, None, None, FFN.counts, None, self.clock

    def combine(self, x):
        return x, None, self.clock


class Runtime:
    rank, world, home, slots = 1, 2, 64, 80
    dynamic_plan_calls = count_gpu_to_host_reads = 0
    device = "cpu"

    def __init__(self, i, mod, buffer):
        self.diagnostic_layer = i
        self.mod, self.buffer, self.stream = mod, buffer, buffer.clock
        self.metadata = object()
        self.selected = torch.tensor([list(range(8)), [-1] * 8])
        self.counts = torch.zeros((2, 128), dtype=torch.int32)
        self._ep2_ready = _ReadyBuffers(self.device)
        self.weights = tuple(torch.zeros((80, 2), dtype=torch.bfloat16) for _ in range(3))
        self.home_weights = [w[:64] for w in self.weights]
        self.cache, self.ffn = ReplicaCache(2, 64, 16), FFN()
        self.native = []

    def observe(self):
        return [1] * 8 + [0] * 120

    def prepare_placement(self, weight_version, *, force_plan=False):
        counts = self.observe()
        if counts != [1] * 8 + [0] * 120:
            raise AssertionError("the readiness extension changed real expert counts")
        requested = [[-1] * 16, [3] + [-1] * 15]
        assigned = [[0] * 80, [0] * 64 + [1] + [0] * 15]
        self.mod.select_critical_migrations([8, 0], [(1, 3, 1, False)])
        self.last_placement = dict(requested=requested, admitted=requested,
                                   assigned=assigned, admission=dict(reason="admit"))
        return self.cache.prepare(requested, weight_version)

    def forward(self, x):
        update = self.prepare_placement(0)
        if update.transfers:
            self.mod.transfer_ops(update.transfers, self.weights, self.rank, self.metadata, self.home)
            self.native.extend(update.transfers)
        received, _, _, _, _, ready = self.buffer.dispatch(x)
        ready.current_stream_wait()
        self.cache.commit(update)
        result, _, done = self.buffer.combine(self.ffn(received))
        done.current_stream_wait()
        return result


class Layer(torch.nn.Module):
    def __init__(self, i):
        super().__init__()
        self.layer_id = i
        self.input_layernorm = torch.nn.Identity()
        self.mlp = NS(gate=torch.nn.Identity(), topk=torch.nn.Identity())
        self.self_attn = torch.nn.Identity()

    def forward(self, batch, rt, early):
        i = self.layer_id
        x = torch.zeros(2, 2048, dtype=torch.bfloat16)
        if i:
            self.input_layernorm((x, torch.full_like(x, i + 2)))
        else:
            self.input_layernorm(torch.arange(4, dtype=torch.bfloat16).view(4, 1).expand(4, 2048))
        if early and i < 47:
            # Deterministic test fixture: finish the side task before injecting
            # the real Gate, not a model or production-side wait.
            batch.windows[i].future.result(timeout=3)
            for task in batch.windows[i].continuation:
                task.result(timeout=3)
        self.mlp.gate(self.self_attn(x))
        self.mlp.topk(NS(topk_ids=rt.selected, topk_weights=torch.ones(2, 8)))
        return rt.forward(x)


class IPC:
    def __init__(self, bank):
        self.bank = bank
        self.pulls = []

    def copy_local(self, transfers):
        (dst, slot, expert), = transfers
        self.pulls.append((dst, slot, expert))
        for t in self.bank:
            t[slot - 64].fill_(expert)
        return sum(t[0].numel() * t.element_size() for t in self.bank)


def landing(rt):
    obj = object.__new__(Landing)
    obj.rt, obj.stream = rt, rt.stream
    obj.bank = tuple(torch.zeros_like(t[:2]) for t in rt.weights)
    obj.ipc, obj.fence = IPC(obj.bank), [None, None]
    return obj


def gather(dest, packed, *, group):
    # Simulate matching batch, layer and committed cache, no ready replicas.
    peer, local = dest.view(2, -1)
    peer.zero_()
    peer[128:] = packed[128:]
    peer[131:133] = -1
    local.copy_(packed)


def transfer(transfers, weights, rank, group, home):
    for dst, slot, expert in transfers:
        if dst == rank:
            for t in weights:
                t[slot].fill_(expert)
    return [object()]


@contextmanager
def pipeline(arm, detailed):
    module = NS(HighThroughputExpertRuntime=Runtime, CompactFFN=FFN,
                select_critical_migrations=lambda *a: None, transfer_ops=transfer)
    clock = Device()
    buffer = Buffer(clock)
    runtimes = [Runtime(i, module, buffer) for i in range(48)]
    landings = {i: landing(runtimes[i]) for i in range(1, 48)}
    manager = Sidecar(arm, Predictor(clock), runtimes, landings)
    layout = batch_layout(NS(extend_seq_lens_cpu=[2, 1], extend_prefix_lens_cpu=[0, 0],
                             batch_size=2, input_ids=torch.arange(4), positions=torch.arange(4),
                             extend_num_tokens=4), rank=1)
    trace = LayerTrace(run_id="test", arm=arm, source="simulation", host="79", rank=1,
                       batch_id="79:extend:0", simulated_device=clock) if detailed else None
    batch = Batch(manager, 0, layout, trace, "79")
    layers = [Layer(i) for i in range(48)]
    comm = NS(get_attn_tp_context=lambda: NS(input_scattered=False))
    with (patch.dict(sys.modules, {"sglang.srt.layers.communicator": comm}),
          patch.object(probeep_runtime, "musa_prefill", module, create=True),
          patch.object(torch, "musa", clock, create=True),
          patch.object(torch.distributed, "all_gather_into_tensor", gather)):
        try:
            yield batch, layers, module
        finally:
            manager.pool.shutdown(wait=True)
            manager.sender.shutdown(wait=True)


class ForwardTest(TestCase):
    def test_native_cache_boundary_across_warmup_and_first_measurement(self):
        # Reuse the fixture's native runtimes, without attaching the sidecar.
        with pipeline("B", False) as (batch, layers, module), TemporaryDirectory() as tmp:
            rt = batch.m.rts[0]
            rt.calibration = {"transfer_ms": 0.5}
            traces = []
            for step in range(2):
                trace = LayerTrace(run_id="test", arm="A", source="simulation", host="79",
                                   rank=1, batch_id=f"79:extend:{step}", simulated_device=rt.stream)
                with trace.capture(layers, runtime_module=module, simulated_runtimes=batch.m.rts):
                    for layer, runtime in zip(layers, batch.m.rts):
                        layer(None, runtime, False)
                traces.append(trace)

            # Delay serialization across both batches and a subsequent cache
            # reset. Neither a live cache nor a mutable calibration may leak.
            rt.cache.invalidate()
            rt.calibration["transfer_ms"] = 9.0
            path = Path(tmp) / "native.jsonl"
            for trace in traces:
                trace.write_jsonl(path)
            rows = [json.loads(line) for line in path.read_text().splitlines()]
            self.assertEqual(len(rows), 96)
            for warm, first in zip(rows[:48], rows[48:], strict=True):
                self.assertEqual(warm["layer"], first["layer"])
                before, after = warm["native_entry"], warm["native_exit"]
                self.assertEqual(before["residents"], [[-1] * 16, [-1] * 16])
                self.assertIsNone(before["weight_version"])
                self.assertIsNone(before["committed_request"])
                self.assertIsNone(before["committed_route_map"])
                self.assertEqual(after["residents"], [[-1] * 16, [3] + [-1] * 15])
                self.assertEqual(after["weight_version"], 0)
                self.assertEqual(after["committed_request"], after["residents"])
                self.assertEqual(after["committed_route_map"], list(range(160)))
                self.assertEqual(after, first["native_entry"])
                self.assertEqual([before["generation"], after["generation"],
                                  first["native_exit"]["generation"]], [0, 1, 2])
                self.assertEqual([warm["native_transfer_count"], first["native_transfer_count"]], [1, 0])
                self.assertTrue({"execution_layout", "owner_execution_layout",
                                 "calibration", "ffn_workspaces"} <= after.keys())
            self.assertEqual(rows[0]["native_exit"]["calibration"], {"transfer_ms": 0.5})

    def test_full_forward_with_trace(self):
        for arm in ("B", "C", "D"):
            with self.subTest(arm=arm), pipeline(arm, True) as (batch, layers, module):
                original = Runtime.prepare_placement
                with patch.object(torch.distributed, "all_gather_into_tensor", wraps=gather) as exchange, \
                        batch.capture(layers, module):
                    for layer, rt in zip(layers, batch.m.rts):
                        layer(batch, rt, True)
                self.assertEqual(exchange.call_count, 47 if arm in ("C", "D") else 0)
                self.assertIs(Runtime.prepare_placement, original)
                self.assertNotIn("dispatch", vars(batch.m.rts[0].buffer))
                self.assertFalse(layers[0].input_layernorm._forward_pre_hooks)
                self.assertFalse(layers[1].input_layernorm._forward_hooks)
                self.assertFalse(layers[-1].mlp.topk._forward_hooks)
                self.assertEqual(len(batch.m.learned.snapshots), 47)
                for i, snap in enumerate(batch.m.learned.snapshots):
                    self.assertEqual(snap.rows.shape, (1, 2048))
                    self.assertTrue(snap.rows.eq(i + 2).all())
                self.assertEqual([len(rt.native) for rt in batch.m.rts],
                                 [1] + [int(arm != "D")] * 47)
                self.assertEqual(sum(len(x.ipc.pulls) for x in batch.m.landing.values()),
                                 0 if arm == "B" else 47)
                for rt in batch.m.rts:
                    self.assertEqual(rt.cache.residents[1][0], 3)
                    self.assertTrue(all(t[64].eq(3).all() for t in rt.weights))
                with TemporaryDirectory() as tmp:
                    path = Path(tmp) / "trace.jsonl"
                    batch.finish(path, {})
                    rows = [json.loads(line) for line in path.read_text().splitlines()]
                self.assertEqual(len(rows), 48)
                self.assertTrue(all(not row["missing_main"] for row in rows))
                self.assertEqual(sum(row["native_transfer_count"] for row in rows),
                                 1 if arm == "D" else 48)
                self.assertEqual(sum(d["stage"] == "promote" for row in rows for d in row["decisions"]),
                                 47 if arm == "D" else 0)
                for row in rows:
                    cutoff, = [d for d in row["decisions"] if d["stage"] == "cutoff"]
                    self.assertEqual(cutoff["final_ticket_ids"], [
                        t["id"] for t in row["transfers"] if t["kind"] == "predicted"])
                self.assertEqual(sum("histogram_start" in row["stage_events"] for row in rows), 48)

    def test_prediction_late_does_not_block_light_forward(self):
        with pipeline("D", False) as (batch, layers, module):
            release, entered = Event(), Event()
            predict = batch.m.learned.predict

            def blocked(snap):
                entered.set()
                if not release.wait(3):
                    raise AssertionError("forward blocked on predictor")
                return predict(snap)

            batch.m.learned.predict = blocked
            try:
                with batch.capture(layers, module):
                    for layer, rt in zip(layers, batch.m.rts):
                        layer(batch, rt, False)
                        if layer.layer_id == 0:
                            self.assertTrue(entered.wait(3))
                self.assertEqual(sum(len(rt.native) for rt in batch.m.rts), 48)
                self.assertTrue(all(w.phase == "closed" for w in batch.windows.values()))
            finally:
                release.set()
            batch.m.pool.shutdown(wait=True)
            self.assertIsNone(batch.m.fault)
            self.assertEqual(sum(len(x.ipc.pulls) for x in batch.m.landing.values()), 0)

    def test_closes_hooks_on_wrong_gate_order(self):
        with pipeline("C", True) as (batch, layers, module):
            original = Runtime.prepare_placement
            # The trace's prepended hook must reject re-entry before admission.
            with self.assertRaisesRegex(ValueError, "duplicate L0 topk_start"):
                with batch.capture(layers, module):
                    layers[0](batch, batch.m.rts[0], True)
                    layers[0].mlp.topk(NS(topk_ids=batch.m.rts[0].selected, topk_weights=torch.ones(2, 8)))
            self.assertIs(Runtime.prepare_placement, original)
            self.assertNotIn("dispatch", vars(batch.m.rts[0].buffer))
            self.assertFalse(layers[0].input_layernorm._forward_pre_hooks)
