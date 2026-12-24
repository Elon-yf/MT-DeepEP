"""CPU-only hook and offline-reader tests. All clocks and transfers are simulated."""

import json
from contextlib import ExitStack
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path.home() / ".codex/skills/probeep-qwen-ep2/scripts"))
from adapter.ep2_layer_trace import LayerTrace, _wrap
from adapter.ep2_attach import Batch
from ep2_analyze import analyze
from ep2_layers import summarize


class Clock:
    ticks = waits = reads = 0

    def current_stream(self):
        return self

    class Event:
        def __init__(self, *, enable_timing):
            assert enable_timing

        def record(self, stream):
            self.stream = stream
            stream.ticks += 10
            self.time = stream.ticks

        def synchronize(self):
            self.stream.reads += 1

        def elapsed_time(self, event):
            return (event.time - self.time) / 1_000_000

    def current_stream_wait(self):
        self.waits += 1
        self.ticks += 1000


class FFN:
    counts = (0,) * 64 + (1,) + (0,) * 15
    padded = (0,) * 64 + (128,) + (0,) * 15
    positions = torch.tensor([0])
    input = torch.empty(128, 1)
    recv_rows = 1

    def __call__(self, x):
        self.prepare_routes()
        self.stage_input()
        # The first real CompactFFN call includes a warmup and graph capture.
        self.gemms()
        self.reduce()
        self.gemms()
        self.reduce()
        return x

    def prepare_routes(self): pass
    def stage_input(self): pass
    def gemms(self): pass
    def reduce(self): pass


class Buffer:
    def __init__(self, clock):
        self.clock = clock

    def dispatch(self, x, *, topk_idx=None):
        return x, None, None, FFN.counts, None, self.clock

    def combine(self, x):
        return x, None, self.clock


class Runtime:
    rank, world, home, slots = 1, 2, 64, 80

    def __init__(self, clock):
        self.buffer, self.ffn = Buffer(clock), FFN()
        self.weights = [torch.zeros(80, 2, dtype=torch.bfloat16)] * 3
        self.cache = NS(residents=([-1] * 16, [3] + [-1] * 15),
                        generation=1, weight_version=7, commit=lambda update: None)

    def observe(self):
        return [1, 1]

    def prepare_placement(self):
        self.observe()
        self.last_placement = dict(admission=dict(reason="compute_gain_bound"))
        if self.diagnostic_layer == 0:
            runtime.select_critical_migrations([1, 1], [(1, 3, 1, False)])
            self.last_placement = dict(admitted=[[65], [3]])
            return ((1, 64, 3), (0, 64, 65))

    def forward(self, x):
        update = self.prepare_placement()
        if update:
            runtime.transfer_ops(update, self.weights, self.rank, None, self.home)
        kwargs = {"topk_idx": self.physical} if hasattr(self, "physical") else {}
        received, _, _, _, _, ready = self.buffer.dispatch(x, **kwargs)
        ready.current_stream_wait()
        if update:
            self.cache.commit(update)
        output, _, done = self.buffer.combine(self.ffn(received))
        done.current_stream_wait()
        return output


runtime = NS(HighThroughputExpertRuntime=Runtime, CompactFFN=FFN,
             select_critical_migrations=lambda *_: None, transfer_ops=lambda *_: [object()])


class Layer(torch.nn.Module):
    def __init__(self, i):
        super().__init__()
        self.layer_id = i
        self.input_layernorm = torch.nn.Identity()
        self.self_attn = torch.nn.Identity()
        self.mlp = NS(gate=torch.nn.Identity(), topk=torch.nn.Identity())

    def forward(self, x, rt):
        rt.diagnostic_layer = self.layer_id
        self.input_layernorm((x, x) if self.layer_id else x)
        self.mlp.gate(self.self_attn(x))
        self.mlp.topk(NS(topk_ids=torch.arange(8).view(1, 8),
                         topk_weights=torch.ones(1, 8)))
        return rt.forward(x)


class LayerTraceTest(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / "rows.jsonl"
        self.layers = [Layer(i) for i in range(48)]
        self.device = Clock()
        self.rt = Runtime(self.device)

    def trace(self, arm="A"):
        return LayerTrace(run_id="synthetic", arm=arm, source="simulation",
                          host="79", rank=1, batch_id="r0-b0-chunk0",
                          simulated_device=self.device)

    def test_full_forward_observes_original_waits_only(self):
        trace = self.trace()
        original = Runtime.forward
        hits = []
        self.layers[0].mlp.topk.register_forward_hook(lambda *_: hits.append(1))
        x = torch.ones(1, 1)
        with trace.capture(self.layers, runtime_module=runtime):
            # Calibration outside the actual forward must not enter the ledger.
            self.rt.diagnostic_layer = 0
            self.rt.prepare_placement()
            for layer in self.layers:
                self.assertIs(layer(x, self.rt), x)
            self.assertEqual(self.device.reads, 0)
        self.assertIs(Runtime.forward, original)
        self.assertNotIn("dispatch", vars(self.rt.buffer))
        self.assertEqual((self.device.waits, hits), (96, [1]))
        self.assertEqual(trace.write_jsonl(self.path), 48)
        out = summarize(self.path)
        self.assertTrue(out["ok"], out)
        self.assertFalse(out["ttft_admitted"])
        metrics = out["groups"][0]["metrics"]
        self.assertGreaterEqual(metrics["dispatch_ns"]["p50"], 1000)
        self.assertGreaterEqual(metrics["combine_ns"]["p50"], 1000)
        self.assertEqual(metrics["native_copy_ns"]["n"], 0)
        self.assertEqual(out["groups"][-1]["metrics"]["layer_period_ns"]["n"], 0)
        first, second, *_ = map(json.loads, self.path.read_text().splitlines())
        self.assertEqual(first["missing_main"], [])
        self.assertEqual(first["routes"]["ids"], [list(range(8))])
        self.assertEqual(first["native_transfer_count"], 2)
        self.assertEqual(len(first["transfers"]), 1)
        self.assertEqual(first["transfers"][0]["logical_bytes"], 12)
        self.assertEqual(first["ffn"]["replica_rows"], 1)
        self.assertNotIn("ffn_gemm_start", first["stage_events"])
        self.assertNotIn("ffn_reduce_start", first["stage_events"])
        self.assertIn("ffn_pack_end", first["stage_events"])
        self.assertEqual(second["native_transfer_count"], 0)
        self.assertEqual(first["hotspots_state"], "candidates")
        self.assertEqual(second["hotspots_state"], "bypassed_empty")
        self.assertEqual(second["native_candidates"], [])
        self.assertEqual(second["events"]["hotspots_ready"], second["stage_events"]["placement_end"])
        self.assertEqual(second["missing_main"], [])
        self.assertEqual(second["events"]["feature_ready"], second["stage_events"]["norm_end"])

    def test_dispatch_snapshot_is_taken_before_reuse_and_read_only_after_forward(self):
        trace = self.trace()
        physical = torch.tensor([[0, 1, 2, 144, 4, 5, 6, 7]])
        expected = physical.tolist()
        self.rt.physical = physical
        with trace.capture(self.layers, runtime_module=runtime):
            with patch.object(torch.Tensor, "cpu", side_effect=AssertionError("early readback")):
                self.layers[0](torch.ones(1, 1), self.rt)
                physical.fill_(-1)
            self.assertEqual((self.device.reads, self.device.waits), (0, 2))
        self.assertNotIn("dispatch", vars(self.rt.buffer))
        trace.write_jsonl(self.path)
        row = json.loads(self.path.read_text())
        self.assertEqual(row["dispatch_ids"], expected)
        self.assertEqual(row["routes"]["ids"], [list(range(8))])
        stage = row["stage_events"]
        self.assertLess(row["events"]["combine_end"], stage["runtime_end"])
        self.assertLess(stage["runtime_end"], stage["dispatch_snapshot_start"])
        self.assertLess(stage["dispatch_snapshot_end"], row["events"]["layer_end"])

    def test_side_branch_does_not_invent_bandwidth(self):
        trace = self.trace("D")
        with trace.capture(self.layers, runtime_module=runtime):
            trace.mark(4, "feature_ready")
            trace.mark(4, "prediction_done")
            start = trace.mark(4, "prediction_ready")
            trace.mark(4, "gate_ready")
            end = trace.mark(4, "side_copy_complete")
            trace.transfer(4, "ticket1", "predicted", start=start, ready=end,
                           destination=1, expert=3, slot=64, logical_bytes=9437184)
            trace.decision(4, host_ns=3000000, selected=False)
        trace.write_jsonl(self.path)
        out = summarize(self.path)
        self.assertTrue(out["ok"], out)
        metrics = out["groups"][0]["metrics"]
        self.assertEqual(metrics["first_send_lead_ns"]["p50"], 10)
        self.assertEqual(metrics["predicted_copy_ns"]["p50"], 20)
        self.assertEqual(metrics["predicted_link_GBps"]["n"], 0)
        row = json.loads(self.path.read_text())
        self.assertEqual(row["transfers"][0]["target_layer"], 5)
        self.assertNotIn("host_ns", row["events"])

    def test_sent_outer_wrapper_keeps_batch_and_wait_bounds(self):
        trace = self.trace("C")
        calls = []
        rt = self.rt
        manager = NS(rts=[rt], native_submitted=lambda w: calls.append(w))
        batch = Batch(manager, 0, {}, trace, "79")
        batch.windows[0] = window = object()
        original = runtime.transfer_ops
        # Interleave the same host clock with the driver body. Only the
        # surrounding two stamps should appear on the batch, not its members.
        ticks = iter((9001, 9011, 9033))
        def driver(*args):
            self.assertEqual(next(ticks), 9011)
            return original(*args)

        with ExitStack() as scope:
            scope.enter_context(patch("adapter.ep2_layer_trace.monotonic_ns", lambda: next(ticks)))
            scope.enter_context(patch.object(runtime, "transfer_ops", driver))
            scope.enter_context(trace.capture(self.layers, runtime_module=runtime))
            # Same ordering as Batch.capture: sent is the outer wrapper.
            _wrap(scope, runtime, "transfer_ops", batch.sent)
            self.layers[0](torch.ones(1, 1), rt)
            self.assertEqual(calls, [window])
            self.assertEqual(self.device.reads, 0)
        self.assertIs(runtime.transfer_ops, original)
        trace.write_jsonl(self.path)
        row = json.loads(self.path.read_bytes())
        self.assertEqual(row["native_batch_count"], 1)
        b, = row["native_batches"]
        self.assertEqual((b["host_submit_ns"], b["host_return_ns"]), (9001, 9033))
        self.assertEqual(len(b["members"]), 2)
        self.assertFalse(any("host_submit_ns" in member for member in row["transfers"]))
        self.assertLess(b["submit_boundary_ns"], row["events"]["dispatch_start"])
        self.assertLess(row["events"]["dispatch_end"], b["consumer_ready_bound_ns"])
        self.assertLess(b["consumer_ready_bound_ns"], row["events"]["ffn_start"])
        report = analyze(self.path)
        self.assertTrue(report["ok"], report["errors"])
        metrics = report["rows"][0]["metrics"]
        self.assertEqual(metrics["native_submit_to_consumer_upper_bound_ns"],
                         b["consumer_ready_bound_ns"] - b["submit_boundary_ns"])
        self.assertEqual(metrics["ffn_wait_upper_bound_ns"],
                         row["events"]["ffn_start"] - row["events"]["dispatch_end"])
        self.assertNotIn("native_copy_ns", metrics)

    def test_invalid_identity_and_exception_cleanup(self):
        with self.assertRaises(ValueError):
            LayerTrace(run_id="x", arm="A", host="79", rank=0, source="live",
                       batch_id="b", simulated_device=Clock())
        original = Runtime.forward
        trace = self.trace()
        with self.assertRaises(ValueError):
            with trace.capture(self.layers, runtime_module=runtime):
                trace.mark(1, "prediction_done")
        self.assertIs(Runtime.forward, original)
        self.assertFalse(self.layers[0]._forward_hooks)
        self.assertFalse(self.layers[0]._forward_pre_hooks)
        with self.assertRaises(ValueError):
            self.trace("D").mark(47, "prediction_ready")


if __name__ == "__main__":
    unittest.main()
