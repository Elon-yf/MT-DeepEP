"""CPU schedules: follow expert 4 from the second IPC ticket to valid FFN rows.

The Top-8, candidate plan, cost units, device events, peer copy and dispatch
transport are synthetic. Admission, route mapping, scratch promotion and the
CompactFFN route/pack/activation/reduction code come from the private runtime.
Only the grouped GEMM primitive is replaced with small CPU matrix products.
"""
import json
import os
from pathlib import Path
import sys
from threading import Event
from types import SimpleNamespace as NS
from unittest import TestCase
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_ep2_gate_phases as phases
from test_ep2_forward import pipeline, torch
from adapter.ep2_sidecar import Window

with patch.dict(sys.modules, {"mate": NS(deep_gemm=NS())}):
    from probeep_runtime.musa_prefill import HighThroughputExpertRuntime
    from probeep_runtime.compact_ffn import CompactFFN


def _plan(rt, expert, proposed):
    # Placement extension substitute: route the first 'proposed' rows of
    # the fifth choice to peer slot 64. Real admission can refuse that move.
    dest, slot = rt.selected // 64, rt.selected % 64
    dest[:proposed, 4], slot[:proposed, 4] = 1, 64
    replica = torch.full((2, 16), -1, dtype=torch.int32)
    replica[1, 0] = expert
    assigned = torch.bincount((dest * 80 + slot).flatten(), minlength=160)
    return dict(replica_expert=replica, slot_count=assigned.reshape(2, 80).int(),
                exec_rank=dest, exec_slot=slot)


def _ffn(rt, trace, rank, activation):
    # Both ranks have a local choice for every token. Derive dispatch counts
    # from routed IDs, independently of the migration selector's proposal.
    width = rt.dispatch_slots
    local = rt.routed // width == rank
    ids = (rt.routed % width).masked_fill(~local, -1)
    counts = torch.bincount(ids[local], minlength=width).tolist()
    if rank == 1:
        weights = rt.weights
    else:
        weights = (torch.arange(80, dtype=torch.bfloat16)[:, None].expand(80, 2),) * 3
    matrices = tuple(t[:width].reshape(width, 1, 2) for t in weights[:2]) + (
        weights[2][:width].reshape(width, 2, 1),)
    compact = CompactFFN(counts, len(ids), matrices, rt.stream, hidden=2, intermediate=1)
    calls = []

    def grouped(x, weight, out, indices, *, alignment_m):
        # Non-padding rows actually presented to each GEMM, never the
        # allocated/padded size, nor the predicted or admitted row count.
        slots = indices.index_select(0, compact.positions)
        live = slots == 64
        calls.append(int(live.sum()))
        if live.any() and not torch.equal(weight[64], torch.full_like(weight[64], rt.cache.residents[rank][0])):
            raise AssertionError("active replica does not contain its committed expert")
        out.copy_(torch.bmm(weight.index_select(0, indices).float(), x.float().unsqueeze(-1)).squeeze(-1))

    compact.prepare_routes(ids, torch.full_like(ids, 1/8, dtype=torch.float32))
    compact.stage_input(activation)
    with patch.dict(CompactFFN.gemms.__globals__, {"mdg": NS(m_grouped_bf16_gemm_nt_contiguous=grouped)}):
        compact.compute()
    slots = compact.m_indices.index_select(0, compact.positions)
    if (not torch.equal(compact.input[compact.positions], activation[compact.sources])
            or not torch.equal(torch.bincount(slots, minlength=width), torch.tensor(counts))):
        raise AssertionError("FFN packing diverged from the dispatched routes")
    if rank == 1:
        trace._row(1)["dispatch_counts"] = tuple(counts)
        trace._ffn_rows(1, rt, compact)
    return compact.output.clone(), calls, int((slots == 4).sum())


def _reference(activation, choices, moved):
    # Direct logical expert computation. Never reads scratch, replica weights,
    # admitted counts or the runtime's packed/physical IDs.
    sums = [torch.zeros_like(activation, dtype=torch.float32) for _ in range(2)]
    for expert in choices:
        weight = 1 if expert == 64 else expert
        gate = activation.sum(dim=1, keepdim=True) * weight
        value = (torch.nn.functional.silu(gate) * gate) * weight
        sums[int(expert in (64, moved))].add_(value.float() / 8)
    return [x.bfloat16() for x in sums]


class GateConsumption(TestCase):
    @classmethod
    def setUpClass(cls):
        threads = torch.get_num_threads()
        if threads > 1:
            torch.set_num_threads(1)
            cls.addClassCleanup(torch.set_num_threads, threads)

    def test_gate_to_compact_ffn(self):
        for arm in "CD":
            for native in (1, 2, 3):
                for first in ("in_driver", "ticket_outstanding"):
                    for stage in ("aggregate", "after_vote", "after_native", "after_dispatch"):
                        gate = dict(arm=arm, native_rows=native, second_rows=2,
                                    first_at_gate=first, ready_at=stage)
                        times = ("absent",) if stage == "after_dispatch" else ("ready", "late")
                        for timing in times:
                            for demand in ("admit", "reject", "miss"):
                                with self.subTest(**gate, timing=timing, demand=demand):
                                    self._case(gate, timing, demand)

    def _case(self, gate, timing, demand):
        record = dict(case=gate, timing=timing, demand=demand, source="cpu_simulated_ipc",
                      order=[], actual={}, target={}, passed=False)
        try:
            with pipeline(gate["arm"], True) as (batch, _, __):
                self._consume(batch, record)
            record["passed"] = True
        except Exception as exc:
            record["error"] = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            if os.getenv("EP2_CONSUMPTION_CASES") == "1":
                print(json.dumps(record, sort_keys=True), flush=True)

    def _consume(self, batch, record, *, schedule=None, expected_tickets=None):
        m, timing, demand = batch.m, record["timing"], record["demand"]
        landing, rt = m.landing[1], m.rts[1]
        begin, pull = m.begin, landing.pull
        ready = Event()

        def remember(*args):
            batch.windows[0] = begin(*args)
            return batch.windows[0]

        def controlled(w, candidate, phase):
            flight = pull(w, candidate, phase)
            if flight is not None and candidate.slot == 65:
                flight.ready.query = ready.is_set
                if timing == "ready":
                    ready.set()
            return flight

        m.begin, landing.pull = remember, controlled
        if schedule is None:
            schedule = phases.GatePhases()._schedule
        schedule(batch, record)
        source = batch.windows[0]
        if expected_tickets is None:
            expected_tickets = 1 + int(timing != "absent")
        self.assertEqual(len(source.flights), expected_tickets)
        expert = 9 if demand == "miss" else 4
        offered = 2 if demand == "reject" else 4
        choices = [0, 1, 2, 3, expert, 6, 7, 64]
        rt.selected = torch.tensor([choices] * 4)
        rt.execution_layout = rt.owner_execution_layout = None
        rt.calibration = dict(ms_per_route=1., transfer_ms=1., min_gain_ms=0.,
                              route_ms=0., control_ms=0., rebuild_ms=0.)
        rt.replica_gpu_to_host_reads, rt.defer_routes = 0, False
        for weight in rt.weights:
            weight[0].fill_(1)  # local home expert 64

        def plan():
            if timing == "late":
                ready.set()  # after the readiness snapshot, before selection
            return _plan(rt, expert, offered)

        rt.plan = plan
        w = batch.windows[1] = Window(batch.key, 1, m.rts[2].cache.generation, batch.trace)
        m.gate(w)
        update = batch.placement(HighThroughputExpertRuntime.prepare_placement)(rt, 0)
        cold = [] if update is None else list(update.transfers)
        if cold:
            rt.mod.transfer_ops(cold, rt.weights, rt.rank, rt.metadata, rt.home)
            m.native_submitted(w)
        m.dispatch(w)
        if update is not None:
            rt.cache.commit(update)
        trace = batch.trace._rows[1]
        snap, = (d for d in trace["decisions"] if d["stage"] == "readiness_snapshot")
        promotions = [d for d in trace["decisions"] if d["stage"] == "promote"]
        second = source.flights[1].key if len(source.flights) > 1 else None
        promoted = [d["slot"] for d in promotions if d["transfer_id"] == second]
        self.assertEqual(len(promotions), len(promoted))
        activation = torch.arange(1, 9, dtype=torch.bfloat16).reshape(4, 2) / 8
        computed = [_ffn(rt, batch.trace, rank, activation) for rank in (0, 1)]
        moved = expert if demand != "reject" else None
        reference = _reference(activation, choices, moved)
        def bf16_hex(tensor):
            self.assertEqual(tensor.dtype, torch.bfloat16)
            return tensor.contiguous().view(torch.int16).numpy().astype(">i2").tobytes().hex()

        raw = [bf16_hex(c[0]) for c in computed]
        reference_raw = [bf16_hex(t) for t in reference]
        match = raw == reference_raw
        ffn = trace["ffn"]
        actual = record["target"]
        actual.update(second_ticket=second, snapshot_ready=second in snap["ready"],
                      ready_after_plan=ready.is_set(), top8_rows=int((rt.selected == 4).sum()),
                      requested=rt.last_placement["requested"][1][0],
                      proposed_rows=rt.last_placement["assigned"][1][64],
                      admitted=rt.last_placement["admitted"][1][0],
                      native_copies=[list(t) for t in cold], promotion_slots=promoted,
                      resident=ffn["residents"][0], rank1_total_rows=ffn["actual_rows"],
                      replica_rows=ffn["replica_rows"], owner_expert4_rows=computed[0][2],
                      replica_gemm_rows=computed[1][1],
                      second_consumed_rows=computed[1][1][2] if promoted else 0,
                      matched_reference=match, rank_outputs=[c[0].tolist() for c in computed],
                      rank_bf16_be=raw, reference_bf16_be=reference_raw)
        reused = m.arm == "D" and timing == "ready" and demand == "admit"
        rows = 4 if moved is not None else 0
        self.assertEqual(actual["snapshot_ready"], timing == "ready")
        self.assertEqual(actual["ready_after_plan"], timing != "absent")
        self.assertEqual(actual["admitted"], moved if moved is not None else -1)
        self.assertEqual(actual["resident"], actual["admitted"])
        self.assertEqual(cold, [] if reused or moved is None else [(1, 64, expert)])
        self.assertEqual(promoted, [64] if reused else [])
        self.assertEqual(actual["replica_gemm_rows"], [rows] * 3)
        self.assertEqual(actual["replica_rows"], rows)
        self.assertEqual(actual["owner_expert4_rows"], 4 if demand == "reject" else 0)
        self.assertTrue(match, "CPU FFN output differs from logical owner-weight reference")
        self.assertIsNone(m.fault)
