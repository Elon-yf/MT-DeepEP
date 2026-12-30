"""Exercise the real Sidecar with deterministic CPU substitutes for IPC and events.

Set EP2_GATE_CASES=1 to write one JSON object per controlled schedule to stdout.
Only the test fixture releases barriers; no device timings are inferred.
"""
import json
import os
from pathlib import Path
import sys
from threading import Event, get_ident
from unittest import TestCase

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_ep2_forward import Candidate, pipeline, torch


class GatePhases(TestCase):
    def test_second_candidate_submission(self):
        for arm in "CD":
            for native_rows in (1, 2, 3):
                for first in ("in_driver", "ticket_outstanding"):
                    for ready_at in ("aggregate", "after_vote", "after_native", "after_dispatch"):
                        case = dict(arm=arm, native_rows=native_rows, second_rows=2,
                                    first_at_gate=first, ready_at=ready_at)
                        with self.subTest(**case):
                            self._run_case(case)

    def _run_case(self, case):
        before_native = case["ready_at"] in ("aggregate", "after_vote")
        voted = "predicted" if case["native_rows"] == 1 else "native"
        if case["ready_at"] == "after_dispatch":
            second = None
        elif before_native and voted == "predicted":
            second = "winner"
        else:
            second = "open"
        first_at_vote = "ready" if case["ready_at"] == "aggregate" else case["first_at_gate"]
        expected = dict(claimed_early=[64], pending_slots=[65], priority=voted,
                        submitting=[64] if first_at_vote == "in_driver" else [],
                        outstanding=[64] if first_at_vote == "ticket_outstanding" else [],
                        phases=["early"] + ([second] if second else []),
                        winner_submitted=second == "winner",
                        copies=[[1, 64, 5]] + ([[1, 65, 4]] if second else []),
                        native_copies=[[1, 64, 3]], second_before_native=second == "winner",
                        sender_off_forward=True, first_ready=True, permits_left=0)
        record = dict(source="cpu_simulated_ipc", case=case, expected=expected,
                      actual={}, order=[], passed=False)
        try:
            with pipeline(case["arm"], True) as (batch, _, __):
                self._schedule(batch, record)
            self.assertEqual(record["actual"], expected)
            record["passed"] = True
        except Exception as exc:
            record["error"] = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            if os.getenv("EP2_GATE_CASES") == "1":
                print(json.dumps(record, sort_keys=True), flush=True)

    def _schedule(self, batch, record):
        case, order = record["case"], record["order"]
        m, owner = batch.m, get_ident()
        rt, landing = m.rts[0], m.landing[1]
        predict, copy, pull = m.learned.predict, landing.ipc.copy_local, landing.pull
        entered, returned, waiting, ready = Event(), Event(), Event(), Event()
        callers, admissions = [], []

        def two_items(snap):
            result = predict(snap)
            # The 4-row early item would beat every native candidate if
            # it were mistakenly put back on the ballot.
            result.candidates = (Candidate(1, 1, 64, 5, rows=4),
                                 Candidate(1, 1, 65, 4, rows=2))
            return result

        def controlled_copy(transfers):
            (_, slot, _), = transfers
            callers.append(get_ident())
            order.append(f"copy:{slot}")
            if slot == 64:
                entered.set()
                if not returned.wait(8):
                    raise TimeoutError("blocked inside first copy_local")
            size = copy(transfers)
            order.append(f"return:{slot}")
            return size

        def await_ready():
            waiting.set()
            if not ready.wait(8):
                raise TimeoutError("first ticket never became ready")

        def controlled_pull(w, candidate, phase):
            flight = pull(w, candidate, phase)
            if flight is not None:
                admissions.append((candidate.slot, phase))
            if flight is not None and candidate.slot == 64:
                flight.ready.query = ready.is_set
                flight.ready.synchronize = await_ready
            return flight

        def drain():
            # A FIFO barrier on the only sender, never a wait in production.
            m.sender.submit(lambda: None).result(timeout=3)
            self.assertIsNone(m.fault)

        def release_at(stage):
            if case["ready_at"] == stage:
                order.append("release_first")
                ready.set()
                returned.set()
                drain()

        m.learned.predict = two_items
        landing.ipc.copy_local, landing.pull = controlled_copy, controlled_pull
        try:
            if case["first_at_gate"] == "ticket_outstanding":
                returned.set()
            w = m.begin(batch.key, 0, torch.zeros(4, 2048, dtype=torch.bfloat16), batch.trace)
            w.future.result(timeout=3)
            self.assertTrue(entered.wait(3))
            if returned.is_set():
                self.assertTrue(waiting.wait(3))
            self.assertEqual(len(w.flights), int(case["first_at_gate"] == "ticket_outstanding"))
            m.gate(w)
            order.append("gate")
            release_at("aggregate")
            update = rt.prepare_placement(0)
            rt.last_placement["assigned"][1][64] = case["native_rows"]
            order.append("vote")
            self.assertIs(m.compete(w, rt, update), update)
            if ready.is_set():
                drain()
            release_at("after_vote")
            early_second = "copy:65" in order
            order.append("native")
            rt.mod.transfer_ops(update.transfers, rt.weights, rt.rank, rt.metadata, rt.home)
            self.assertTrue(all(t[64].eq(3).all() for t in rt.weights))
            m.native_submitted(w)
            if ready.is_set():
                drain()
            release_at("after_native")
            m.dispatch(w)
            order.append("dispatch")
            release_at("after_dispatch")
        finally:
            returned.set()
            ready.set()

        m.seal(w)
        trace = batch.trace._rows[0]
        vote, = (d for d in trace["decisions"] if d["stage"] == "competition")
        tickets = {f.key: f.candidate.slot for f in w.flights}
        observed = dict(claimed_early=list(w.claimed_early), pending_slots=[x[2] for x in vote["pending"]],
                        priority=vote["priority"], submitting=vote["submitting_slots"],
                        outstanding=[tickets[key] for key in vote["in_flight"]],
                        phases=[t["phase"] for t in trace["transfers"]],
                        winner_submitted=vote["submitted"], copies=[list(t) for t in landing.ipc.pulls],
                        native_copies=[list(t) for t in update.transfers], second_before_native=early_second,
                        sender_off_forward=owner not in callers, first_ready=w.flights[0].ready.query(),
                        permits_left=len(w.permits))
        record["actual"] = observed
        self.assertEqual(observed["phases"], [f.phase for f in w.flights])
        self.assertEqual(admissions, [(t["slot"], t["phase"]) for t in trace["transfers"]])
        self.assertNotIn("copy:65", order[:order.index("vote")])
        self.assertNotIn("copy:65", order[order.index("dispatch"):])
        self.assertEqual(w.phase, "closed")
