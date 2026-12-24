"""CPU event barriers only: vary when the two-item prediction becomes visible."""
import json
import os
from pathlib import Path
import sys
from threading import Event, get_ident
from unittest import TestCase

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_ep2_gate_consumption as base

# Keep the same two candidates. At vote compare their 4-row head to 1/4/5 rows.
POINTS = (("early", 1), ("aggregate", 1), ("aggregate", 4), ("aggregate", 5),
          ("after_vote", 1), ("after_native", 1), ("closed", 1))


def schedule(batch, record):
    m, order, case = batch.m, record["order"], record["case"]
    rt, landing = m.rts[0], m.landing[1]
    owner = get_ident()
    entered, release = Event(), Event()
    predict, copy = m.learned.predict, landing.ipc.copy_local

    def controlled(snap):
        if get_ident() == owner:
            raise AssertionError("prediction executed on forward")
        entered.set()
        if not release.wait(8):
            raise TimeoutError("prediction was awaited on forward")
        result = predict(snap)
        result.candidates = (base.phases.Candidate(1, 1, 64, 5, rows=4),
                             base.phases.Candidate(1, 1, 65, 4, rows=2))
        order.append("predict")
        return result

    def peer(transfers):
        if get_ident() == owner:
            raise AssertionError("copy executed on forward")
        order.append("send:" + str(transfers[0][1]))
        return copy(transfers)

    def step(point):
        if case["point"] == point:
            release.set()
            w.future.result(timeout=4)
        if release.is_set():
            # Fixture-only FIFO barrier. Do not instrument the real forward.
            m.sender.submit(lambda: None).result(timeout=4)
            if m.fault:
                raise m.fault

    m.learned.predict, landing.ipc.copy_local = controlled, peer
    try:
        w = m.begin(batch.key, 0, base.torch.zeros(4, 2048, dtype=base.torch.bfloat16), batch.trace)
        if not entered.wait(4):
            raise TimeoutError("predictor did not take the job")
        step("early")
        m.gate(w)
        order.append("gate")
        step("aggregate")
        update = rt.prepare_placement(0)
        rt.last_placement["assigned"][1][64] = case["native_rows"]
        order.append("vote")
        if m.compete(w, rt, update) is not update:
            raise AssertionError("native update replaced")
        step("after_vote")
        order.append("native")
        rt.mod.transfer_ops(update.transfers, rt.weights, rt.rank, rt.metadata, rt.home)
        m.native_submitted(w)
        step("after_native")
        m.dispatch(w)
        order.append("dispatch")
        step("closed")
        m.seal(w)
    finally:
        release.set()

    vote, = (r for r in batch.trace._rows[0]["decisions"] if r["stage"] == "competition")
    record.update(ballot=vote, early=list(w.claimed_early), native=list(update.transfers),
                  tickets=[[f.key, f.phase, f.candidate.expert] for f in w.flights],
                  copies=landing.ipc.pulls, permits_left=len(w.permits))


class DrainTest(TestCase):
    def test_two_item_drain(self):
        for point, native in POINTS:
            for arm in "BCD":
                sent = arm != "B" and point != "closed"
                for timing in (("ready", "late") if sent else ("absent",)):
                    case = dict(point=point, native_rows=native, arm=arm)
                    row = dict(case=case, order=[], timing=timing, demand="admit",
                               source="cpu_queue_drain", passed=False, target={})
                    with self.subTest(**case, timing=timing):
                        try:
                            with base.pipeline(arm, True) as (batch, _, __):
                                if arm == "B":
                                    schedule(batch, row)
                                else:
                                    base.GateConsumption()._consume(
                                        batch, row, schedule=schedule, expected_tickets=2 if sent else 0)
                            self.assertEqual(len(row["copies"]), 2 if sent else 0)
                            self.assertEqual(row["permits_left"], 0)
                            row["passed"] = True
                        finally:
                            if os.getenv("EP2_DRAIN_CASES") == "1":
                                print(json.dumps(row, sort_keys=True), flush=True)
