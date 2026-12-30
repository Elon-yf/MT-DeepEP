"""CPU only. Force the same ballot through different host submission orders.

Barriers belong to this fixture, never the model. Keep the existing second
ticket → target snapshot → admission → CPU CompactFFN reference checks.
"""
import json
import os
from pathlib import Path
import sys
from threading import Event, get_ident
from time import monotonic_ns
from unittest import TestCase
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_ep2_gate_consumption import GateConsumption as _Consumption, phases, pipeline, torch

# Do not expose the imported TestCase to unittest discovery.
consume = _Consumption()._consume
del _Consumption

SCHEDULES = ("before", "across", "inside", "after", "revoked")


def _schedule(test, batch, record):
    """Hold the early ticket open until the chosen moment; second always wins."""
    m, trace = batch.m, batch.trace
    rt, landing = m.rts[0], m.landing[1]
    predict, pull, copy = m.learned.predict, landing.pull, landing.ipc.copy_local
    early, blocked, enter, release = (Event() for _ in range(4))
    schedule, order = record["case"]["schedule"], record["order"]
    main = get_ident()

    def forecasts(snapshot):
        result = predict(snapshot)
        result.candidates = (phases.Candidate(1, 1, 64, 5, rows=4),
                             phases.Candidate(1, 1, 65, 4, rows=2))
        return result

    def wait_first():
        blocked.set()
        if not early.wait(8):
            raise TimeoutError("first completion")

    def first_outstanding(w, item, phase):
        f = pull(w, item, phase)
        if f is not None and item.slot == 64:
            f.ready.query, f.ready.synchronize = early.is_set, wait_first
        return f

    def peer(transfers):
        test.assertNotEqual(get_ident(), main)
        (_, slot, _), = transfers
        order.append(f"enter:{slot}")
        if slot == 65:
            enter.set()
            if schedule == "across" and not release.wait(8):
                raise TimeoutError("waiting for native return")
        size = copy(transfers)
        order.append(f"exit:{slot}")
        return size

    def drain():
        m.sender.submit(lambda: None).result(timeout=3)
        test.assertIsNone(m.fault)

    m.learned.predict = forecasts
    landing.pull, landing.ipc.copy_local = first_outstanding, peer
    try:
        w = m.begin(batch.key, 0, torch.zeros(4, 2048, dtype=torch.bfloat16), trace)
        w.future.result(timeout=3)
        test.assertTrue(blocked.wait(3))
        m.gate(w)
        update = rt.prepare_placement(0)
        test.assertIs(m.compete(w, rt, update), update)
        test.assertEqual(w.ballot["priority"], "predicted")
        test.assertEqual(w.ballot["in_flight"], [w.flights[0].key])
        order.append("vote")
        if schedule in ("before", "across"):
            early.set()
            test.assertTrue(enter.wait(3))
            if schedule == "before":
                drain()

        def native():
            order.append("native_enter")
            if schedule == "inside":
                early.set()
                drain()
            rt.mod.transfer_ops(update.transfers, rt.weights, rt.rank, rt.metadata, rt.home)
            order.append("native_exit")

        marker = trace._record()
        start = monotonic_ns()
        native()
        end = monotonic_ns()
        trace._native_batch(rt, update.transfers, rt.weights, marker, start, end)
        m.native_submitted(w)
        release.set()
        if schedule != "revoked":
            early.set()
            drain()
        m.dispatch(w)
        order.append("dispatch")
        early.set()
        drain()
        m.seal(w)
    finally:
        early.set()
        release.set()

    row = trace._rows[0]
    vote, = (d for d in row["decisions"] if d["stage"] == "competition")
    record["ballot"] = vote
    record["rank"] = rt.rank
    record["cutoff_ns"] = w.cutoff_ns
    record["native_batches"] = [{k: v for k, v in b.items() if k != "submit_boundary_ns"}
                                for b in row["native_batches"]]
    record["tickets"] = [{k: v for k, v in t.items() if k not in ("start_ns", "ready_ns")}
                         for t in row["transfers"] if t["kind"] == "predicted"]
    test.assertEqual([f.phase for f in w.flights],
                     ["early"] + ({"after": ["open"], "revoked": []}.get(schedule, ["winner"])))
    test.assertEqual(vote["submitted"], schedule in ("before", "across", "inside"))
    test.assertFalse(w.permits)


class SubmitOrder(TestCase):
    def test_competition_to_host_call(self):
        with patch.object(phases.GatePhases, "_schedule", _schedule):
            for schedule in SCHEDULES:
                for timing in (("absent",) if schedule == "revoked" else ("ready", "late")):
                    for arm in "CD":
                        case = dict(arm=arm, schedule=schedule)
                        row = dict(case=case, timing=timing, demand="admit", order=[], target={},
                                   source="cpu_controlled_host_order", passed=False)
                        with self.subTest(**case, timing=timing):
                            try:
                                with pipeline(arm, True) as (batch, _, __):
                                    consume(batch, row)
                                row["passed"] = True
                            finally:
                                if os.getenv("EP2_SUBMIT_CASES") == "1":
                                    print(json.dumps(row, sort_keys=True), flush=True)
