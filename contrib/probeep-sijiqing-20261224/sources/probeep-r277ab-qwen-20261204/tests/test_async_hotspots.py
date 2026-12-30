"""CPU protocol tests. --simulate emits observed event traces, not GPU performance."""

import json
import sys
import unittest
from dataclasses import replace
from pathlib import Path
from queue import Queue
from threading import Event

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from adapter.async_hotspots import AsyncHotspots, Candidate, native_candidates, predicted_candidates
from probeep_runtime.replica_cache import ReplicaCache


P1 = Candidate(1, 0, 64, 70, rows=10)
P2 = Candidate(1, 1, 64, 5, rows=8)
P3 = Candidate(1, 0, 65, 71, rows=6)
N1 = Candidate(0, 1, 64, 5)
N2 = Candidate(0, 0, 64, 70)


def until(manager, condition):
    # Deadlock guard only. Scenario sequencing never relies on sleep durations.
    with manager._cv:
        if not manager._cv.wait_for(condition, timeout=3):
            raise AssertionError("expected asynchronous transition missing")


class Transport:
    def __init__(self):
        self.inbox = Queue()
        self.available = True
        self.rejected = Event()

    def submit(self, ticket):
        if not self.available:
            self.rejected.set()
            return False
        self.inbox.put_nowait(ticket)
        return True

    def take(self):
        return self.inbox.get(timeout=3)


def scenario(*, prediction_first=True, favor_native=True):
    """Drive actual workers. A forced winner tests the protocol, not a pricing rule."""
    release = Event()
    started = Event()
    link = Transport()

    def predict(snapshot):
        started.set()
        if not release.wait(3):
            raise RuntimeError("missing synthetic completion")
        return snapshot

    def choose(native, predicted):
        return (native if favor_native else predicted)[0]

    manager = AsyncHotspots(predict, link.submit, choose=choose, trace=True)
    try:
        w = manager.on_input("synthetic", 0, 7, (P3, P2, P1))
        if not started.wait(3):
            raise AssertionError("predictor not started")
        if prediction_first:
            release.set()
            first = link.take()
            manager.on_gate(w)
            manager.on_hotspots(w, (N1, N2))
        else:
            manager.on_gate(w)
            manager.on_hotspots(w, (N1, N2))
            first = link.take()
            release.set()
            until(manager, lambda: manager.observe(w).prediction_done)
        if manager.observe(w).inflight != (first,):
            raise AssertionError("in-flight write was cancelled or overbooked")
        manager.on_ready(first)
        second = link.take()
        closed = manager.on_dispatch(w)
        manager.on_ready(second)
        end = manager.observe(w)
        manager.retire(w)
        return dict(scenario="prediction_first" if prediction_first else "native_first",
                    simulated_policy="force_native" if favor_native else "force_predicted",
                    evidence="CPU_control_only", transfer_clock="not_measured",
                    order=[t.kind for t in end.submitted],
                    experts=[t.candidate.expert for t in end.submitted],
                    pending_at_close=len(closed.inflight), completed=len(end.ready),
                    unsent_native=len(end.remaining_native),
                    unsent_predicted=len(end.remaining_predicted),
                    events=manager.drain_events())
    finally:
        release.set()
        manager.close(wait=True)


class SendOrderTest(unittest.TestCase):
    def make(self, predict=lambda x: x, **kwargs):
        self.link = Transport()
        manager = AsyncHotspots(predict, self.link.submit, **kwargs)
        self.addCleanup(manager.close, wait=True)
        return manager

    def test_early_send_then_remaining_compete_both_directions(self):
        for prediction_first in (True, False):
            for favor_native in (True, False):
                with self.subTest(early=prediction_first, native=favor_native):
                    result = scenario(prediction_first=prediction_first, favor_native=favor_native)
                    self.assertEqual(result["order"], [
                        "predicted" if prediction_first else "native",
                        "native" if favor_native else "predicted"])
                    self.assertEqual(result["experts"][0], 70 if prediction_first else 5)
                    self.assertEqual(result["pending_at_close"], 1)
                    self.assertEqual(result["completed"], 2)
                    self.assertEqual(result["unsent_native"] + result["unsent_predicted"], 3)
                    stages = [e["stage"] for e in result["events"]]
                    self.assertTrue(stages.index("dispatch") > stages.index("accepted"))
                    self.assertEqual(stages[-1], "ready")
                    self.assertEqual(stages.count("accepted"), 2)
                    self.assertIn("competition", [e.get("reason") for e in result["events"]])

    def test_gate_aggregation_gap_stops_exclusive_sends_then_empty_native_resumes(self):
        manager = self.make(trace=True)
        w = manager.on_input("b", 0, 0, [P1, P1, P2])
        first = self.link.take()
        manager.on_gate(w)
        manager.on_ready(first)
        manager.notify_capacity()
        self.assertEqual(manager.observe(w).remaining_predicted, (P2,))
        manager.on_hotspots(w, ())
        second = self.link.take()
        self.assertEqual(second.candidate, P2)
        stages = [e["stage"] for e in manager.drain_events()]
        self.assertGreater(max(i for i, name in enumerate(stages) if name == "accepted"),
                           stages.index("hotspots"))
        manager.on_dispatch(w)
        manager.on_ready(second)
        self.assertRaises(ValueError, manager.on_ready, second)

    def test_no_capacity_then_gate_forces_full_reconsideration(self):
        manager = self.make(trace=True)
        self.link.available = False
        w = manager.on_input("b", 0, 0, [P1])
        self.assertTrue(self.link.rejected.wait(3))
        self.assertEqual(manager.observe(w).submitted, ())
        manager.on_gate(w)
        self.link.available = True
        manager.on_hotspots(w, (N1,))
        t = self.link.take()
        self.assertEqual(t.candidate, N1)
        self.assertEqual(manager.on_dispatch(w).remaining_predicted, (P1,))
        manager.on_ready(t)
        records = manager.drain_events()
        self.assertEqual([e["reason"] for e in records if e["stage"] == "accepted"],
                         ["native_fallback_no_policy"])

    def test_slow_scoring_cannot_delay_dispatch_or_commit_stale_winner(self):
        evaluating, finish = Event(), Event()

        def choose(native, predicted):
            evaluating.set()
            finish.wait(3)
            return predicted[0]

        manager = self.make(choose=choose, trace=True)
        self.addCleanup(finish.set)
        w = manager.on_input("b", 0, 0, [P1, P2])
        first = self.link.take()
        manager.on_gate(w)
        manager.on_hotspots(w, (N1,))
        manager.on_ready(first)
        self.assertTrue(evaluating.wait(3))
        manager.on_dispatch(w)
        finish.set()
        manager.close(wait=True)
        self.assertEqual(manager.observe(w).submitted, (first,))
        self.assertIn("decision_superseded", [e["stage"] for e in manager.drain_events()])

    def test_late_prediction_and_batch_id_reuse(self):
        started, finish = Event(), Event()

        def predict(values):
            if values == (P1,):
                started.set()
                finish.wait(3)
            return values

        manager = self.make(predict, trace=True)
        self.addCleanup(finish.set)
        old = manager.on_input("repeat", 0, 0, (P1,))
        self.assertTrue(started.wait(3))
        manager.on_dispatch(old)
        manager.retire(old)
        new = manager.on_input("repeat", 0, 0, (P2,))
        finish.set()
        self.assertNotEqual(old, new)
        self.assertEqual(self.link.take().candidate, P2)
        self.assertIn("prediction_late", [e["stage"] for e in manager.drain_events()])

    def test_pending_write_stays_pinned_across_adjacent_windows(self):
        manager = self.make(max_inflight=2)
        prev = manager.on_input("b", 0, 0, [P1])
        spec = self.link.take()
        manager.on_dispatch(prev)
        manager.retire(prev)
        curr = manager.on_input("b", 1, 1, [])
        manager.on_gate(curr)
        conflict = replace(P1, generation=1, expert=75)
        same_expert = replace(P1, generation=1, slot=65)
        other = replace(P2, generation=1)
        manager.on_hotspots(curr, (conflict, same_expert, other))
        native = self.link.take()
        self.assertEqual(native.candidate, other)
        self.assertEqual(manager.observe(curr).remaining_native, (conflict, same_expert))
        manager.on_ready(spec)
        self.assertRaises(KeyError, manager.observe, prev)
        self.assertEqual(self.link.take().candidate, conflict)

    def test_last_layer_has_no_predictor_or_competition(self):
        called = Event()
        manager = self.make(lambda x: called.set() or ())
        w = manager.on_input("b", 47, 1, None)
        manager.on_gate(w)
        manager.on_hotspots(w, [replace(N2, layer=47)])
        self.assertEqual(self.link.take().kind, "native")
        manager.close(wait=True)
        self.assertFalse(called.is_set())
        self.assertEqual(manager.drain_events(), ())
        self.assertRaises(RuntimeError, manager.on_input, "b", 0, 1, ())

    def test_budget_is_total_not_merely_inflight(self):
        manager = self.make(max_inflight=2, max_per_window=2)
        w = manager.on_input("b", 0, 1, [P3, P2, P1])
        first, second = self.link.take(), self.link.take()
        manager.on_ready(first)
        manager.on_ready(second)
        self.assertEqual((first.candidate, second.candidate), (P1, P2))
        self.assertEqual(manager.on_dispatch(w).remaining_predicted, (P3,))

    def test_independent_prefills_cannot_complete_each_others_tickets(self):
        first = self.make()
        a = self.link
        second = self.make()
        b = self.link
        w1 = first.on_input("common", 0, 0, (P1,))
        w2 = second.on_input("common", 0, 0, (P1,))
        t1, t2 = a.take(), b.take()
        self.assertRaises(ValueError, first.on_ready, t2)
        self.assertRaises(RuntimeError, second.on_dispatch, w1)
        self.assertEqual(first.observe(w1).inflight, (t1,))
        self.assertEqual(second.observe(w2).inflight, (t2,))

    def test_queue_skips_stale_unstarted_job_and_releases_its_snapshot(self):
        started, release = Event(), Event()
        called = []

        def predict(x):
            called.append(x)
            if x == "slow":
                started.set()
                release.wait(3)
            return ()

        manager = self.make(predict, trace=True)
        self.addCleanup(release.set)
        w = manager.on_input("b", 0, 0, "slow")
        self.assertTrue(started.wait(3))
        manager.on_dispatch(w)
        manager.retire(w)
        w = manager.on_input("b", 1, 0, "missed")
        manager.on_dispatch(w)
        manager.retire(w)
        w = manager.on_input("b", 2, 0, "current")
        release.set()
        until(manager, lambda: manager.observe(w).prediction_done)
        self.assertEqual(called, ["slow", "current"])
        self.assertEqual(manager.observe(w).remaining_predicted, ())
        self.assertIn("dispatch_before_start", [e.get("reason") for e in manager.drain_events()])

    def test_transport_exception_is_not_a_safe_retry(self):
        attempted = Event()
        calls = []

        def broken(ticket):
            calls.append(ticket)
            attempted.set()
            raise RuntimeError("unknown submission")

        manager = AsyncHotspots(lambda x: x, broken, trace=True)
        self.addCleanup(manager.close, wait=True)
        w = manager.on_input("b", 0, 0, [P1])
        self.assertTrue(attempted.wait(3))
        self.assertIn("ambiguous submission", manager.observe(w).error)
        manager.notify_capacity()
        manager.on_dispatch(w)
        self.assertRaises(RuntimeError, manager.on_input, "b", 1, 0, ())
        self.assertEqual(len(calls), 1)

    def test_unqualified_prediction_falls_back_to_real_native(self):
        manager = self.make()
        w = manager.on_input("b", 0, 1, (replace(P1, layer=2),))
        until(manager, lambda: manager.observe(w).prediction_done)
        self.assertIn("wrong weight layer", manager.observe(w).error)
        manager.on_gate(w)
        manager.on_hotspots(w, [N2])
        self.assertEqual(self.link.take().candidate, N2)

    def test_native_cache_and_planner_rules(self):
        cache = ReplicaCache(2, 64, 16)
        layout = [[-1] * 16 for _ in range(2)]
        layout[0][:2] = [70, 71]
        layout[1][0] = 5
        counts = [[0] * 80 for _ in range(2)]
        counts[0][64:66] = [10, 6]
        counts[1][64] = 8
        self.assertEqual(predicted_candidates(1, 0, layout, counts, cache.residents),
                         (P1, P2, P3))
        update = cache.prepare(layout, 7)
        transfers = native_candidates(0, update, version=7)
        self.assertEqual(tuple((t.destination, t.slot, t.expert) for t in transfers),
                         update.transfers)
        self.assertRaises(ValueError, native_candidates, 0, update, version=8)
        self.assertEqual(predicted_candidates(1, 0, layout, counts, [[100] * 16] * 2), ())
        cache.commit(update)
        self.assertEqual(predicted_candidates(1, 1, layout, counts, cache.residents), ())
        self.assertEqual(native_candidates(0, cache.prepare(layout, 7)), ())


if __name__ == "__main__":
    if sys.argv[1:] == ["--simulate"]:
        for first in (True, False):
            for native in (True, False):
                print(json.dumps(scenario(prediction_first=first, favor_native=native)))
    else:
        unittest.main()
