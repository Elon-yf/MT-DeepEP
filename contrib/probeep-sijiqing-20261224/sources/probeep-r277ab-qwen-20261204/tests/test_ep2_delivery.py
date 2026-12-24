"""Concurrent admission, lineage and smoke boundaries on simulated devices."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, get_ident
import sys
from unittest import TestCase
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_ep2_forward import Candidate, pipeline, torch, gather
from adapter.ep2_attach import observe_with_ready, capture_active


class Delivery(TestCase):
    def test_ready_exchange_reuse_clears_slots_and_quarantines_failed_upload(self):
        with pipeline("D", False) as (b, _, __):
            rt = b.m.rts[1]
            packets = []

            def observe(dest, packed, *, group):
                packets.append((packed.data_ptr(), dest.data_ptr(), packed[128:133].tolist()))
                gather(dest, packed, group=group)

            with patch.object(torch.distributed, "all_gather_into_tensor", observe):
                _, shared = observe_with_ready(rt, 7, {2: None, 3: None})
                self.assertEqual(shared, ((), (2, 3)))
                rt.selected.fill_(11)
                counts, shared = observe_with_ready(rt, 8, {})
                self.assertEqual(shared, ((), ()))
                self.assertEqual((sum(counts), counts[11]), (16, 16))
                self.assertEqual(packets[0][:2], packets[1][:2])
                self.assertEqual([p[2] for p in packets], [[7, 1, 0, 2, 3], [8, 1, 0, -1, -1]])

            with patch.object(torch.distributed, "all_gather_into_tensor",
                              side_effect=RuntimeError("peer lost")) as wire:
                with self.assertRaisesRegex(RuntimeError, "peer lost"):
                    observe_with_ready(rt, 9, {})
                with self.assertRaisesRegex(RuntimeError, "unsafe readiness buffer reuse"):
                    observe_with_ready(rt, 10, {})
                self.assertEqual(wire.call_count, 1)

    def test_c_and_d_give_the_same_worker_a_turn_and_native_wins_ties(self):
        from adapter.ep2_sidecar import Window
        for arm in "BCD":
            for rows in (1, 2):
                with self.subTest(arm=arm, rows=rows), pipeline(arm, False) as (b, _, __):
                    m = b.m
                    rt = m.rts[0]
                    w = Window(b.key, 0, m.rts[1].cache.generation, None)
                    w.prediction = m.learned.predict(m.learned.capture(0, torch.zeros(1, 2048)))
                    w.pending = (Candidate(1, 1, 64, 3, generation=w.generation, rows=rows),)
                    m.gate(w)
                    update = rt.prepare_placement(0)
                    owner, callers = get_ident(), []
                    copy = m.landing[1].ipc.copy_local
                    def observed(transfers):
                        callers.append(get_ident())
                        return copy(transfers)
                    m.landing[1].ipc.copy_local = observed
                    self.assertIs(m.compete(w, rt, update), update)
                    # Only the test pauses native work to force a free window.
                    for task in w.continuation:
                        task.result(timeout=3)
                    expected = ["winner"] if arm in "CD" and rows > 1 else []
                    self.assertEqual([f.phase for f in w.flights], expected)
                    self.assertNotIn(owner, callers)
                    m.native_submitted(w)
                    m.dispatch(w)

    def test_unclaimed_winner_cannot_escape_dispatch_or_fake_submission(self):
        from adapter.ep2_sidecar import Window
        for arm in "CD":
            with self.subTest(arm=arm), pipeline(arm, True) as (b, _, __):
                m, release = b.m, Event()
                busy = m.sender.submit(release.wait, 5)
                rt = m.rts[0]
                w = Window(b.key, 0, m.rts[1].cache.generation, b.trace)
                w.prediction = m.learned.predict(m.learned.capture(0, torch.zeros(1, 2048)))
                w.pending = (Candidate(1, 1, 64, 3, generation=w.generation, rows=2),)
                try:
                    m.gate(w)
                    m.compete(w, rt, rt.prepare_placement(0))
                    m.native_submitted(w)
                    m.dispatch(w)
                finally:
                    release.set()
                self.assertTrue(busy.result(timeout=2))
                m.seal(w)
                vote, = (d for d in b.trace._rows[0]["decisions"] if d["stage"] == "competition")
                self.assertEqual((vote["priority"], vote["submitted"]), ("predicted", False))
                self.assertFalse(m.landing[1].ipc.pulls)

    def test_cutoff_precedes_stale_cache_check(self):
        from adapter.ep2_sidecar import Window
        with pipeline("D", False) as (b, _, __):
            m = b.m
            w = Window(b.key, 0, m.rts[1].cache.generation + 1, None)
            c = Candidate(1, 1, 64, 3, generation=w.generation, rows=1)
            with self.assertRaisesRegex(RuntimeError, "stale"):
                m.landing[1].pull(w, c, "early")
            m.gate(w)
            self.assertIsNone(m.landing[1].pull(w, c, "early"))

    def test_completion_rechecks_window(self):
        for close in (False, True):
            with self.subTest(close=close), pipeline("D", False) as (b, _, __):
                m = b.m
                release, waiting = Event(), Event()
                original = m.learned.predict
                pull = m.landing[1].pull

                def predict(snap):
                    result = original(snap)
                    result.candidates = (Candidate(1, 1, 64, 3, rows=4),
                                         Candidate(1, 1, 65, 4, rows=3))
                    return result

                class Slow:
                    def query(self):
                        return release.is_set()

                    def synchronize(self):
                        waiting.set()
                        if not release.wait(3):
                            raise TimeoutError("blocked transfer")

                def delay(w, c, phase):
                    f = pull(w, c, phase)
                    if c.slot == 64:
                        f.ready = Slow()
                    return f

                m.learned.predict = predict
                m.landing[1].pull = delay
                try:
                    w = m.begin(b.key, 0, torch.zeros(1, 2048), None)
                    w.future.result(timeout=2)
                    self.assertTrue(waiting.wait(2))
                    self.assertEqual([f.candidate.slot for f in w.flights], [64])
                    if close:
                        m.gate(w)
                        m.compete(w, m.rts[0], None)
                        m.dispatch(w)
                finally:
                    release.set()
                for future in w.continuation:
                    future.result(timeout=2)
                self.assertEqual([f.candidate.slot for f in w.flights], [64] if close else [64, 65])
                self.assertTrue(w.flights[0].ready.query())

    def test_stale_peer_generation_rejected(self):
        def stale(dest, packed, *, group):
            gather(dest, packed, group=group)
            dest[130] += 1
        with pipeline("D", False) as (b, _, __), patch.object(
                torch.distributed, "all_gather_into_tensor", stale):
            with self.assertRaisesRegex(RuntimeError, "generation"):
                observe_with_ready(b.m.rts[0], 1, {})

    def test_capture_boundary_is_monotone_and_scoped(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            marker = root / "CAPTURE.json"
            run = dict(run_id="test", host="79", source="replay36", arm="D")
            self.assertFalse(capture_active(root, run, False))
            marker.write_text(json.dumps({**run, "arm": "C"}))
            with self.assertRaises(RuntimeError):
                capture_active(root, run, False)
            marker.write_text(json.dumps(run))
            self.assertTrue(capture_active(root, run, False))
            marker.unlink()
            with self.assertRaises(RuntimeError):
                capture_active(root, run, True)
