"""Warmup observer lifecycle. Never install on the native or measured route."""
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import closing
from unittest import TestCase
from unittest.mock import patch

from test_ep2_forward import pipeline, torch
from adapter.ep2_warm_probe import WarmProbe


class ProbeLifecycle(TestCase):
    def test_rejects_non_d_before_patching(self):
        with pipeline("C", False) as (batch, _, _):
            with self.assertRaises(ValueError):
                WarmProbe(batch.m)
            self.assertNotIn("capture", vars(batch.m.learned))

    def test_owner_and_foreign_replacement(self):
        with pipeline("D", False) as (batch, _, _), closing(WarmProbe(batch.m)) as probe:
            side = batch.m
            with self.assertRaises(ValueError):
                WarmProbe(side)
            side.learned.capture(0, torch.ones(1))
            side.pool.submit(lambda: None).result(timeout=3)
            self.assertEqual(probe.observe(), "tracked_clear")
            with ThreadPoolExecutor(1) as worker:
                self.assertEqual(worker.submit(probe.observe).result(timeout=3), "unknown")
                with self.assertRaises(RuntimeError):
                    worker.submit(probe.close).result(timeout=3)
            self.assertEqual(probe.observe(), "tracked_clear")
            other = lambda *a: None
            side.learned.capture = other
            self.assertEqual(probe.observe(), "unknown")
            probe.close()
            self.assertIs(side.learned.capture, other)
            self.assertNotIn("submit", vars(side.pool))
            self.assertNotIn("submit", vars(side.sender))
            self.assertNotIn("predict", vars(side.learned))

    def test_untrustworthy_completion(self):
        with pipeline("D", False) as (batch, _, _):
            side = batch.m
            cancelled = Future()
            cancelled.cancel()
            with patch.object(side.sender, "submit", new=lambda fn: cancelled), closing(WarmProbe(side)) as probe:
                snap = side.learned.capture(0, torch.ones(1))
                side.pool.submit(lambda: None).result(timeout=3)
                with patch.object(snap.ready, "query", return_value=1):
                    self.assertEqual(probe.observe(), "unknown")
                self.assertEqual(probe.observe(), "tracked_clear")
                side.sender.submit(lambda: None)
                self.assertEqual(probe.observe(), "unknown")
