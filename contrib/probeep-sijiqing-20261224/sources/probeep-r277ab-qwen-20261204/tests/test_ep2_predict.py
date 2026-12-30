"""Host-side checks of EP2 inference orchestration; not a MUSA execution test."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from adapter import ep2_predict as ep


class PredictTest(unittest.TestCase):
    def test_both_ranks_exclude_local_owners_sort_by_rows_and_expert(self):
        top8 = [[0, 1, 63, 64, 65, 66, 127, 126],
                [0, 1, 2, 3, 65, 66, 126, 127]]
        left = ep.local_candidates(46, 0, top8, 3)
        right = ep.local_candidates(0, 1, top8, 4)
        self.assertEqual([(c.expert, c.rows) for c in left], [(65, 2), (66, 2), (126, 2)])
        self.assertEqual([(c.expert, c.rows) for c in right], [(0, 2), (1, 2), (2, 1), (3, 1)])
        self.assertEqual([(c.layer, c.slot, c.destination) for c in left],
                         [(47, 64, 0), (47, 65, 0), (47, 66, 0)])
        self.assertEqual(ep.local_candidates(0, 1, (), 1), ())
        self.assertEqual(ep.local_candidates(0, 0, [list(range(8))], 8), ())

    def test_reject_invalid_layout_no_padding_or_duplicate_experts(self):
        for ids in ([-1] + list(range(7)), list(range(7)) + [6], list(range(9))):
            with self.assertRaises(ValueError):
                ep.local_candidates(0, 0, [ids], 4)
        for cfg in ((47, 0, [], 4), (1, 2, [], 4), (1, 1, [], 17)):
            with self.assertRaises(ValueError):
                ep.local_candidates(*cfg)

    def test_snapshot_is_owned_and_no_wait_on_forward(self):
        # CPU storage for data, recording stand-ins for stream operations. No
        # replacement of the actual predictor is used for reported CPU accuracy.
        calls = []

        class Marker:
            def __init__(self, enable_timing):
                if not enable_timing:
                    raise AssertionError("timing disabled")

            def record(self, stream):
                calls.append(("record", self, stream))

        class Stream:
            def wait_event(self, marker):
                calls.append(("wait", marker))

            def wait_stream(self, stream):
                calls.append(("initial", stream))

        class Model:
            def __init__(self, target):
                self.target = target

            def predict_top8(self, hidden):
                calls.append(("MLP", self.target, float(hidden[0, 0])))
                return torch.arange(64, 72, dtype=torch.int64).view(1, 8)

        class Device:
            Event = Marker
            device = stream = staticmethod(nullcontext)

            @staticmethod
            def current_stream(_):
                return "producer"

        Device.Stream = lambda device: Stream()
        with (patch.object(ep.torch, "musa", Device, create=True),
              patch.object(ep, "load_real_predictor", side_effect=lambda path, t, d: Model(t)),
              patch.object(torch.Tensor, "record_stream", lambda *a: None)):
            # Bypass the real device exclusively for this orchestration test.
            original = torch.device
            fake = type("DeviceIndex", (), {"type": "musa", "index": 0})()
            with patch.object(ep.torch, "device", return_value=fake):
                side = ep.LearnedSide(Path("unused"), 0, 0, 1)
            side.device = original("cpu")
            self.assertEqual([m.target for m in side.learned], list(range(1, 48)))
            tensor = torch.ones((1, 2048), dtype=torch.bfloat16)
            snapshot = side.capture(46, tensor)
            tensor.zero_()
            self.assertEqual(calls, [("initial", "producer"), ("record", snapshot.ready, "producer")])
            with self.assertRaises(ValueError):
                side.predict(snapshot)
            with ThreadPoolExecutor(1) as executor:
                result = executor.submit(side.predict, snapshot).result(timeout=5)
            self.assertEqual(calls[2:], [("wait", snapshot.ready),
                                        ("record", result.start, side.stream), ("MLP", 47, 1.0),
                                        ("record", result.end, side.stream),
                                        ("record", result.candidate_ready, side.stream)])
            self.assertEqual(result.top8, [list(range(64, 72))])
            self.assertEqual(result.candidates[0].expert, 64)
            with self.assertRaises(ValueError):
                side.capture(0, tensor.float())


if __name__ == "__main__":
    unittest.main()
