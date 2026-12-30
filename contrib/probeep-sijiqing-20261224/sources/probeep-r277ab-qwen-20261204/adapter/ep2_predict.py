"""Local Qwen Learned inference. No collective, routing change or cache write.

The model hook hands capture() only this EP source's unpadded BF16 rows:
layer 0 embedding slice before RMSNorm, otherwise residual output[1] after
the fused addition and before the Attention gather. The caller qualifies
token ownership. Run predict() on a dedicated worker, never on forward.
"""

from dataclasses import dataclass
from pathlib import Path
from threading import get_ident

import torch

from probeep_runtime.qwen_learned_bridge import load_real_predictor

if __package__:
    from .async_hotspots import Candidate
else:
    from async_hotspots import Candidate


@dataclass(frozen=True)
class Snapshot:
    layer: int
    rank: int
    tensor: torch.Tensor
    ready: object


@dataclass(frozen=True)
class Result:
    top8: list[list[int]]
    candidates: tuple[Candidate, ...]
    start: object
    end: object
    candidate_ready: object


def local_candidates(layer, rank, top8, limit):
    """Count local predicted routes to remote owners. No cross-rank inference.

    Slot numbers are a proposed private landing order, never cache grants.
    The sender must validate live slots and tag the real generation separately.
    """
    if (type(layer) is not int or not 0 <= layer < 47 or type(rank) is not int
            or rank not in (0, 1) or type(limit) is not int or not 1 <= limit <= 16):
        raise ValueError("expected Qwen source 0..46, EP rank 0/1 and 1..16 slots")
    histogram = [0] * 128
    for row in top8:
        if (len(row) != 8 or len(set(row)) != 8 or
                any(type(e) is not int or not 0 <= e < 128 for e in row)):
            raise ValueError("invalid local logical Top-8")
        for e in row:
            histogram[e] += 1
    base = (1 - rank) * 64
    remote = [e for e in range(base, base + 64) if histogram[e]]
    remote.sort(key=lambda e: (-histogram[e], e))
    return tuple(Candidate(layer + 1, rank, slot, e, rows=histogram[e])
                 for slot, e in enumerate(remote[:limit], 64))


class LearnedSide:
    """One rank, one dedicated MUSA stream, all 47 verified predictor weights."""

    def __init__(self, weights: Path, device, rank: int, limit: int):
        local_candidates(0, rank, (), limit)
        self.device = torch.device("musa", device) if type(device) is int else torch.device(device)
        if self.device.type != "musa" or self.device.index is None:
            raise ValueError("explicit MUSA device index required")
        self.rank = rank
        self.limit = limit
        with torch.musa.device(self.device):
            self.stream = torch.musa.Stream(device=self.device)
            self.learned = tuple(load_real_predictor(weights, t, self.device) for t in range(1, 48))
            self.stream.wait_stream(torch.musa.current_stream(self.device))
        self._producer = get_ident()

    @torch.inference_mode()
    def capture(self, layer: int, tensor: torch.Tensor) -> Snapshot:
        """Enqueue only an owned copy and its producer event on the model stream."""
        if (type(layer) is not int or not 0 <= layer < 47 or tensor.ndim != 2
                or tensor.shape[1] != 2048 or tensor.dtype != torch.bfloat16
                or tensor.device != self.device or get_ident() != self._producer):
            raise ValueError("wrong source, device, producer or BF16 residual shape")
        owned = tensor.detach().clone()
        ready = torch.musa.Event(enable_timing=True)
        ready.record(torch.musa.current_stream(self.device))
        return Snapshot(layer, self.rank, owned, ready)

    @torch.inference_mode()
    def predict(self, snapshot: Snapshot) -> Result:
        if (snapshot.rank != self.rank or snapshot.tensor.device != self.device
                or not 0 <= snapshot.layer < 47 or get_ident() == self._producer):
            raise ValueError("predict must run on the owning rank's side worker")
        with torch.musa.device(self.device), torch.musa.stream(self.stream):
            self.stream.wait_event(snapshot.ready)
            snapshot.tensor.record_stream(self.stream)
            start = torch.musa.Event(enable_timing=True)
            end = torch.musa.Event(enable_timing=True)
            candidate_ready = torch.musa.Event(enable_timing=True)
            start.record(self.stream)
            ids = self.learned[snapshot.layer].predict_top8(snapshot.tensor)
            end.record(self.stream)
            # All host synchronization, including validation inside LearnedState,
            # stays on this worker. A CPU list also detaches from planner buffers.
            top8 = ids.cpu().tolist()
            candidates = local_candidates(snapshot.layer, self.rank, top8, self.limit)
            candidate_ready.record(self.stream)
            return Result(top8, candidates, start, end, candidate_ready)
