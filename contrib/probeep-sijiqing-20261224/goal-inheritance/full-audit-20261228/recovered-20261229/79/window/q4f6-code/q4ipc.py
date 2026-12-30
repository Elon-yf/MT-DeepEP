"""Existing verified G17 one-bank MUSA IPC primitive and history forecaster only."""
import ctypes as C
import numpy as np
import torch
import torch.distributed as dist

def forecast(history, current):
    # Match batches in routing space, not expert IDs across unrelated layers.
    p = current / max(1, current.sum())
    samples = np.stack(history).astype(np.float64)
    normalized = samples / np.maximum(1, samples.sum(2, keepdims=True))
    distance = np.abs(normalized[:, 0] - p).sum(1)
    w = 1 / (distance + 1e-4) ** 2
    weights = .5 * w / w.sum()
    weights[-1] += .5
    return (normalized[:, 1:] * weights[:, None, None]).sum(0) * current.sum()


class Handle(C.Structure):
    _fields_ = [("raw", C.c_char * 64)]


class Bank:
    """A single dedicated allocation per producer, mapped once per peer."""
    def __init__(self, rank, group, size, parts):
        self.rank, self.group, self.size = rank, group, size
        if dist.get_world_size(group) != 8:
            raise RuntimeError("Q4 staging IPC requires an eight-rank CPU group")
        self.ptr, self.peers = None, {}
        handles = self._stage("export", self._export)
        self._stage("map", lambda: self._map(handles, parts))

    def _stage(self, stage, work):
        # Never enter the next collective while a peer can still fail locally.
        try:
            record = (self.rank, stage, work(), None)
        except Exception as exc:
            record = (self.rank, stage, None, f"{type(exc).__name__}: {exc}")
        records = [None] * 8
        dist.all_gather_object(records, record, group=self.group)
        for i, (rank, phase, _, error) in enumerate(records):
            if rank != i or phase != stage or error is not None:
                reason = error or "rank or phase mismatch"
                cleanup = self._rollback()
                raise RuntimeError(f"Q4 IPC {stage} failed on rank {i}: {reason}{cleanup}")
        return [record[2] for record in records]

    def _rollback(self):
        # An exporter must outlive every mapping of its allocation. Even a
        # failed close must reach this handshake; leave reclamation to process
        # exit if the driver cannot confirm that every mapping was closed.
        closed = True
        for addr in self.peers.values():
            try:
                self.check(self.rt.musaIpcCloseMemHandle(addr))
            except Exception:
                closed = False
        statuses = [None] * 8
        dist.all_gather_object(statuses, closed, group=self.group)
        if not all(statuses):
            return f"; peer close failed on rank {statuses.index(False)}, release deferred to exit"
        freed = True
        if self.ptr is not None:
            try:
                self.check(self.rt.musaFree(self.ptr))
            except Exception:
                freed = False
        dist.all_gather_object(statuses, freed, group=self.group)
        return "" if all(statuses) else f"; free failed on rank {statuses.index(False)}"

    def _export(self):
        self.rt = C.CDLL("libmusart.so")
        ptr = C.c_void_p
        self.rt.musaMalloc.argtypes = [C.POINTER(ptr), C.c_size_t]
        self.rt.musaFree.argtypes = [ptr]
        self.rt.musaIpcGetMemHandle.argtypes = [C.POINTER(Handle), ptr]
        self.rt.musaIpcOpenMemHandle.argtypes = [C.POINTER(ptr), Handle, C.c_uint]
        self.rt.musaIpcCloseMemHandle.argtypes = [ptr]
        self.rt.musaMemcpyAsync.argtypes = [ptr, ptr, C.c_size_t, C.c_int, ptr]
        allocation = ptr()
        self.check(self.rt.musaMalloc(C.byref(allocation), self.size))
        self.ptr = allocation
        h = Handle()
        self.check(self.rt.musaIpcGetMemHandle(C.byref(h), self.ptr))
        return bytes(h)

    def _map(self, handles, parts):
        for peer, raw in enumerate(handles):
            if peer != self.rank:
                addr = C.c_void_p()
                self.check(self.rt.musaIpcOpenMemHandle(C.byref(addr), Handle.from_buffer_copy(raw), 1))
                self.peers[peer] = addr.value
        self.stream = torch.musa.Stream()
        self.event = torch.musa.Event(enable_timing=True)
        self.start = torch.musa.Event(enable_timing=True)
        self.saved = [torch.empty_like(t[0]) for t in parts]
        self.live = None
        self.sent = False
        self.ready = torch.zeros(1, dtype=torch.int32)
        self.consumed = None

    @staticmethod
    def check(status):
        if status:
            raise RuntimeError(f"Q4 staging IPC failed: {status}")

    def send(self, weights, key):
        layer, s, v = key
        self.sent = self.rank == s // 35
        if self.sent:
            self.stream.wait_stream(torch.musa.current_stream())
            self.start.record(self.stream)
            addr = self.peers[v // 35]
            for t in weights[layer]:
                part = t[s % 35]
                length = part.numel() * part.element_size()
                self.check(self.rt.musaMemcpyAsync(addr, part.data_ptr(), length, 3,
                                                   self.stream.musa_stream))
                addr += length
            self.event.record(self.stream)

    def poll(self):
        self.ready.fill_(int(not self.sent or self.event.query()))
        dist.all_reduce(self.ready, op=dist.ReduceOp.MIN, group=self.group)
        return bool(self.ready[0])

    def restore(self):
        if self.live is not None:
            for live, saved in zip(self.live, self.saved):
                live.copy_(saved)
            self.live = None


