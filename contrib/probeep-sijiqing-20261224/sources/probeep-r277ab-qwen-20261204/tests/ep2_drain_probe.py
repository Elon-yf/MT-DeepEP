"""Two disposable spawned CPU ranks. Control local stream completion explicitly."""
from contextlib import nullcontext
import json
import multiprocessing as mp
import os
from pathlib import Path
import sys
from threading import Event
from types import SimpleNamespace as NS


def _child(pipe, rank, mode):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from adapter.ep2_sidecar import Flight, Sidecar, Window
    device = NS(type="musa", index=rank)
    host_copy, release_copy, copied, promoted = (Event() for _ in range(4))
    calls = []

    def synchronize():
        if manager.pool._thread.is_alive() or manager.sender._thread.is_alive():
            raise AssertionError("synchronized while workers can still enqueue")
        calls.append("sync")
        pipe.send(("sync", rank, copied.is_set(), promoted.is_set()))
        if not pipe.poll(8) or pipe.recv() != "finish":
            raise AssertionError("missing device release")
        if mode == "device_fault":
            raise RuntimeError("injected device fault")
        copied.set()
        if mode != "stale_reader":
            promoted.set()

    sys.modules["torch"] = NS(musa=NS(current_device=lambda: rank, device=nullcontext,
                                      synchronize=synchronize))
    rt = NS(rank=rank, device=device)
    event = NS(query=copied.is_set)
    item = NS(layer=47, slot=64)
    flight = Flight(f"r{rank}:last", item, 0, event, None, 1, 0, 0, "early", 0)
    window = Window("fixture", 46, 0, None, pending=(item,))

    def pull(w, candidate, phase):
        if not w.permits.pop((phase, 0)):
            raise AssertionError("missing permit")
        host_copy.set()
        if not release_copy.wait(5):
            raise TimeoutError("missing driver release")
        if mode == "partial":
            raise SystemExit("injected partial copy")
        return flight

    bank = NS(pull=pull, fence=[event, None])
    manager = Sidecar("D", rt, [rt] * 48, {47: bank})
    if mode != "empty":
        manager._wake(window)
        if not host_copy.wait(5):
            raise TimeoutError("no final copy")
        manager.gate(window)
        manager.compete(window, NS(diagnostic_layer=46), None)
        manager.dispatch(window)
        release_copy.set()
        if mode in ("promotion", "stale_reader"):
            window.continuation[0].result(timeout=3)
            copied.set()
            bank.fence[0] = NS(query=promoted.is_set)
    else:
        bank.fence[0] = None
    if mode == "lost":
        os._exit(7)
    try:
        result = manager.drain_local()
    except RuntimeError as exc:
        outcome = ("failed", rank, str(exc), type(exc.__cause__).__name__)
    else:
        outcome = ("local", rank, result)
    for call in (manager.drain_local, lambda: manager.begin("late", 47, None, None)):
        try:
            call()
        except RuntimeError:
            continue
        raise AssertionError("reused stopped rank")
    if calls != ["sync"]:
        raise AssertionError("expected one device sync")
    pipe.send(outcome)
    # Preserve the mock home on both sides until the parent records the pair.
    if not pipe.poll(8) or pipe.recv() != "end-fixture":
        raise AssertionError("missing end of fixture")
    pipe.send(("held", rank, manager.rts[0] is rt))

def _pair(ctx, slow, mode):
    processes, pipes, records = {}, {}, []
    fast = 1 - slow

    def take(rank, kind):
        pipe = pipes[rank]
        if not pipe.poll(6):
            raise TimeoutError((rank, kind))
        row = pipe.recv()
        if row[:2] != (kind, rank):
            raise AssertionError(row)
        records.append(row)
        return row

    try:
        for i in (0, 1):
            pipes[i], other = ctx.Pipe()
            proc = ctx.Process(target=_child, args=(other, i, mode if i == slow else "copy"))
            proc.start()
            processes[i] = proc
            other.close()
        take(fast, "sync")
        pipes[fast].send("finish")
        take(fast, "local")
        if mode == "lost":
            processes[slow].join(5)
            if processes[slow].exitcode != 7:
                raise AssertionError("missing interrupted peer")
        else:
            obs = take(slow, "sync")
            if obs[2:] != (mode in ("promotion", "stale_reader"), False):
                raise AssertionError(obs)
            if not processes[fast].is_alive() or pipes[slow].poll():
                raise AssertionError("premature exit or completion")
            pipes[slow].send("finish")
            take(slow, "local" if mode in ("copy", "promotion", "empty") else "failed")
        for i in (fast, slow):
            if i == slow and mode == "lost":
                continue
            pipes[i].send("end-fixture")
            if take(i, "held")[2] is not True:
                raise AssertionError("bank lost")
            processes[i].join(5)
            if processes[i].exitcode != 0:
                raise AssertionError("unexpected exit")
        return dict(slow=slow, mode=mode, events=records,
                    codes=[processes[i].exitcode for i in (0, 1)])
    finally:
        for p in processes.values():
            if p.is_alive():
                p.kill()
                p.join(3)
            p.close()
        for pipe in pipes.values():
            pipe.close()


if __name__ == "__main__":
    ctx = mp.get_context("spawn")
    for i, mode in enumerate(("copy", "promotion", "empty", "partial", "device_fault",
                              "stale_reader", "lost")):
        print(json.dumps(_pair(ctx, i % 2, mode)), flush=True)
