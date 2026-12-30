"""CPU spawn probe: a drained host queue does not certify the last device copy."""
import json
import multiprocessing as mp
import os
from pathlib import Path
import sys
import threading
from types import SimpleNamespace


def _child(pipe, direct):
    accepted, release, ready = (threading.Event() for _ in range(3))

    def after_drain():
        ticket, = window.continuation
        drained = (not manager.pool._thread.is_alive() and not manager.sender._thread.is_alive()
                   and ticket.done() and ticket.exception() is None
                   and manager.last is flight and window.flights == [flight] and not manager.fault)
        pipe.send(("drain", drained, flight.ready.query()))

    # Threading shutdown callbacks run last-in first-out. Observe the real
    # adapter's exit hook, without invoking shutdown ourselves.
    threading._register_atexit(after_drain)
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from adapter.ep2_sidecar import Flight, Sidecar, Window

    def pull(w, candidate, phase):
        if w is not window or candidate is not item or not w.permits.pop((phase, 0)):
            raise RuntimeError("wrong final admission")
        accepted.set()
        if not release.wait(5):
            raise TimeoutError("sender did not reach normal teardown")
        return flight

    item = SimpleNamespace(layer=47, slot=64)
    flight = Flight("last", item, 0, SimpleNamespace(query=ready.is_set),
                    None, 1, 0, 0, "early", 0)
    window = Window("fixture", 46, 0, None, pending=(item,))
    manager = Sidecar("D", None, [None] * 48, {47: SimpleNamespace(pull=pull)})
    threading._register_atexit(release.set)
    manager._wake(window)
    if not accepted.wait(3):
        raise TimeoutError("sender never admitted the final copy")
    pipe.send(("accepted", True, flight.ready.query()))
    if direct:
        os._exit(7)  # Disposable child only; the sender is still inside pull.


def _case(ctx, direct):
    rx, tx = ctx.Pipe(duplex=False)
    proc = ctx.Process(target=_child, args=(tx, direct))
    with rx, tx:
        proc.start()
        tx.close()
        proc.join(10)
        if proc.is_alive():
            proc.kill()
            proc.join(2)
            raise TimeoutError("spawn child did not exit")
        events = []
        while rx.poll():
            try:
                events.append(rx.recv())
            except EOFError:
                break
        code = proc.exitcode
        proc.close()
    expected = [("accepted", True, False)]
    if not direct:
        expected.append(("drain", True, False))
    if code != (7 if direct else 0) or events != expected:
        raise RuntimeError(f"unexpected spawn exit: direct={direct}, code={code}, events={events}")
    # A missing drain receipt is not evidence about the device after exit.
    return dict(process_exit=code, accepted=events[0][1], host_drained=events[-1][0] == "drain",
                device_ready=events[-1][2], device_confirmed=any(e[2] for e in events))


if __name__ == "__main__":
    context = mp.get_context("spawn")
    print(json.dumps(dict(start_method=context.get_start_method(),
                          normal_return=_case(context, False),
                          direct_exit=_case(context, True)), sort_keys=True))
