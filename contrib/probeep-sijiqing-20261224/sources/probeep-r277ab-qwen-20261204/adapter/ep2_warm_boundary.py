"""Prefill startup evidence only: post-EXTEND host state, before final warm KV send.

No Gate, prediction, device access or timing hooks. A full receipt still needs
client/Router correlation, terminal success and an independent comparison.
"""
from functools import wraps
from hashlib import sha256
import json
import os
from pathlib import Path
import re
from threading import get_ident

PINS = {
    "sglang.srt.managers.scheduler": "6819de4091d638f9b80db6f6b28664c7758348d6b1bd194a6224ef12137779a2",
    "sglang.srt.disaggregation.prefill": "24b96a1b79c93b8d063d7d3530fde35c42ea03ccb7ad39958ad5d84fbda41977",
}
ASSIGNMENT = ("79", "79", "83", "79", "79", "83", "83", "83")
METHOD = "process_batch_result_disagg_prefill"
OUT = Path("/out")
_RID = re.compile(r"pdttft-([0-9a-f]{14})-warmup-([0-7])")
PRICES = ("ms_per_route", "transfer_ms", "route_ms", "control_ms", "rebuild_ms", "min_gain_ms")


def _native_state(rt):
    """Host metadata only. Never read weights, events or scratch on the device."""
    cache = rt.cache
    prices = getattr(rt, "calibration", None)

    def layout(value):
        return None if value is None else tuple((n, tuple(rows)) for n, rows in value)

    return dict(residents=tuple(tuple(bank) for bank in cache.residents),
                generation=cache.generation, weight_version=cache.weight_version,
                committed_request=cache._committed_request,
                committed_route_map=cache._committed_route_map,
                execution_layout=layout(getattr(rt, "execution_layout", None)),
                owner_execution_layout=layout(getattr(rt, "owner_execution_layout", None)),
                calibration={k: prices[k] for k in PRICES if k in prices} if prices else None,
                ffn_workspaces={str(n): dict(counts=tuple(ffn.counts), recv_rows=ffn.recv_rows,
                                              graph=ffn.graph is not None)
                                for n, ffn in getattr(rt, "ffn_by_slots", {}).items()})


def _need(ok, reason):
    if not ok:
        raise RuntimeError("EP2 prefill warmup: " + reason)


def _publish(row, owners, profile, requests):
    identity = {k: row[k] for k in ("run_id", "host", "pid", "rank", "gpu_uuid", "physical_gpu_expected")}
    host, rank = row["host"], row["rank"]
    _need(len(owners) == 48 and row["pid"] == os.getpid() and row["run_id"] == profile["run_id"],
          "lost rank or layer identity")
    states = []
    for i, ref in enumerate(owners):
        rt = ref()
        _need(rt is not None and rt.diagnostic_layer == i and rt.rank == rank, "changed layer owner")
        snapshot = _native_state(rt)
        _need(snapshot["calibration"] == profile["prices"][host][i], "changed frozen prices")
        states.append(snapshot)
    record = dict(identity, schema="ep2-warm-boundary/v1", phase="after_extend_before_final_warm_kv",
                  baseline=profile["baseline"], prices_sha256=profile["sha256"],
                  warmup=requests, layers=states)
    raw = (json.dumps(record, sort_keys=True, allow_nan=False, separators=(",", ":")) + "\n").encode("ascii")
    directory = OUT / row["run_id"]
    directory.mkdir(exist_ok=True)
    _need(directory.resolve(strict=True) == directory, "aliased output")
    path = directory / f"light-initial-{host}-rank{rank}.json"
    with path.open("xb") as stream:
        _need(stream.write(raw) == len(raw), "short snapshot")
    marker = dict(identity, file=path.name, sha256=sha256(raw).hexdigest(), size=len(raw))
    line = ("PROBEEP_EP2_WARM " + json.dumps(marker, separators=(",", ":")) + "\n").encode("ascii")
    _need(len(line) <= 1500 and os.write(1, line) == len(line), "short marker")


def _observe(scheduler, batch_type, mixin, native, row, owners, profile):
    expected = {i for i, host in enumerate(ASSIGNMENT) if host == row["host"]}
    _need(len(expected) == 4 and getattr(scheduler, METHOD) is native
          and vars(mixin)[METHOD] is native and not getattr(native, "_ep2_warm", False),
          "wrong role or duplicate observer")
    thread = get_ident()
    seen, complete = {}, set()
    instance = tag = smoke = None
    closed = False

    @wraps(native)
    def observe(self, batch, result):
        nonlocal instance, tag, smoke, closed
        _need(not closed and get_ident() == thread and row["pid"] == os.getpid()
              and type(self) is scheduler and (instance is None or instance is self)
              and self.enable_overlap is False and self.server_args.disable_overlap_schedule is True
              and type(batch) is batch_type and batch is self.cur_batch and batch.reqs
              and getattr(scheduler, METHOD) is observe and vars(mixin)[METHOD] is observe,
              "unexpected scheduler path")
        instance = self
        batch_ids = set()
        for req in batch.reqs:
            rid, room, chunk = req.rid, req.bootstrap_room, req.is_chunked
            _need(type(rid) is str and rid and type(room) is int and 0 < room < 2**63
                  and type(chunk) is int and chunk >= 0, "missing request identity or chunk")
            # One private, short smoke request per Prefill precedes client traffic.
            if not rid.startswith("pdttft-"):
                _need(smoke is None and not seen and len(batch.reqs) == 1 and chunk == 0,
                      "unexpected non-client request")
                smoke = room
                continue
            match = _RID.fullmatch(rid)
            _need(smoke is not None and match and room != smoke and tag in (None, match[1]),
                  "wrong phase, room or client")
            tag, index = match[1], int(match[2])
            _need(index in expected and index not in complete and index not in batch_ids,
                  "wrong Prefill or duplicate request")
            batch_ids.add(index)
            if index in seen:
                _need(seen[index] == (rid, room), "changed chunk identity")
            else:
                _need(all(other != room for _, other in seen.values()), "reused room")
                seen[index] = (rid, room)
            if chunk == 0:
                complete.add(index)
        if complete == expected:
            # Native code decrements is_chunked and can release KV. Inspect
            # input flags and detach before that code, never on first timed work.
            closed = True
            setattr(mixin, METHOD, native)
            _need(getattr(scheduler, METHOD) is native, "observer still installed")
            _publish(row, owners, profile, [dict(index=i, rid=seen[i][0], room=seen[i][1])
                                            for i in sorted(expected)])
        return native(self, batch, result)

    observe._ep2_warm = True
    setattr(mixin, METHOD, observe)


def install(row, owners, profile):
    from native_sources import _owned_symbol, _source_module
    modules = {n: _source_module(n, pin) for n, pin in PINS.items()}
    sched, prefill = PINS
    scheduler = _owned_symbol(modules, sched, "Scheduler")
    mixin = _owned_symbol(modules, prefill, "SchedulerDisaggregationPrefillMixin")
    qualname = mixin.__name__ + "." + METHOD
    native = _owned_symbol(modules, prefill, qualname)
    _need(native.__code__.co_filename == str(modules[prefill][1])
          and native.__code__.co_firstlineno == 480 and native.__qualname__ == qualname,
          "unqualified result method")
    _observe(scheduler, modules[sched][0].ScheduleBatch, mixin, native, row, owners, profile)
