"""EP8 calibration at D bind, before the first timed client pool.

The input from A is a dispatch/FFN proxy, not a complete migration price.
Frame timing covers consensus, readiness and IPC-to-cache publication. It
excludes solver time and victim installation; the inclusive MoE timer still
charges all of those operations to D during serving. Never modify a live slot.
"""
from dataclasses import asdict
import hashlib
import json
import math
import os
from pathlib import Path

SIZE = 6291456
PAIRS = 16


def base_values(cfg, layout):
    if (cfg.get('scope') != 'Qwen4-BF16-EP8-35' or not isinstance(cfg.get('evidence'), dict)
            or cfg['evidence'].get('run') != 'q4f6a' or cfg['evidence'].get('epoch') != 1
            or cfg['evidence'].get('image_revision') != 'f6ade2cfd5319390b8d892863ebfb0ebfb37a5f5'
            or 'prices' in cfg or cfg.get('layout_sha256') != layout):
        raise ValueError('need measured q4f6a input pinned to the installed layout')
    values = cfg['base']
    if (set(values) != {'alignment', 'ms_per_route', 'route_ms'}
            or type(values['alignment']) is not int or not 1 <= values['alignment'] <= 4096
            or any(type(x) not in (int, float) or not math.isfinite(x) or x <= 0
                   for x in values.values())):
        raise ValueError('invalid q4f6a BF16 base prices')
    return values


def schedule():
    # Every sender and every receiver appears twice; alternate AB / BA.
    for i in range(PAIRS):
        src = i % 8
        dst = (src + (1 if i < 8 else 7)) % 8
        for size in ((0, SIZE) if i % 2 == 0 else (SIZE, 0)):
            yield src, dst, size


def fit(base, frames):
    from q4plan import Prices
    from pr1.probeep_runtime.expert_migration import NormalCostMeter
    if len(frames) != 2 * PAIRS:
        raise ValueError('incomplete EP8 calibration')
    meter = NormalCostMeter()
    for f, key in zip(frames, schedule()):
        elapsed, copy = f['rank_ns'], f['ipc_ms']
        if ((f['src'], f['dst'], f['bytes']) != key or len(elapsed) != 8
                or any(type(t) is not int or t <= 0 for t in elapsed)
                or (key[2] == 0 and copy is not None)
                or (key[2] and (type(copy) not in (int, float) or not math.isfinite(copy) or copy <= 0))):
            raise ValueError('invalid EP8 frame')
        meter.record_frame(copied_bytes=key[2], frame_ms=max(elapsed) / 1e6)
        if copy is not None:
            meter.record_copy(copied_bytes=key[2], copy_ms=copy)
    costs = meter.costs(payload_bytes=SIZE, route_ms=base['route_ms'],
                        ms_per_route=base['ms_per_route'])
    if not costs or costs['control_ms'] <= 0 or costs['transfer_ms'] <= 0:
        raise ValueError('no identifiable positive EP8 price')
    return Prices(**base, **{k: costs[k] for k in ('control_ms', 'transfer_ms', 'min_gain_ms')})


def verify(path, sha, input_sha, base):
    raw = path.read_bytes()
    doc = json.loads(raw)
    if (hashlib.sha256(raw).hexdigest() != sha or doc['input_sha256'] != input_sha
            or doc['prices'] != asdict(fit(base, doc['frames']))):
        raise ValueError('calibration does not match measured frames')
    return doc['prices']

def calibrate(policy, ep):
    import time
    import torch
    import torch.distributed as dist
    from q4layout import _agree
    from q4plan import Plan
    p = policy
    assert not p.enabled and p.size == SIZE and p.pending is None and not any(p.slots)
    assert p.bank.live is None and not torch.musa.is_current_stream_capturing()
    frames = []
    # Scratch is p.cache[0], with no published slot or provenance. No runtime
    # ticket, cache hit, model weight update or prediction history is created.
    pairs = list(schedule())
    for i, (src, dst, size) in enumerate(pairs[:2] + pairs):
        plan = Plan(src*35, dst*35, 0, 1, False, 'calibration', 0.0)
        torch.musa.current_stream().synchronize()
        dist.barrier(group=p.group)
        start = time.perf_counter_ns()
        assert p._consensus(0, plan)
        if size:
            p.bank.send(p.weights, (0, plan.source, plan.victim))
            if p.bank.sent:
                p.bank.event.synchronize()
        else:
            p.bank.sent = False
        assert p.bank.poll()
        if size and p.rank == dst:
            p._receive(0)
            p.bank.consumed.synchronize()
        elapsed = time.perf_counter_ns() - start
        ms = float(p.bank.start.elapsed_time(p.bank.event)) if p.bank.sent else None
        rows = [None] * 8
        dist.all_gather_object(rows, (elapsed, ms), group=p.group)
        assert [r for r,x in enumerate(rows) if x[1] is not None] == ([src] if size else [])
        if i >= 2:
            frames.append(dict(src=src, dst=dst, bytes=size,
                               rank_ns=[x[0] for x in rows], ipc_ms=rows[src][1]))
    p.bank.sent = False
    p.bank.consumed = None
    assert p.pending is None and not any(p.slots) and not any(p.provenance) and not p.stats
    price = fit(p.base, frames)
    raw = json.dumps(dict(input_sha256=p.sha, frames=frames, prices=asdict(price)),
                     sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
    digest = hashlib.sha256(raw).hexdigest()
    def publish():
        path = Path(os.environ['Q4CLOCK_DIR']) / 'calibration.json'
        if p.rank == 0:
            with path.open('xb') as f:
                f.write(raw)
                f.flush()
                os.fsync(f.fileno())
        return None, digest
    _agree(ep, 'calibration', publish)
    print(f'Q4_PR1_METER {p.rank} {digest} {len(frames)}', flush=True)
    return price
