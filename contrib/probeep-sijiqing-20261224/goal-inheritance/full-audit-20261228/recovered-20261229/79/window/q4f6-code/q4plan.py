"""Qwen4 BF16 adapter to PR #1's normal-admission solver (single transfer).

A physical slot in the post-EPLB layout is a PR home expert. If borrowing a busy
duplicate, charge its evacuation first, then compare the result to doing nothing.
"""
from dataclasses import dataclass
import math
import numpy as np
import q4_pr1_cpu
from pr1.probeep_runtime.native_admission import require_normal_search
from pr1.probeep_runtime.expert_migration import select_critical_migrations

SEARCH = require_normal_search(q4_pr1_cpu)
# PR #1's EP8 profile prices relief over four eligible uses. This is an
# admission assumption, not an observation that a copy was consumed four times.
EP8_RELIEF_HORIZON = 4


@dataclass(frozen=True)
class Prices:
    alignment: int
    ms_per_route: float
    transfer_ms: float
    control_ms: float
    route_ms: float
    min_gain_ms: float

    def __post_init__(self):
        if type(self.alignment) is not int or not 1 <= self.alignment <= 4096:
            raise ValueError("invalid FFN alignment")
        if self.ms_per_route <= 0 or self.transfer_ms <= 0 or any(
            not math.isfinite(p) or p < 0 for p in vars(self).values()
        ):
            raise ValueError("need finite positive row and IPC costs")


@dataclass(frozen=True)
class Plan:
    source: int
    victim: int
    alternate: int
    rows: int
    ready: bool
    kind: str
    gain_ms: float


def prepare(mapping):
    table = np.asarray(mapping)
    if (table.shape != (280,) or table.dtype.kind not in "iu"
            or not np.array_equal(np.unique(table), np.arange(256))):
        raise ValueError("require complete EP8 35-slot EPLB mapping")
    duplicates = np.bincount(table, minlength=256)[table] > 1
    alternatives = {int(v): tuple(int(a) for a in np.flatnonzero(table == table[v]) if a != v)
                    for v in np.flatnonzero(duplicates)}
    return ~duplicates, alternatives


def choose(geometry, raw, cache, predicted, price, *, cold=True, search=SEARCH):
    counts = np.asarray(raw)
    if (counts.shape != (280,) or counts.dtype.kind not in "iu"
            or counts.min() < 0 or counts.max() > 65536):
        raise ValueError("invalid physical Top8 histogram")
    counts = counts.astype(np.int64, copy=False)
    unique, alternatives = geometry
    align = price.alignment
    def padded(x):
        return (x + align - 1) // align * align
    costs = padded(counts).reshape(8, 35).sum(1)
    src = int(costs.argmax())
    peak = int(costs[src])
    other = int(np.partition(costs, -2)[-2])
    audit = dict(candidates=0, native_calls=0, predicted=0, resident=0, current=0)
    # Keep this optimistic bound on the same horizon as the final solver.
    relief_bound = EP8_RELIEF_HORIZON * (peak - other) * price.ms_per_route
    if relief_bound <= price.control_ms + price.min_gain_ms:
        return None, audit
    base = src * 35
    sources = [s for s in range(base, base + 35) if unique[s] and counts[s] > 0]
    sources.sort(key=lambda s: (-int(counts[s]), s))
    if not sources:
        return None, audit
    def native(payload):
        audit["native_calls"] += 1
        return search(payload)
    best = None
    for dest in range(8):
        if dest == src or costs[dest] >= peak:
            continue
        # Select one borrowable duplicate per destination. Include its true
        # rerouting cost, also when its alternate is on a third rank.
        choices = []
        for v in range(dest * 35, dest * 35 + 35):
            for a in alternatives.get(v, ()):
                if a // 35 == src:
                    continue
                extra = padded(counts[a] + counts[v]) - padded(counts[a])
                choices.append((max(costs[a // 35] + extra, other), counts[v], v, a))
        if not choices:
            continue
        _, _, v, a = min(choices)
        adjusted = counts.copy()
        adjusted[a] += adjusted[v]
        adjusted[v] = 0
        evacuation = int(counts[v]) * price.route_ms
        after = padded(adjusted).reshape(8, 35).sum(1)
        if after.max() != peak or after[dest] >= peak:
            continue
        candidates, kinds = [], {}
        present = cache.get(dest)
        predicted_s = predicted.get(dest)
        for s in dict.fromkeys([*sources[:3], predicted_s, present]):
            if s not in sources or (s != present and not cold):
                continue
            kind = "predicted" if s == predicted_s else "resident" if s == present else "current"
            # Choose a split with the smaller padded maximum; only one bank
            # and one migration are available. Actual grants use rank prefixes.
            rows = int(counts[s])
            gap = peak - int(after[dest])
            target = min(rows, max(1, gap // 2))
            options = {target, min(rows, int(padded(target))), max(1, target // align * align),
                       min(rows, max(1, rows - int(padded(rows - target))))}
            def pair(n):
                return (max(peak + padded(rows-n) - padded(rows), after[dest]+padded(n)), n)
            moved = min(options, key=pair)
            candidates.append((dest, int(s), int(moved), s == present))
            kinds[s] = kind
            audit[kind] += 1
        if not candidates:
            continue
        audit["candidates"] += len(candidates)
        loads = adjusted.reshape(8, 35).sum(1).tolist()
        _, path, report = select_critical_migrations(
            loads, candidates, price.ms_per_route, price.transfer_ms, int(cold),
            home_experts=35, min_gain_ms=price.min_gain_ms, expert_counts=adjusted.tolist(),
            alignment=align, control_ms=price.control_ms + evacuation, route_ms=price.route_ms,
            max_admissions=1, replica_slots=1, ranks_per_node=8, relief_horizon=EP8_RELIEF_HORIZON,
            transfer_mode="disjoint_rounds", native_search=native if search is not None else None)
        if not path:
            continue
        item, = path
        s = item["expert"]
        plan = Plan(s, v, a, item["rows"], item["resident"], kinds[s],
                    report["predicted_net_gain_ms"])
        if best is None or (plan.gain_ms, plan.ready) > (best.gain_ms, best.ready):
            best = plan
    if best and search is not None and not audit["native_calls"]:
        raise RuntimeError("PR1 native search bypassed")
    return best, audit


def projected(counts, plan):
    result = counts.copy()
    s, v, a = plan.source, plan.victim, plan.alternate
    result[a] += result[v]
    result[v] = plan.rows
    result[s] -= plan.rows
    return result


def redirect(ids, plan, prefix):
    # Only the selected ordinal prefix of s moves. All existing v rows must
    # be evacuated to a genuine copy of the same logical expert.
    import torch
    mask = ids == plan.source
    grant = max(0, plan.rows - int(prefix))
    out = torch.where(ids == plan.victim, plan.alternate, ids)
    if grant:
        ordinal = torch.cumsum(mask.flatten(), 0, dtype=torch.int32).view_as(ids)
        out = torch.where(mask & (ordinal <= grant), plan.victim, out)
    return out
