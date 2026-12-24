"""Apply a Prefill competition decision at the pinned BF16 placement seam."""

import hashlib
from dataclasses import dataclass
from functools import wraps
from inspect import getsourcefile
from pathlib import Path
from typing import Any, Callable

from resident_placement import Placement, ResidentPolicy, choose_resident, owner_loads

from competition import HOME

RUNTIME_SHA = "93b62216f4233d4203be51eab398c6ce66664549fcaa0f7541da9086d2649878"


@dataclass(frozen=True)
class LayerSelection:
    """Policy and an optional EP-wide readiness check for a speculative copy."""

    policy: ResidentPolicy
    on_decision: Callable[[Placement], None]
    prefetch_ready: Callable[[bool], bool] | None = None
    observe: Callable[..., None] | None = None


def install(
    runtime_type: type, select: Callable[[Any], LayerSelection | None]
) -> None:
    """Bind qualified per-layer placement; inactive layers and calibration stay native.

    The external selector controls scope. The existing runtime still owns
    dispatch, combine, weight storage, FFN execution, and fallback when disabled.
    """
    original = runtime_type.prepare_placement
    source = getsourcefile(runtime_type)
    if source is None:
        raise RuntimeError("no source for the pinned placement runtime")
    path = Path(source)
    if hashlib.sha256(path.read_bytes()).hexdigest() != RUNTIME_SHA:
        raise RuntimeError(f"unqualified current-route runtime: {path}")

    @wraps(original)
    def prepare(rt: Any, version: int, *, force_plan: bool = False) -> Any:
        selection = None if force_plan else select(rt)
        if selection is None:
            return original(rt, version, force_plan=force_plan)
        if (rt.predictor_replica is None) != (selection.prefetch_ready is None):
            raise RuntimeError(
                "prediction and the placement mode must be enabled together"
            )
        return _prepare(rt, version, selection)

    runtime_type.prepare_placement = prepare


def _choice_bank(
    rt: Any, version: int, ready: Callable[[bool], bool] | None
) -> tuple[tuple[tuple[int, ...], ...], Any, bool | None]:
    """Offer a ready speculative slot to the scorer without publishing it."""
    bank = rt.cache.residents
    if rt.cache.weight_version != version:
        bank = tuple(tuple(-1 for _ in row) for row in bank)
    if ready is None or (ticket := rt.predictor_replica.ticket) is None:
        return bank, None, None
    key, _, done, _ = ticket
    if (
        (key.layer, key.version, key.generation)
        != (rt.diagnostic_layer, version, rt.cache.generation)
        or not (0 <= key.dst < rt.world and rt.home <= key.slot < rt.slots)
        or rt.cache.residents[key.dst][key.slot - rt.home] != -1
    ):
        raise RuntimeError("stale or occupied speculative slot")
    if not ready(done.query()):
        return bank, key, False
    offered = [list(row) for row in bank]
    offered[key.dst][key.slot - rt.home] = key.expert
    return tuple(map(tuple, offered)), key, True


def _prepare(rt: Any, version: int, selection: LayerSelection) -> Any:
    # Observe with the native DeepEP layout. The count matrix is identical on
    # both ranks; keep the surrounding official dispatch/combine intact.
    observed = rt.observe()
    counts = tuple(tuple(row) for row in rt.counts.detach().cpu().tolist())
    if (rt.world, rt.home, rt.slots) != (2, 64, 80):
        raise RuntimeError(
            "this experimental placement adapter requires the BF16 EP2 bank"
        )
    resident, ticket, ready = _choice_bank(rt, version, selection.prefetch_ready)
    row_ns = round(rt.calibration["ms_per_route"] * 1_000_000)
    choice = choose_resident(counts, resident, rt.home, row_ns, selection.policy)
    if selection.observe is not None:
        selection.observe(counts, resident, ticket, ready, choice)
    assigned = [
        observed[r * rt.home : (r + 1) * rt.home] + [0] * (rt.slots - rt.home)
        for r in range(rt.world)
    ]
    rt.pending_owner_layout = _layout(assigned, rt.home, rt.home)
    requested = [[-1] * (rt.slots - rt.home) for _ in range(rt.world)]
    update = None
    if choice.decision == HOME:
        rt.routed = rt.selected
        rt.dispatch_slots = rt.home
        rt.pending_execution_layout = rt.pending_owner_layout
    else:
        expert, dst, slot = choice.expert, choice.destination, choice.slot
        if (
            expert is None
            or dst is None
            or slot is None
            or resident[dst][slot - rt.home] != expert
        ):
            raise RuntimeError("selected resident disappeared before dispatch")
        source, local_expert = divmod(expert, rt.home)
        assigned[source][local_expert] -= choice.planned_rows
        assigned[dst][slot] = choice.planned_rows
        requested[dst][slot - rt.home] = expert
        route_slot = slot
        if ticket is not None and (dst, slot, expert) == (
            ticket.dst,
            ticket.slot,
            ticket.expert,
        ):
            # The existing predictor matches this demand to its ticket before
            # transport. Keep its fence and cache commit on the normal path.
            update = rt.cache.prepare(requested, version)
            if len(update.transfers) != 1:
                raise RuntimeError("expected one matching demand for the prediction")
            target, route_slot, logical = update.transfers[0]
            if (target, logical) != (dst, expert):
                raise RuntimeError("demand would use a different predicted expert")
        rt.dispatch_slots = rt.slots
        rt.pending_execution_layout = _layout(
            assigned, rt.home, rt.slots, replica=expert
        )
        # Logical router IDs and gates are immutable: only physical IDs change.
        routes = rt.selected // rt.home * rt.slots + rt.selected % rt.home
        routes.masked_fill_(rt.selected < 0, -1)
        if rt.rank == dst:
            routes.masked_fill_(rt.selected == expert, dst * rt.slots + route_slot)
        rt.routed = routes
    rt.last_placement = {
        "owner_loads": list(owner_loads(counts, rt.home)),
        "requested": requested,
        "admitted": requested,
        "assigned": assigned,
        "admission": {
            "competition": selection.policy.name,
            "reason": choice.status,
            "prefetch_ready": ready,
            "uses_prefetch": update is not None,
        },
        "decisions": [],
        "calibration": rt.calibration.copy(),
    }
    selection.on_decision(choice)
    return update


def _layout(
    counts: list[list[int]], home: int, slots: int, *, replica: int | None = None
) -> list[tuple[int, tuple[tuple[int, int], ...]]]:
    """Build native layout keys in logical expert IDs, with 128-row padding."""
    layout = []
    for rank, row in enumerate(counts):
        bank = []
        for slot, count in enumerate(row[:slots]):
            if count:
                expert = rank * home + slot if slot < home else replica
                if expert is None:
                    raise RuntimeError("live layout contains an unqualified replica")
                bank.append((expert, (count + 127) // 128 * 128))
        layout.append((slots, tuple(sorted(bank))))
    return layout
