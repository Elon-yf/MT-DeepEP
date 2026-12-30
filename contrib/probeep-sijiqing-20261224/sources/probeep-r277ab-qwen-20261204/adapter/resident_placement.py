"""Translate a current-route decision to the pinned ProbeEP physical slot layout."""

from dataclasses import dataclass

from competition import HOME, POLICIES, Candidate, Window, plan


@dataclass(frozen=True)
class ResidentPolicy:
    """A server-owned policy. An absent policy leaves the native path in charge."""

    name: str
    limit_ns: int | None = None
    slim_ns_per_mib: int = 0

    def __post_init__(self) -> None:
        if self.name not in POLICIES:
            raise ValueError(
                f"unknown placement rule {self.name!r}; expected {POLICIES}"
            )
        if self.name == "fused" and self.limit_ns is None:
            raise ValueError("fused requires an explicit terminal budget")
        for val in (self.limit_ns, self.slim_ns_per_mib):
            if val is not None and (type(val) is not int or val < 0):
                raise ValueError(
                    "policy costs and budget are nonnegative integer nanoseconds"
                )


@dataclass(frozen=True)
class Placement:
    """One current use of existing same-version weights, or an owner-only route."""

    decision: str
    status: str
    candidate_count: int
    home_ns: int
    end_ns: int
    expert: int | None = None
    destination: int | None = None
    slot: int | None = None
    planned_rows: int = 0


def choose_resident(
    counts: tuple[tuple[int, ...], ...],
    residents: tuple[tuple[int, ...], ...],
    home: int,
    row_ns: int,
    policy: ResidentPolicy,
) -> Placement:
    """Consider only valid resident slots; no deadline is assumed for cold copies.

    Counts are observed current Top-K assignments by source rank. The caller
    supplies an empty resident table when the weight version does not match.
    """
    world = len(counts)
    if world < 2 or len(residents) != world or home < 1:
        raise ValueError("rank scope of the route and resident tables must match")
    if any(len(row) != home * world for row in counts):
        raise ValueError("expected a source-rank histogram for all logical experts")
    slots: dict[tuple[int, int], int] = {}
    for rank, bank in enumerate(residents):
        for index, expert in enumerate(bank):
            if expert < 0:
                continue
            if (
                expert >= home * world
                or expert // home == rank
                or (expert, rank) in slots
            ):
                raise ValueError("invalid resident slot table")
            slots[expert, rank] = home + index
    owners = tuple(e // home for e in range(home * world))
    loads = owner_loads(counts, home)
    baseline = max(loads) * row_ns
    window = Window(
        id="live-current",
        counts=counts,
        owners=owners,
        row_ns=(row_ns,) * world,
        prefix_ns=(0,) * world,
        suffix_ns=0,
        cutoff_ns=0,
        tx_bytes=(0,) * world,
        rx_bytes=(0,) * world,
        limit_ns=policy.limit_ns if policy.limit_ns is not None else baseline,
        slim_ns_per_mib=policy.slim_ns_per_mib,
        candidates=tuple(
            Candidate(e, rank, 0, 0) for e, rank in slots if counts[rank][e]
        ),
    )
    pick = plan(window, policy.name)
    choice = pick.choice
    if choice.key == HOME:
        return Placement(
            HOME, pick.status, len(window.candidates), baseline, choice.end_ns
        )
    expert, destination = choice.expert, choice.target
    if expert is None or destination is None:
        raise RuntimeError("a replica decision needs an expert and a destination")
    return Placement(
        choice.key,
        pick.status,
        len(window.candidates),
        baseline,
        choice.end_ns,
        expert,
        destination,
        slots[expert, destination],
        choice.assigned_rows,
    )


def owner_loads(counts: tuple[tuple[int, ...], ...], home: int) -> tuple[int, ...]:
    """Sum all origins by contiguous expert owner range."""
    return tuple(
        sum(sum(row[begin : begin + home]) for row in counts)
        for begin in range(0, len(counts) * home, home)
    )
