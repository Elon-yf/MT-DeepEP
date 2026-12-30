"""Single-window current-route competition. All times are integer nanoseconds."""

from dataclasses import dataclass

MIB = 1 << 20
POLICIES = ("adap", "craft", "slim", "fused")
HOME = "home"


@dataclass(frozen=True)
class Candidate:
    expert: int
    target: int
    ready_ns: int
    payload_bytes: int
    exposed_ns: int = 0
    slot_ok: bool = True
    version_ok: bool = True
    path_ok: bool = True

    @property
    def key(self):
        return f"e{self.expert}->r{self.target}"


@dataclass(frozen=True)
class Window:
    id: str
    # Logical current-layer rows per origin rank and expert; immutable router.
    counts: tuple[tuple[int, ...], ...]
    owners: tuple[int, ...]
    row_ns: tuple[int, ...]
    prefix_ns: tuple[int, ...]
    suffix_ns: int
    cutoff_ns: int
    tx_bytes: tuple[int, ...]
    rx_bytes: tuple[int, ...]
    limit_ns: int  # external terminal budget for Fused
    slim_ns_per_mib: int
    candidates: tuple[Candidate, ...]

    def __post_init__(self):
        def nat(value):
            return type(value) is int and value >= 0

        n = len(self.counts)
        e = len(self.owners)
        if not isinstance(self.id, str) or not self.id or n < 2 or e < 1:
            raise ValueError("require a window id, at least two ranks and one expert")
        if any(len(row) != e or not all(map(nat, row)) for row in self.counts):
            raise ValueError("counts must be a rectangular matrix of nonnegative integers")
        if not all(nat(r) and r < n for r in self.owners):
            raise ValueError("invalid expert owner")
        for field in (self.row_ns, self.prefix_ns, self.tx_bytes, self.rx_bytes):
            if len(field) != n or not all(map(nat, field)):
                raise ValueError("rank profiles and budgets must contain one integer per rank")
        if not all(self.row_ns):
            raise ValueError("rank row cost must be positive")
        if not all(map(nat, (self.suffix_ns, self.cutoff_ns, self.limit_ns, self.slim_ns_per_mib))):
            raise ValueError("timing, limits and price must be nonnegative integer units")
        seen = set()
        for c in self.candidates:
            if not nat(c.expert) or c.expert >= e or not nat(c.target) or c.target >= n:
                raise ValueError("candidate outside current experts/ranks")
            if self.owners[c.expert] == c.target or c.key in seen:
                raise ValueError("a replica must be unique and distinct from its owner")
            seen.add(c.key)
            if not all(map(nat, (c.ready_ns, c.payload_bytes, c.exposed_ns))):
                raise ValueError("candidate times and payload must be nonnegative integers")
            if not all(type(x) is bool for x in (c.slot_ok, c.version_ok, c.path_ok)):
                raise ValueError("candidate validity flags must be booleans")


@dataclass(frozen=True)
class Option:
    key: str
    owner: int | None
    target: int | None
    expert: int | None
    eligible: bool
    reason: str
    observed_rows: int
    assigned_rows: int
    ready_ns: int
    end_ns: int
    rank_rows: tuple[int, ...]
    new_weight_bytes: int | None  # None = inadmissible, never submitted
    adap_ns: int | None          # larger is better
    slim_scaled_ns: int | None   # larger is better, multiply time by MIB to avoid rounding


@dataclass(frozen=True)
class Decision:
    policy: str
    choice: Option   # fallback HOME for Fused when no action meets target
    status: str


def evaluate(window: Window) -> tuple[Option, ...]:
    """Build a common feasible menu. Copy at most one current expert per window.

    The copy can move only rows from its destination's existing logical routes.
    The destination finishes its old work before serving those extra rows. Charge
    readiness on that branch once and expose only additional contention globally.
    """
    totals = [sum(column) for column in zip(*window.counts, strict=True)]
    rank_rows = [0] * len(window.counts)
    for home, total in zip(window.owners, totals, strict=True):
        rank_rows[home] += total
    finish = [p + n * t for p, n, t in zip(window.prefix_ns, rank_rows, window.row_ns, strict=True)]
    baseline = max(finish) + window.suffix_ns
    options = [Option(HOME, None, None, None, True, "baseline", 0, 0, 0, baseline,
                      tuple(rank_rows), 0, 0, 0)]
    for c in window.candidates:
        src, dst = window.owners[c.expert], c.target
        rows = window.counts[dst][c.expert]
        reason = (
            "slot" if not c.slot_ok else
            "version" if not c.version_ok else
            "path" if not c.path_ok else
            "tx_budget" if c.payload_bytes > window.tx_bytes[src] else
            "rx_budget" if c.payload_bytes > window.rx_bytes[dst] else
            "late" if c.ready_ns > window.cutoff_ns else
            "no_rows" if rows == 0 else "eligible"
        )
        if reason != "eligible":
            options.append(Option(c.key, src, dst, c.expert, False, reason, rows, 0, c.ready_ns,
                                  baseline, tuple(rank_rows), None, None, None))
            continue
        placed = list(rank_rows)
        placed[src] -= rows
        placed[dst] += rows
        end = list(finish)
        end[src] -= rows * window.row_ns[src]
        end[dst] = max(end[dst], c.ready_ns) + rows * window.row_ns[dst]
        # Start after the same unchanged suffix and count exposure exactly once.
        without_exposure = max(end) + window.suffix_ns
        terminal = without_exposure + c.exposed_ns
        # Adap: with observed current routes there is just one world of mass 1.
        adap = (baseline - without_exposure) - c.exposed_ns
        # Slim: only the batch endpoint matters; time and bytes are separate fields.
        slim = (baseline - terminal) * MIB - c.payload_bytes * window.slim_ns_per_mib
        options.append(Option(c.key, src, dst, c.expert, True, reason, rows, rows, c.ready_ns,
                              terminal, tuple(placed), c.payload_bytes, adap, slim))
    return tuple(options)


def _select(policy: str, legal: tuple[Option, ...], limit_ns: int) -> Decision:
    """Rank one shared legal menu. Its first entry is home; ties keep menu order."""
    if policy == "adap":
        return Decision(policy, max(legal, key=lambda x: x.adap_ns), "selected")
    if policy == "craft":
        return Decision(policy, min(legal, key=lambda x: x.end_ns), "selected")
    if policy == "slim":
        return Decision(policy, max(legal, key=lambda x: x.slim_scaled_ns), "selected")
    if policy == "fused":
        bound = tuple(x for x in legal if x.end_ns <= limit_ns)
        if not bound:
            return Decision(policy, legal[0], "no_action_meets_target")
        return Decision(policy, min(bound, key=lambda x: (x.new_weight_bytes, x.end_ns)), "target_met")
    raise ValueError(f"unknown policy: {policy}")


def compare(window: Window) -> tuple[tuple[Option, ...], tuple[Decision, ...]]:
    """Score all rules against the same window and return its option details."""
    options = evaluate(window)
    legal = tuple(x for x in options if x.eligible)
    return options, tuple(_select(name, legal, window.limit_ns) for name in POLICIES)


def plan(window: Window, policy: str) -> Decision:
    """Evaluate the current window and run only the configured rule."""
    if policy not in POLICIES:
        raise ValueError(f"unknown policy: {policy}")
    legal = tuple(x for x in evaluate(window) if x.eligible)
    return _select(policy, legal, window.limit_ns)
