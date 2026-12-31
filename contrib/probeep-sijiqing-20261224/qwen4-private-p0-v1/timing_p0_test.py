"""Contract test for host-side P0 timing fields; no MUSA runtime required."""
import importlib.util
import sys
import types
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np

root = Path(__file__).parent / "q4f6-code"
torch = types.ModuleType("torch")
torch.distributed = types.ModuleType("torch.distributed")
torch.bfloat16 = object()
torch.int64 = object()
torch.int32 = object()
sys.modules["torch"] = torch
sys.modules["torch.distributed"] = torch.distributed

q4plan = types.ModuleType("q4plan")

@dataclass(frozen=True)
class Plan:
    source: int
    victim: int
    alternate: int
    rows: int
    ready: bool
    kind: str
    gain_ms: float

q4plan.Plan = Plan
q4plan.redirect = lambda ids, plan, prefix: ids
q4plan.projected = lambda raw, plan: raw
sys.modules["q4plan"] = q4plan
q4ipc = types.ModuleType("q4ipc")
q4ipc.Bank = object
q4ipc.forecast = lambda *args: None
sys.modules["q4ipc"] = q4ipc

spec = importlib.util.spec_from_file_location("q4probe_timing", root / "q4probe.py")
mod = importlib.util.module_from_spec(spec)
sys.modules["q4probe_timing"] = mod
spec.loader.exec_module(mod)

p = mod.Probe.__new__(mod.Probe)
p.current = 0
p.enabled = True
p.bank = types.SimpleNamespace()
p.pending = None
p.prediction = None
p.prediction_plan = None
p.stats = Counter()
p.forecast_status = "none"
p.forecast_miss_reason = None
p.slots = [{} for _ in range(40)]
p.provenance = [{} for _ in range(40)]
p.rank = 0
p.step = 1
p.table = np.repeat(np.asarray((list(range(256)) + [1] * 24), dtype=np.int64)[None, :], 40, axis=0)
p.table[:, 35] = 1
p.table[:, 70] = 1
p.table[:, 0] = 0
p._counts = lambda ids: np.array([[1] + [0] * 279] + [[0] * 280 for _ in range(7)], dtype=np.int64)
p._progress = lambda: None
p._submit = lambda layer: None
p._consensus = lambda layer, plan: True

p.route(None, None)
required = {
    "counts_us", "progress_us", "ipc_poll_us", "ipc_submit_us",
    "consensus_us", "forecast_us", "broadcast_us", "offer_consensus_us",
    "observe_us", "decision_us",
}
missing = required.difference(p.action)
assert not missing, f"missing timing fields: {sorted(missing)}"
assert p.action["forecast_us"] is None
assert p.action["broadcast_us"] is None
assert p.action["observe_us"] is None
assert p.action["decision_us"] >= p.action["counts_us"]
print("timing_p0_ok host_fields_present async_copy_not_claimed_complete")
