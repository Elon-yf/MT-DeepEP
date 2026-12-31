import os; os.chdir("/home/elongao/.codex/reviews/mt-deepep-sijiqing-sync-20261224/private-p0-v1")
"""Local semantic probes for P0 plan readiness; no MUSA or remote runtime."""
import ast, importlib.util, sys, types
from pathlib import Path
import numpy as np
from collections import Counter
from dataclasses import dataclass

root = Path(__file__).parent / "q4f6-code"
src = (root / "q4probe.py").read_text()
tree = ast.parse(src)
route = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "route")
assert not any(isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
               and n.func.attr == "choose" for n in ast.walk(route))

# Fake imports sufficient to load q4probe.py and exercise route's state machine.
torch = types.ModuleType("torch")
torch.distributed = types.ModuleType("torch.distributed")
torch.bfloat16 = object(); torch.int64 = object(); torch.int32 = object()
sys.modules["torch"] = torch; sys.modules["torch.distributed"] = torch.distributed
q4plan = types.ModuleType("q4plan")
@dataclass(frozen=True)
class Plan:
    source: int; victim: int; alternate: int; rows: int; ready: bool; kind: str; gain_ms: float
q4plan.Plan = Plan
q4plan.redirect = lambda ids, plan, prefix: ids
q4plan.projected = lambda raw, plan: raw
sys.modules["q4plan"] = q4plan
q4ipc = types.ModuleType("q4ipc")
q4ipc.Bank = object
q4ipc.forecast = lambda *a: (_ for _ in ()).throw(AssertionError("forecast not expected"))
sys.modules["q4ipc"] = q4ipc
spec = importlib.util.spec_from_file_location("q4probe_semantic", root / "q4probe.py")
mod = importlib.util.module_from_spec(spec); sys.modules[spec.name] = mod; spec.loader.exec_module(mod)


def probe(consensus_result=True, slots=None, provenance=None):
    p = mod.Probe.__new__(mod.Probe)
    p.current = 0; p.enabled = True; p.bank = types.SimpleNamespace(consumed=None)
    p.pending = None; p.prediction = None; p.prediction_plan = None; p.stats = Counter()
    p.forecast_status = "none"; p.forecast_miss_reason = None; p.slots = slots or [{} for _ in range(40)]
    p.provenance = provenance or [{} for _ in range(40)]; p.rank = 0
    row = np.asarray(list(range(256)) + [1] * 24, dtype=np.int64)
    p.table = np.repeat(row[None, :], 40, axis=0)
    p.table[:, 35] = 1; p.table[:, 70] = 1; p.table[:, 0] = 0
    p._counts = lambda ids: np.array([[1] + [0] * 279] + [[0] * 280 for _ in range(7)], dtype=np.int64)
    p._progress = lambda: None; p._submit = lambda layer: None
    p._consensus = lambda layer, plan: consensus_result
    p._install = lambda layer, plan: None
    return p

# 1) A ready=True proposal with no local published slot must owner-fallback.
p = probe()
p.prediction_plan = Plan(0, 35, 70, 4, True, "predicted", 1.0)
p.route(None, None)
assert p.action["action"] == "home", p.action
assert p.action["forecast_miss_reason"] == "ready_plan_unpublished", p.action

# 2) A false consensus (copy event still active) must also owner-fallback.
slots = [{} for _ in range(40)]; slots[0][1] = 0
prov = [{} for _ in range(40)]; prov[0][1] = {"source": 0}
p = probe(consensus_result=False, slots=slots, provenance=prov)
p.prediction_plan = Plan(0, 35, 70, 4, True, "predicted", 1.0)
p.route(None, None)
if p.action["action"] == "consume":
    print("BUG_ready_plan_ignores_consensus=true")
else:
    print("BUG_ready_plan_ignores_consensus=false", p.action)

print("semantic_p0_check=completed")

# 3) A non-ready proposal whose IPC is busy must not remain a predicted plan.
slots = [{} for _ in range(40)]; prov = [{} for _ in range(40)]
p = probe(consensus_result=False, slots=slots, provenance=prov)
p.prediction_plan = Plan(0, 35, 70, 4, False, "predicted", 1.0)
p.route(None, None)
assert p.action["action"] == "home", p.action
assert p.action["choice_async_status"] == "owner_fallback", p.action
assert p.action["forecast_miss_reason"] == "nonready_plan_not_ready", p.action
assert p.action["predicted"] == 0, p.action

# 4) Malformed geometry is rejected before consensus/install.
p = probe(consensus_result=True)
p.table[:, 70] = 2
p.prediction_plan = Plan(0, 35, 70, 4, True, "predicted", 1.0)
p.route(None, None)
assert p.action["action"] == "home", p.action
assert p.action["forecast_miss_reason"] == "invalid_plan_geometry", p.action
assert p.action["predicted"] == 0, p.action

# 5) A stale provenance record must not consume a ready plan.
slots = [{} for _ in range(40)]; slots[0][1] = 0
prov = [{} for _ in range(40)]; prov[0][1] = {"layer": 1, "step": 99,
                                                "source": 0, "dst": 1}
p = probe(consensus_result=True, slots=slots, provenance=prov)
p.prediction_plan = Plan(0, 35, 70, 4, True, "predicted", 1.0)
p.route(None, None)
assert p.action["action"] == "home", p.action
assert p.action["forecast_miss_reason"] == "ready_plan_missing_provenance", p.action
print("semantic_p0_extended_check=completed")
