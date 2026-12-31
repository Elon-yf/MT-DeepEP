import ast, importlib.util, sys, types
from pathlib import Path
import numpy as np
root=Path(__file__).parent/'q4f6-code'
src=(root/'q4probe.py').read_text()
tree=ast.parse(src)
route=next(n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and n.name=='route')
assert not any(isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr=='choose' for n in ast.walk(route)), 'route still calls choose'
predict=next(n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and n.name=='_predict')
assert any(isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr=='choose' for n in ast.walk(predict)), '_predict does not call choose'
# Lightweight import with fake runtime modules.
torch=types.ModuleType('torch'); torch.distributed=types.ModuleType('torch.distributed'); torch.bfloat16=object(); torch.int64=object(); torch.int32=object()
sys.modules['torch']=torch; sys.modules['torch.distributed']=torch.distributed
q4plan=types.ModuleType('q4plan')
from dataclasses import dataclass
@dataclass(frozen=True)
class Plan: source:int; victim:int; alternate:int; rows:int; ready:bool; kind:str; gain_ms:float
q4plan.Plan=Plan
q4plan.redirect=lambda ids, plan, prefix: ('redirected', plan.source, plan.victim, plan.rows)
q4plan.projected=lambda raw, plan: raw
sys.modules['q4plan']=q4plan
q4ipc=types.ModuleType('q4ipc'); q4ipc.Bank=object; q4ipc.forecast=lambda *a: (_ for _ in ()).throw(AssertionError('forecast not expected'))
sys.modules['q4ipc']=q4ipc
spec=importlib.util.spec_from_file_location('q4probe', root/'q4probe.py'); mod=importlib.util.module_from_spec(spec); sys.modules['q4probe']=mod; spec.loader.exec_module(mod)
p=mod.Probe.__new__(mod.Probe)
p.current=0; p.enabled=True; p.bank=types.SimpleNamespace(); p.pending=None; p.prediction=None; p.prediction_plan=None
p.stats=__import__('collections').Counter(); p.forecast_status='none'; p.forecast_miss_reason=None
p.slots=[{} for _ in range(40)]; p.provenance=[{} for _ in range(40)]; p.rank=0; p.step=1
p.table=np.repeat(np.asarray((list(range(256))+[1]*24),dtype=np.int64)[None,:],40,axis=0)
p.table[:,35]=1; p.table[:,70]=1; p.table[:,0]=0
p._counts=lambda ids: np.pad(np.array([[1]+[0]*279]+[[0]*280 for _ in range(7)],dtype=np.int64),((0,0),(0,0)))
p._progress=lambda: None; p._submit=lambda l: None; p._consensus=lambda l,plan: True
p.route(None,None)
assert p.action['action']=='home' and p.action['choice_async_status']=='owner_fallback'
# Ready immutable plan is consumed without invoking q4plan.choose.
plan=Plan(0,35,70,4,True,'predicted',0.0); p.prediction_plan=plan
# A ready plan is consumable only after its local publication record exists.
p.slots[0][1]=0
p.provenance[0][1]={'layer':0,'step':1,'source':0,'dst':1}; p._install=lambda l,plan: None
p.route(None,None)
assert p.action['action']=='consume' and p.action['choice_async_status']=='ready_plan'
assert p.action['predicted']==1
print('mock_p0_ok route_has_no_choose owner_fallback_and_ready_plan_consume')
