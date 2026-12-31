import ast, importlib.util, sys, types
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
import numpy as np
root=Path(__file__).parent/'q4f6-code'
src=(root/'q4probe.py').read_text(); tree=ast.parse(src)
route=next(n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and n.name=='route')
assert not any(isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr=='choose' for n in ast.walk(route))
# Fake runtime modules, collective-free route harness.
torch=types.ModuleType('torch'); torch.distributed=types.ModuleType('torch.distributed'); torch.bfloat16=object(); torch.int64=object(); torch.int32=object()
sys.modules['torch']=torch; sys.modules['torch.distributed']=torch.distributed
q4plan=types.ModuleType('q4plan')
@dataclass(frozen=True)
class Plan: source:int; victim:int; alternate:int; rows:int; ready:bool; kind:str; gain_ms:float
q4plan.Plan=Plan
q4plan.redirect=lambda ids, plan, prefix: ('redirected',plan.source,plan.victim,plan.rows)
q4plan.projected=lambda raw, plan: raw
sys.modules['q4plan']=q4plan
q4ipc=types.ModuleType('q4ipc'); q4ipc.Bank=object; q4ipc.forecast=lambda *a: None
sys.modules['q4ipc']=q4ipc
spec=importlib.util.spec_from_file_location('q4probe_strict',root/'q4probe.py'); mod=importlib.util.module_from_spec(spec);sys.modules['q4probe_strict']=mod;spec.loader.exec_module(mod)
# Init a minimal Probe object and a single source expert count.
p=mod.Probe.__new__(mod.Probe); p.current=0;p.enabled=True;p.bank=types.SimpleNamespace();p.pending=None;p.prediction=None;p.prediction_plan=None;p.stats=Counter();p.forecast_status='none';p.forecast_miss_reason=None;p.slots=[{} for _ in range(40)];p.provenance=[{} for _ in range(40)];p.rank=0;p.step=1;p.table=np.repeat(np.asarray((list(range(256))+[1]*24),dtype=np.int64)[None,:],40,axis=0);p.table[:,35]=1;p.table[:,70]=1;p.table[:,0]=0;p._counts=lambda ids: np.array([[1]+[0]*279]+[[0]*280 for _ in range(7)],dtype=np.int64);p._progress=lambda:None;p._submit=lambda l:None;p._consensus=lambda l,plan:True;p._install=lambda l,plan:None
# 1. no plan: owner fallback and no consume.
p.route(None,None); assert p.action['action']=='home'; assert p.action['choice_async_status']=='owner_fallback'; assert p.action['predicted']==0
# 2. not-ready plan: request path never consumes; fill request is represented by demand_fill/busy.
p.prediction_plan=Plan(0,35,70,1,False,'predicted',0.0); p._send=lambda l,plan,origin: ('sent',origin)
p.route(None,None); assert p.action['action'] in ('demand_fill','busy'); assert p.action['consumed'] is None
# 3. ready plan without local slot publication: must not consume and must fall back owner.
p.prediction_plan=Plan(0,35,70,1,True,'predicted',0.0); p.slots[0].clear(); p.route(None,None); assert p.action['action']=='home'; assert p.action['consumed'] is None
# 4. ready plan with publication: consumes once, then plan is cleared.
p.prediction_plan=Plan(0,35,70,1,True,'predicted',0.0); p.slots[0][1]=0;p.provenance[0][1]={'layer':0,'step':1,'source':0,'dst':1}; p.route(None,None); assert p.action['action']=='consume'; assert p.action['predicted']==1; assert p.prediction_plan is None
# 5. stale/unsafe source is owner fallback.
p.prediction_plan=Plan(279,35,70,1,True,'predicted',0.0); p.route(None,None); assert p.action['action']=='home'; assert p.action['forecast_miss_reason']=='invalid_plan_geometry'
# 6. A ready plan with missing provenance is also owner fallback.
p.prediction_plan=Plan(0,35,70,1,True,'predicted',0.0); p.slots[0][1]=0; p.provenance[0].clear(); p.route(None,None); assert p.action['action']=='home'; assert p.action['forecast_miss_reason']=='ready_plan_missing_provenance'
# 7. Non-positive rows never enter consume/fill.
p.prediction_plan=Plan(0,35,70,0,True,'predicted',0.0); p.route(None,None); assert p.action['action']=='home'; assert p.action['forecast_miss_reason']=='invalid_plan_rows'
# 8. A ready plan cannot be consumed while consensus says the bank/event is busy.
p.prediction_plan=Plan(0,35,70,1,True,'predicted',0.0); p.slots[0][1]=0; p.provenance[0][1]={'layer':0,'step':1,'source':0,'dst':1}; p._consensus=lambda l,plan: False; p.route(None,None); assert p.action['action']=='home'; assert p.action['forecast_miss_reason']=='ready_plan_not_ready'
print('strict_mock_p0_ok no_plan_owner not_ready_no_consume unpublished_ready_no_consume published_ready_consume unsafe_owner_fallback')
