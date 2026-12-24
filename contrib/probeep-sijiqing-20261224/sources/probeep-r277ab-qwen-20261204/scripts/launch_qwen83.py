"""Launch one pinned R277AB Qwen arm in an owned EP2 container on 83."""

import argparse
import base64
from hashlib import sha256
import json
from pathlib import Path
import re
from time import time

from stage_cpu_runtime import EVIDENCE, PYTHON, REMOTE_SOURCE, TARGET, call
from portable83 import IMAGE, RUNS, WEIGHTS, devices
from portable_channel import fleet


ROOT = Path(REMOTE_SOURCE).parent
PORT = 26774


def launch(*, runtime, adapter, build, job, arm, smoke, accuracy_sha=None, replay_sha=None,
           trace_replay=False):
    for fixed, actual in (("runtime", runtime), ("adapter", adapter)):
        if not re.fullmatch(fixed + r"-[a-f0-9]{16}", actual):
            raise ValueError("expected a staged release name")
    if not re.fullmatch(r"qwen-planner-[0-9]+", build) or not re.fullmatch(r"qwen-[a-z0-9-]{4,35}", job):
        raise ValueError("invalid task-owned build or job name")
    if accuracy_sha is not None and (not re.fullmatch(r"[a-f0-9]{64}", accuracy_sha)
                                     or arm != "prediction-off" or smoke or replay_sha):
        raise ValueError("accuracy requires a pinned capture and the no-move diagnostic")
    if ((replay_sha is not None and (not re.fullmatch(r"[a-f0-9]{64}", replay_sha) or smoke))
            or (trace_replay and not replay_sha)):
        raise ValueError("paired replay requires pinned captured prompts, separate from the legacy smoke")
    capture_sha = accuracy_sha or replay_sha
    evidence = EVIDENCE / "private83-gpu"
    evidence.mkdir(mode=0o700, exist_ok=True)
    stage = EVIDENCE / "private83-cpu-stage"
    receipts = tuple(
        next(r for r in (json.loads(p.read_text()) for p in stage.glob("staged-" + base + "-*.json"))
             if r["release"] == item)
        for base, item in (("runtime", runtime), ("adapter", adapter))
    )
    pin = {r["release"]: r["inventory_sha"] for r in receipts}
    preflight = call(TARGET, evidence, "r277ab-preflight-assets", f"""
d=Path({str(ROOT)!r})
assert d.resolve(strict=True)==d and d.stat().st_uid==os.getuid() and d.stat().st_mode&0o077==0
def h(b):return hashlib.sha256(b).hexdigest()
for release,expected in {pin!r}.items():
 root=d/'source'/release
 audit=json.loads((root/'release-audited.json').read_text())['files']
 assert h(json.dumps(audit,sort_keys=True).encode())==expected
 assert all(h((root/k).read_bytes())==v for k,v in audit.items())
if {capture_sha!r} is not None:
 assert h((d/'source'/{adapter!r}/'adapter/qwen-accuracy-inputs.json').read_bytes())=={capture_sha!r}
build=d/'build-out'/{build!r}
proof=json.loads((build/'result.json').read_text())
assert proof['ok'] is True and proof['device_run'] is False
assert h((build/'lib'/proof['so']).read_bytes())==proof['sha256']
assert run(['docker','image','inspect','--format','{{{{.Id}}}}',{IMAGE!r}])['out'].strip()=={IMAGE!r}
assert Path({(WEIGHTS+'/model.safetensors.index.json')!r}).is_file()
learned=Path({RUNS!r})/'promoe-predictor-learned-train01-qwen/results'
missing=[i for i in range(1,48) if not (learned/f'layer-{{i:02d}}/checkpoint.pt').is_file()]
assert not missing,missing
result={{'ok':True,'build':proof,'runtime':{runtime!r},'adapter':{adapter!r}}}
""", timeout=22, frame_width=180)
    if preflight.get("ok") is not True:
        raise RuntimeError(preflight)
    fleet.atomic(evidence / f"{job}-preflight.json", preflight)
    # Reuse the installed skill's GPU probe for the last on-host sample.
    probe = Path("/home/elongao/.codex/skills/sijiqing-connect/scripts/fleet_probe.py")
    probe_source = probe.read_text().split("def cpustat", 1)[0]
    source = f"""
import struct
ns={{}};exec({probe_source!r},ns)
d=Path({str(ROOT)!r})
assert d.resolve()==d and d.stat().st_uid==os.getuid() and d.stat().st_mode&0o077==0
n='yf-probeep-r277ab-'+{job!r}
assert not run(['docker','ps','-aq','--filter','name=^/'+n+'$'])['out'].strip()
for port in ({PORT},{PORT + 3}):
 with socket.socket() as s:s.bind(('127.0.0.1',port))
out=d/'gpu-out';out.mkdir(mode=0o700,exist_ok=True)
j=out/{job!r};cache=out/'qwen-live29-jit'
assert out.resolve()==out and out.stat().st_uid==os.getuid() and not j.exists()
tag=lambda t,p,i:struct.pack('<HHI',t,p,i)
acl=struct.pack('<I',2)+tag(1,7,0xffffffff)+tag(2,7,0)+tag(4,5,0xffffffff)+tag(16,7,0xffffffff)+tag(32,5,0xffffffff)
for p in (out,j,cache):
 if p!=out:p.mkdir(mode=0o755,exist_ok=(p==cache))
 assert p.resolve()==p and p.stat().st_uid==os.getuid()
 for k in ('access','default'):os.setxattr(p,'system.posix_acl_'+k,acl)
ib=next(Path('/sys/class/infiniband/mlx5_0/device/infiniband_verbs').glob('uverbs*')).name
cmd=['docker','run','-d','--pull=never','--name',n,'--label','yf_probeep_case=r277ab-'+{job!r},'--runtime=mthreads','--network=host','--ipc=private','--shm-size=2g','--read-only','--cap-drop=ALL','--security-opt=no-new-privileges','--ulimit','memlock=-1:-1','--tmpfs=/tmp:rw,nosuid,nodev,size=8g']
for key,value in {{"HOME":"/tmp","MUSA_VISIBLE_DEVICES":"0,1","MTHREADS_VISIBLE_DEVICES":"0,1",
                  "R277AB_RUNTIME":"/src/" + {runtime!r},"R277AB_RUNTIME_INVENTORY":{pin[runtime]!r},
                  "R277AB_ADAPTER_INVENTORY":{pin[adapter]!r},
                  "R277AB_PLANNER_SHA":{preflight["build"]["sha256"]!r}}}.items():
 cmd+=['-e',key+'='+value]
for node in (ib,'rdma_cm'):
 p='/dev/infiniband/'+node;assert Path(p).is_char_device();cmd+=['--device',p+':'+p+':rw']
for src,dst,ro in ((d/'source','/src',True),(out,'/out',False),(d/'build-out'/{build!r},'/planner',True),({WEIGHTS!r},'/weights',True),({RUNS!r},'/runs',True),('/data/10.121.37.13/sglang','/sg',True)):
 assert Path(src).is_dir()
 cmd+=['--mount','type=bind,src='+str(src)+',dst='+dst+(',readonly' if ro else '')]
cmd+=['--entrypoint','/bin/sleep',{IMAGE!r},'infinity']
(j/'container-argv.json').write_text(json.dumps(cmd)+chr(10))
g={{r[0]:r for r in ns['gpus']()}}
assert all(g[i][4]==0 and g[i][1]<=5 and g[i][3]<=256 and g[i][2]-g[i][3]>=65536 for i in (0,1)),g
(j/'devices.json').write_text(json.dumps({{i:g[i] for i in (0,1)}})+chr(10))
started=run(cmd,t=20)
(j/'container-start.json').write_text(json.dumps(started)+chr(10))
assert started['rc']==0,started
c=started['out'].strip();x=json.loads(run(['docker','inspect',c])['out'])[0]
assert x['Image']=={IMAGE!r} and x['Config']['Labels']['yf_probeep_case']=='r277ab-'+{job!r}
assert all(key+'=0,1' in x['Config']['Env'] for key in ('MUSA_VISIBLE_DEVICES','MTHREADS_VISIBLE_DEVICES'))
argv=['docker','exec','-w','/out/'+j.name,c,{PYTHON!r},'-Bu','/src/'+{adapter!r}+'/adapter/serve_bf16.py','--out','/out/'+j.name,'--port',{str(PORT)!r},'--arm',{arm!r}]
if {smoke!r}:argv+=['--smoke']
if {accuracy_sha!r} is not None:argv+=['--accuracy-sha',{accuracy_sha!r}]
if {replay_sha!r} is not None:argv+=['--replay-sha',{replay_sha!r}]
if {trace_replay!r}:argv+=['--trace-replay']
(j/'argv.json').write_text(json.dumps(argv)+chr(10))
shell='umask 022; date -u --iso-8601=ns > started.utc; "$@" >stdout.log 2>stderr.log; rc=$?; date -u --iso-8601=ns >ended.utc; echo "$rc" >.terminal.rc; mv .terminal.rc terminal.rc; exit "$rc"'
with (j/'wrapper.log').open('xb') as f:
 p=subprocess.Popen(['/bin/bash','-c',shell,'qwen',*argv],cwd=j,stdin=subprocess.DEVNULL,stdout=f,stderr=f,start_new_session=True)
result={{'job':j.name,'pid':p.pid,'container':c,'name':n,'port':{PORT},'devices':[0,1],'selected_utc':selected_observed,'last_devices':{{i:g[i] for i in (0,1)}}}}
"""
    compile(source, "<r277ab launch>", "exec")
    raw = source.encode()
    key = sha256(raw).hexdigest()
    (evidence / f"{job}-launch-source.py").write_bytes(raw)
    staged = ROOT / "launch-sources" / key
    for offset in range(0, len(raw), 1400):
        chunk = raw[offset:offset + 1400]
        encoded = base64.b64encode(chunk).decode()
        piece = call(TARGET, evidence, "r277ab-stage-gpu-launcher", f"""
p=Path({str(staged)!r});p.mkdir(mode=0o700,parents=True,exist_ok=True)
assert p.resolve()==p and p.stat().st_uid==os.getuid()
c=p/{str(offset)!r};b=base64.b64decode({encoded!r})
if not c.exists():
 with c.open('xb') as f:f.write(b)
assert c.read_bytes()==b
result={{'sha':hashlib.sha256(b).hexdigest()}}
""", timeout=17)
        if piece != {"sha": sha256(chunk).hexdigest()}:
            raise RuntimeError(piece)
    pair, checked = devices(evidence, job)
    if pair != [0, 1]:
        raise RuntimeError(f"only the qualified Qwen pair [0,1] can be used, selector returned {pair}")
    selector = json.loads((evidence / f"{job}-selector.json").read_text())
    sampled = Path(selector["evidence"]).stat().st_mtime
    if time() - sampled > 15:
        raise RuntimeError("GPU selection expired before submission")
    row = call(TARGET, evidence, "r277ab-start-qwen", f"""
import time
assert abs(time.time()-{sampled!r})<25
p=Path({str(staged)!r})
source=b''.join((p/str(i)).read_bytes() for i in range(0,{len(raw)},1400))
assert hashlib.sha256(source).hexdigest()=={key!r}
selected_observed={checked!r}
exec(compile(source,str(p),'exec'))
""", timeout=32, frame_width=200)
    fleet.atomic(evidence / f"{job}-launch.json", row)
    print(json.dumps(row), flush=True)
    if "pid" not in row:
        raise RuntimeError(row)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("runtime", "adapter", "build", "job"):
        parser.add_argument(arg)
    parser.add_argument("--arm", choices=("prediction-on", "prediction-off"), required=True)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--accuracy-sha")
    parser.add_argument("--replay-sha")
    parser.add_argument("--trace-replay", action="store_true")
    launch(**vars(parser.parse_args()))
