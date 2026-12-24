"""Qualify the staged Qwen release and start its planner build on 83 without GPUs."""

import argparse
import json
from pathlib import Path
import re

from stage_cpu_runtime import CONTAINER, EVIDENCE, LABEL, PYTHON, REMOTE_SOURCE, TARGET, call
from portable83 import IMAGE


def main(runtime, native, build_name):
    for value, prefix in ((runtime, 'runtime'), (native, 'native')):
        if not re.fullmatch(prefix + r'-[0-9a-f]{16}', value):
            raise ValueError(f'invalid {prefix} release: {value}')
    if not re.fullmatch(r'qwen-planner-[0-9]+', build_name):
        raise ValueError('expected a numbered planner build')
    evidence = EVIDENCE / 'private83-cpu-stage'
    root = str(Path(REMOTE_SOURCE).parent)
    name = 'yf-probeep-r277ab-qwen-' + build_name
    build_label = 'r277ab-qwen-cpu-' + build_name
    row = call(TARGET, evidence, 'r277ab-start-cpu-build', f'''
import struct
d=Path({root!r}); src=d/'source'
assert d.resolve(strict=True)==d and d.stat().st_uid==os.getuid() and not d.stat().st_mode&0o077
assert (src/{native!r}/'scripts/build_qwen_native.py').is_file()
assert run(['docker','image','inspect','--format','{{{{.Id}}}}',{IMAGE!r}])['out'].strip()=={IMAGE!r}
check=run(['docker','ps','-aq','--filter','name=^/'+{name!r}+'$']);assert check['rc']==0 and not check['out'].strip()
out=d/'build-out';out.mkdir(mode=0o700,exist_ok=True)
assert out.resolve()==out and out.stat().st_uid==os.getuid()
tag=lambda t,p,i:struct.pack('<HHI',t,p,i)
acl=struct.pack('<I',2)+tag(1,7,0xffffffff)+tag(2,7,0)+tag(4,5,0xffffffff)+tag(16,7,0xffffffff)+tag(32,5,0xffffffff)
for k in ('access','default'):os.setxattr(out,'system.posix_acl_'+k,acl)
meta=d/{(build_name + '-launch')!r};meta.mkdir(mode=0o700)
argv=['docker','run','-d','--pull=never','--name',{name!r},'--label','yf_probeep_case='+{build_label!r},'--runtime=runc','--network=none','--ipc=private','--read-only','--cap-drop=ALL','--security-opt=no-new-privileges','--tmpfs=/tmp:rw,nosuid,nodev,size=4g','-e','MUSA_VISIBLE_DEVICES=','-e','MTHREADS_VISIBLE_DEVICES=','--mount','type=bind,src='+str(src)+',dst=/src,readonly','--mount','type=bind,src='+str(out)+',dst=/out','--entrypoint','/bin/sleep',{IMAGE!r},'infinity']
(meta/'container-argv.json').write_text(json.dumps(argv)+chr(10))
started=run(argv,t=15);(meta/'container-start.json').write_text(json.dumps(started)+chr(10));assert started['rc']==0,started
cid=started['out'].strip()
x=json.loads(run(['docker','inspect',cid])['out'])[0]; h=x['HostConfig']
assert x['Image']=={IMAGE!r} and x['Config']['Labels']['yf_probeep_case']=={build_label!r} and h['Runtime']=='runc' and h['NetworkMode']=='none' and not h.get('Devices') and not h.get('DeviceRequests')
cmd=['docker','exec',cid,{PYTHON!r},'-Bu','/src/'+{native!r}+'/scripts/build_qwen_native.py','/src/'+{native!r},'/out/'+{build_name!r}]
(meta/'argv.json').write_text(json.dumps(cmd)+chr(10))
shell='date -u --iso-8601=ns >started.utc; "$@" >stdout.log 2>stderr.log; rc=$?; printf "%s\\n" "$rc" >terminal.rc; date -u --iso-8601=ns >ended.utc; exit "$rc"'
with (meta/'wrapper.log').open('xb') as f:
 p=subprocess.Popen(['/bin/bash','-c',shell,'build',*cmd],cwd=meta,stdin=subprocess.DEVNULL,stdout=f,stderr=f,start_new_session=True)
result={{'cid':cid,'pid':p.pid,'name':{name!r},'output':str(out/{build_name!r}),'meta':str(meta),'native':{native!r}}}
''', timeout=24, frame_width=200)
    if 'cid' not in row:
        raise RuntimeError(row)
    (evidence / f'{build_name}-start.json').write_text(json.dumps(row, indent=2) + '\n')
    print(json.dumps(row), flush=True)

    check = (
        'import importlib,json; from pathlib import Path; '
        f'r=Path("/src/{runtime}/probeep_runtime").resolve(strict=True); '
        'names=("musa_prefill","sglang_prefill","musa_weight_ipc","qwen_learned_bridge"); '
        'ms=[importlib.import_module("probeep_runtime."+n) for n in names]; '
        'assert all(Path(m.__file__).resolve().parent==r for m in ms); '
        'print(json.dumps({m.__name__:m.__file__ for m in ms},sort_keys=True),flush=True)'
    )
    load = call(TARGET, evidence, 'r277ab-bf16-cpu-import', f'''
c={CONTAINER!r}
x=json.loads(run(['docker','inspect',c])['out'])[0]
assert x['Config']['Labels']['yf_probeep_case']=={LABEL!r} and x['HostConfig']['Runtime']=='runc'
assert not x['HostConfig'].get('Devices') and not x['HostConfig'].get('DeviceRequests')
argv=['docker','exec','-e','PYTHONPATH=/src/'+{runtime!r},c,'/usr/bin/timeout','15',{PYTHON!r},'-Bu','-c',{check!r}]
result={{'argv':argv,**run(argv,t=18)}}
''', timeout=24, frame_width=200)
    (evidence / f'{build_name}-bf16-import.json').write_text(json.dumps(load, indent=2) + '\n')
    print(json.dumps(load), flush=True)
    return 0 if load.get('rc') == 0 else 1


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('runtime', 'native', 'build_name'):
        parser.add_argument(arg)
    raise SystemExit(main(**vars(parser.parse_args())))
