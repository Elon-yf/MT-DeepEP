"""Historical provenance: verify recorded files, reconstruct only the archived 17 workload."""
import ast
import hashlib
import json
import re
from collections import Counter, defaultdict
from datetime import datetime, timedelta
from pathlib import Path
from statistics import mean


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_text())


def gateway(router, prefill):
    # Both scripts: guards are #1, #2, #587. Serial section #3–362 is deliberately excluded.
    segments = {}
    for start, widths in [(363, (16, 32, 64)), (587 + 1, (16, 64, 64))]:
        for _ in range(2):
            for peak, count in zip((1, 8, 32), widths):
                segments[start] = (peak, count)
                start += count
    pending, duration, ends, peak_at, arrivals = {}, {}, [], {}, []
    for line in router.read_text().splitlines():
        line = re.sub(r'\x1b\[[\d;]*m', '', line)
        if 'method=POST uri=/v1/chat/completions ' not in line:
            continue
        key = re.search(r'request_id="([^"]+)"', line)[1]
        if 'started processing request' in line:
            n = len(arrivals) + 1
            require(key not in pending and key not in duration, 'duplicate request')
            require(n not in segments or not pending, 'overlapping script sections')
            arrivals.append(key)
            pending[key] = n
            peak_at[n] = len(pending)
        elif 'finished processing request' in line:
            require('status_code=200 ' in line and key in pending, 'unpaired response')
            pending.pop(key)
            duration[key] = int(re.search(r'latency=(\d+)', line)[1]) / 1000
            ends.append(datetime.fromisoformat(line[:19]) + timedelta(hours=8))
    require(len(arrivals) == 875 and not pending, 'incomplete gateway workload')
    stamps = [datetime.fromisoformat(s[1:20]) for s in prefill.read_text().splitlines()
              if 'POST /v1/chat/completions HTTP/1.1" 200' in s]
    require(len(ends) == len(stamps), 'prefill coverage')
    skew = [abs((x-y).total_seconds()) for x, y in zip(sorted(ends), sorted(stamps))]
    require(max(skew) <= 1, 'different service times')
    groups = defaultdict(list)
    for start, (peak, count) in segments.items():
        require(max(peak_at[n] for n in range(start, start+count)) == peak, 'wrong concurrency')
        groups[peak].extend(duration[k] for k in arrivals[start-1:start-1+count])
    return dict(post=len(ends), same_second=skew.count(0), matched_blocks=len(segments),
                gateway_ms={k: mean(v) for k, v in groups.items()},
                measured= sum(map(len, groups.values())), mean_ms=mean(sum(groups.values(), [])))


def prior_arms(gains):
    verified={}
    for group in ('g17','g18'):
        for label in ('a','d'):
            root=gains/group/'mirror'/f'{group}{label}-prefill'
            argv,log=root/'argv.json',root/'run.log'
            require('Q4_ARM='+label.upper() in argv.read_text(),'arm identity')
            if group=='g18':
                require('Q4_PROBEEP='+str(int(label=='d')) in argv.read_text(),'switch')
            verified.update({str(p):sha(p) for p in [argv,log]})
    path=gains/'g17/mirror/g17d-prefill/run.log'
    last=[json.loads(t.split(' ',1)[1]) for t in path.open() if t.startswith('Q4_RVU ')][-1]
    path=gains/'g18/mirror/g18d-prefill/run.log'
    steps=[json.loads(t.split(' ',1)[1]) for t in path.open() if t.startswith('Q4_PR1_STEP ')]
    sent,used={},Counter()
    for seq,record in enumerate(steps,1):
        require(seq==record['step'],'non-contiguous counters')
        for row in record['layers']:
            for kind in ('issued','early'):
                ticket=row[kind]
                if ticket:
                    require(ticket['id'] not in sent and ticket['step']==seq,'duplicate ticket')
                    sent[ticket['id']]=ticket
            t=row['consumed']
            if t:
                require(sent[t['id']]==t, 'unbound use')
                used[t['origin']+('_prior' if t['step']<seq else '_same')]+=1
    stats=steps[-1]['stats']
    require(len(sent)==stats['sent'] and sum(used.values())==stats['routed'],'totals disagree')
    resumed=gains/'g18/mirror/g18d-data/resumed-client.jsonl'
    require(sha(resumed)==read(gains/'g18/paired.json')['arms']['D']['detail_sha256'],'resumed client')
    return dict(files=verified,g17_last=last['stats'],g18_steps=len(steps),g18_used=used,
                g18_origin=Counter(t['origin'] for t in sent.values()),resumed=str(resumed))


def legacy(audit, gains):
    history = read(audit/'history-20261229.json')
    refs, files = [], {}
    for group, source in history.items():
        for item in source['entries']:
            f, = map(Path, item['local'])
            require(f.stat().st_size == item['bytes'] and sha(f) == item['sha256'], str(f))
            files[source['host'], f.name] = f
            refs.append(dict(group=group, path=str(f), sha256=item['sha256']))
    raw = files['79', 'rvrd17.log'].parent
    gateways = [gateway(raw/f'router-before-r{suffix}17.log', raw/f'rvr{service}17.log')
                for suffix, service in [('b','a'), ('e','d')]]
    snapshots = {int(n): ast.literal_eval(t) for n, t in re.findall(
        r'^RVU (\d+) 1 (\{.*?\}) unused', (raw/'rvrd17.log').read_text(), re.M)}
    keys = ['decisions','fills','executed','resident_hit','confirmed_hit','pred_hit','routes']
    counts = {k: sum(snapshots[j].get(k, 0)-snapshots[i].get(k, 0)
                     for i,j in [(34,155),(156,304)]) for k in keys}
    require(counts['executed'] == sum(counts[k] for k in keys[3:6]), 'unclassified executions')
    mimo = {}
    for f in raw.glob('earlysteadycap*.log'):
        if ('79', f.name) not in files:
            continue
        s = f.read_text()
        checks = re.findall(r'SGLANG_EP8_COMPETITION epoch=\d+ checked=(\d+) proposed=(\d+) confirmed=(\d+)', s)
        commits = re.findall(r'SGLANG_EP8_RESIDENT_COMMIT layer=\d+ pairs=\d+ copies=(\d+)', s)
        mimo[f.stem] = dict(reports=len(checks), counters=[sum(map(int,c)) for c in zip(*checks)] or None,
                            commits=len(commits), copies_field_sum=sum(map(int, commits)) if commits else None,
                            marker='"variant": "probeep"' in s, native_off='enable_eplb=False' in s)
    installed = read(gains/'installed-b.json')
    archived = read(gains/'g18/deployment-capture/verified.json')['files']
    for k, value in installed.items():
        require(sha(gains/'gain15b-code'/k) == value, k)
    for k, value in archived.items():
        require(sha(value['path']) == value['sha256'], k)
    runs = read(audit/'q4-run-index-v2-20261229.json')['runs']
    deployment_count = 0
    linked = []
    for name, v in runs.items():
        for field, obj in v['package'].items():
            require(sha(Path(v['package_dir'])/field) == obj['hash'], name+':'+field)
            deployment_count += 1
        for arm,c in v['clients'].items():
            require(sha(c['file']) == c['sha256'], name+':'+arm)
            pkg = runs[c['package_job']]
            source = Path(c['package_dir'])
            for k in ['serve.sh','q4probe.py','q4plan.py','q4act.py','gain_patch.py']:
                if k in pkg['package']:
                    require(sha(source/k) == pkg['package'][k]['hash'], name+k)
            linked.append(dict(job=name,arm=arm,package=c['package_job'],client=c['sha256'],
                               samples=c['samples'],launch=c['launch'],source=str(source),
                               script={k:v['hash'] for k,v in pkg['package'].items()
                                       if k in ['serve.sh','q4probe.py','q4plan.py','q4act.py','gain_patch.py']},
                               switch=c['probeep_setting'],policy=c.get('policy_counts')))
    return dict(receipts=refs, gateway=gateways, rv17_script_reconstruction=counts,early_qwen=prior_arms(gains),
                mimo=mimo, installed17=len(installed), archived18=len(archived),
                verified_package_entries=deployment_count, bindings=linked)
