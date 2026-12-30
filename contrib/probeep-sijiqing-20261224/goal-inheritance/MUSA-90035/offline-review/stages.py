"""Read sealed client, action and device records. Compute only within-job contrasts."""
import itertools
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

from origin import require, sha, json
from physical import physical

PRE = ('entry','hist','reduction','ready_check','evaluate','install','pre_tail')
METRICS = (*PRE, 'pre','dispatch','combine','comm','ffn','moe_tail','moe','outside','span')


def lines(path):
    with path.open() as fh:
        for line in fh:
            yield json.loads(line)


def measure(row):
    n = row['layers']
    acts = row['whole_actions']
    require(row['stages'] == ['dispatch_barrier','dispatch','expert_interval','combine_barrier','combine'],
            'unknown device events')
    require(all(len(row[k]) == n for k in ('times_ms','whole_actions','whole_layer_ms','ffn','moe_inclusive_ms'))
            and len(row['whole_gap_ms']) == n-1 and all(len(a['pre_ms']) == len(PRE) for a in acts),
            'partial layer timing')
    require(all(len(x)==5 for x in row['times_ms']), 'stage count')
    require(all(x['runner_returned'] and x['recv_rows']==x['output_rows'] for x in row['ffn']),
            'incomplete execution')
    a,b,ffn,c,d = map(sum, zip(*row['times_ms']))
    moe, span = sum(row['moe_inclusive_ms']), row['whole_span_ms']
    require(abs(span-sum(row['whole_layer_ms'])-sum(row['whole_gap_ms'])) < .01, 'span mismatch')
    t = dict(zip(PRE, map(sum, zip(*(x['pre_ms'] for x in acts)))))
    pre = sum(t.values())
    require(abs(pre-sum(row['device_edges']['moe_entry_to_dispatch_enter_ms'])) < .01,'front edge')
    t.update(pre=pre, dispatch=a+b, combine=c+d, comm=a+b+c+d, ffn=ffn, moe=moe,
             moe_tail=moe-pre-a-b-c-d-ffn, span=span, outside=span-moe)
    require(all(math.isfinite(x) for x in t.values()), 'nonfinite device record')
    return t


def collect(run):
    roots = [k for k in run['clients'] if run['clients'][k]['policy_counts_schema']=='frame_totals']
    require(len(roots)==1,'need one frame-based job')
    root, = roots
    folder = Path(run['path'])/'mirror'/root
    def verified(name):
        path = folder/name
        require(sha(path) == run['manifest_files'][root+'/'+name]['hash'], str(path))
        return lines(path)
    def indexed(rows,key):
        out = {}
        for row in rows:
            require(row[key] not in out, 'duplicate '+key)
            out[row[key]]=row
        return out
    clients = indexed((x for x in verified('client.jsonl') if re.fullmatch(r'W\d+_(?!seed)\w+',x.get('phase',''))),'phase')
    require(clients, 'no within-job clients')
    steps = indexed(verified('steps.jsonl'),'clock_step')
    world=int(run['settings']['ep_size'])
    tables=[indexed(verified(f'q4clock-rank{i}.jsonl'),'step') for i in range(world)]
    require(all(set(t)==set(steps) for t in tables),'missing clock steps')
    frames={}
    for step, counts in steps.items():
        phase=counts['arm']
        if phase not in clients:
            require(not re.fullmatch(r'W\d+_(?!seed)\w+',phase),'unpaired forward')
            continue
        require(phase not in frames,'duplicate phase')
        client=clients[phase]
        rows=[t[step] for t in tables]
        n=rows[0]['layers']
        require(n>0 and all(v['rank']==i and v['world']==world and v['layers']==n and
                v['arm']==phase and v['step']==step and v['shadow']['frame']==counts['frame']
                and v['layout_sha256']==rows[0]['layout_sha256'] for i,v in enumerate(rows)), 'rank contract')
        device=[measure(a) for a in rows]
        slow=max(range(world),key=lambda i:device[i]['span'])
        signatures=[]
        totals=Counter()
        for actions in zip(*(a['whole_actions'] for a in rows)):
            require(all(all(y[k]==actions[0][k] for k in ['action','issued','ready']) for y in actions),'rank disagreement')
            action=actions[0]
            require(action['action'] in ('primary','native','original') and
                    (action['action']!='primary' or (action['issued'] and action['ready'])), 'unknown action or unready')
            totals.update(issued=int(action['issued']),ready=int(action['ready']),
                          primary=int(action['action']=='primary'),native=int(action['action']=='native'))
            seg=tuple((a['logical'],a['gates']) for a in actions)
            require(all(left and right for left,right in seg), 'missing route signature')
            signatures.append(seg)
        require(all(counts[k]==v for k,v in totals.items()),'action totals')
        frames[phase]=dict(frame=counts['frame'],request=client['id'],mode=phase.split('_',1)[1],
                           signature=signatures,layout=rows[0]['layout_sha256'],n=n,
                           key=tuple(client[k] for k in ['id','prompt_sha256','body_sha256','answer','prompt_tokens']),
                           rank=slow, times=device, observed=device[slow], output=client['output'],
                           ttft=client['ttft_ms'],**totals)
    require(set(frames)==set(clients),'unmatched diagnostic client')
    return sorted(frames.values(),key=lambda f:f['frame']), physical(tables, steps, run)


def compare(left, right):
    require(left['n']==right['n'] and left['key']==right['key'] and left['layout']==right['layout'],
            'unmatched input or layout')
    diff={k:right['observed'][k]-left['observed'][k] for k in METRICS}
    by_card=[{k:y[k]-x[k] for k in METRICS} for x,y in zip(left['times'],right['times'],strict=True)]
    return dict(request=left['request'], before=left['frame'], after=right['frame'],
                slow_rank_changed=left['rank']!=right['rank'], delta=diff, cards=by_card,
                same_output=left['output']==right['output'], layers=left['n'],
                same_route=sum(x==y for x,y in zip(left['signature'],right['signature'])))


def contrasts(frames):
    groups=defaultdict(lambda:defaultdict(list))
    for f in frames:
        groups[f['request']][f['mode']].append(f)
    modes=sorted({f['mode'] for f in frames})
    require('base' in modes and len(modes)>1, 'need base and treatment')
    totals, pairs = {}, defaultdict(list)
    for mode in modes:
        items=[f for f in frames if f['mode']==mode]
        totals[mode] = {k:sum(f[k] for f in items) for k in ('issued','ready','primary','native')}
    for req,g in groups.items():
        require(sorted(g)==modes and all(len(v)==2 for v in g.values()), 'incomplete repeat')
        order=[f['mode'] for f in frames if f['request']==req]
        require(order==order[::-1] and sorted(order[:len(modes)])==modes, 'not a mirrored pair')
        for m in modes:
            pairs[m+'~repeat'].append(compare(*g[m]))
        for left,right in itertools.combinations(modes,2):
            if right=='base' or left=='split':
                left,right=right,left
            for x,y in zip(g[left],g[right]):
                pairs[right+'-'+left].append(compare(x,y))
    result={}
    for key, vals in pairs.items():
        stats={}
        for k in METRICS:
            v=[p['delta'][k] for p in vals]
            w=[c[k] for p in vals for c in p['cards']]
            stats[k]=dict(avg=mean(v), lo=min(v), hi=max(v), negative=sum(x<0 for x in v),
                          rank_min=min(w),rank_max=max(w),rank_negative=sum(x<0 for x in w),
                          rank_pairs=len(w),rank_avg=mean(w))
        result[key]=dict(stats=stats, pair_count=len(vals),same_route=sum(p['same_route'] for p in vals),
                         layers=sum(p['layers'] for p in vals), pairs=vals)
    return dict(actions=totals, comparisons=result)


def summarize(run):
    for name in ('q4act.py','q4clock.py','q4shadow.py','pair_device.py','online.cpp','rolling_cpu.cpp'):
        require(sha(Path(run['package_dir'])/name)==run['package'][name]['hash'], 'changed package: '+name)
    frames, settlement=collect(run)
    result=contrasts(frames)
    result['settlement']=settlement
    result['frames']=[{k:v for k,v in f.items() if k not in ('signature','output','times','key')} for f in frames]
    result['source']=run['path']
    arm,=run['clients']
    result['files']={str(Path(run['path'])/'mirror'/k):v['hash'] for k,v in run['manifest_files'].items()
                     if k.startswith(arm+'/') and (k.endswith(('client.jsonl','steps.jsonl')) or 'q4clock-rank' in k)}
    result['package']={k:v['hash'] for k,v in run['package'].items() if k in
                       ['q4act.py','q4clock.py','q4shadow.py','pair_device.py','tuned32.json']}
    return result
