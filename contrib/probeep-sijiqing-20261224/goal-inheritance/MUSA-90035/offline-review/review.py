"""MUSA-90035. Recompute from local archives only; never import deployed services."""
import argparse
import csv
import json
import sys
from pathlib import Path
from collections import Counter

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from origin import legacy, require, sha
from stages import summarize
from clients import clients, compare
from frozen import extract, verify_devices

INDEX = Path('/home/elongao/.codex/reviews/probeep-full-audit-20261228/q4-run-index-v2-20261229.json')
GROUPS = {27:'fast',28:'router',29:'filter',33:'ready',34:'race',35:'prune',36:'veto'}
POLICY = {27:'collective / atomic',28:'standard / fused / car',29:'split: score >= 5',
          33:'split: merged ready check',34:'split: history filter',
          35:'S: matched decisions',36:'S: history veto'}


def crosscheck(version, result, folder):
    source=folder/f'forwards{version}.csv'
    with source.open(encoding='utf-8-sig',newline='') as f:
        refs=list(csv.DictReader(f))
    require(len(refs)==len(result['frames']), 'forward count')
    for a,b in zip(refs,result['frames'],strict=True):
        require((int(a['frame']),a['mode'],int(a['span_rank']),int(a['request']))==
                (b['frame'],b['mode'],b['rank'],b['request']), 'different forward')
        require(all(int(a[k])==b[k] for k in ('issued','ready','native','primary')), 'changed actions')
        for name in ('span','pre','moe','reduction','dispatch','ffn','combine'):
            ref='ffn_interval' if name=='ffn' else name
            require(abs(float(a[ref+'_ms'])-b['observed'][name])<1e-5,'different '+name)
    result['historical_export']={str(source):sha(source)}


def matrix(runs, source):
    records={}
    with source.open(encoding='utf-8-sig',newline='') as f:
        for row in csv.DictReader(f):
            a,b,pool=(row[k] for k in ('参照','比较','并发'))
            key=a+' -> '+b
            if key not in records:
                refs={}
                for name in (a,b):
                    c,=runs['skew/'+name]['clients'].values()
                    refs[name]=[c['file'],c['sha256']]
                records[key]=compare(refs,labeled=not row['问题'].startswith('偏载'))
                records[key]['checked']=[]
            group=records[key]
            require(pool not in group['checked'], 'duplicate exported contrast')
            x=group['pools'][pool]
            delta=x['deltas'][key]
            require(int(row['条数'])==x['n'] and delta['output_changes']==int(row['原文有变化']), 'client output')
            for name,side in [(a,'参照'),(b,'比较')]:
                t=x['means'][name]
                require(abs(t['ttft']-float(row['TTFT均值'+side+'ms']))<.001 and
                        abs(t['e2e']-float(row['完成均值'+side+'ms']))<.001, 'client timing')
                if t['correct'] is not None:
                    require(t['correct']==int(row[side+'精确匹配']),'quality')
            group['checked'].append(pool)
    require(len(records)==9 and all(len(g['checked'])==4 for g in records.values()),'missing cohort')
    return records


def export(folder, name, rows):
    with (folder/name).open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def tables(folder, stages, replay):
    traffic=[]
    costs=[]
    for v,res in stages.items():
        for k,c in res['settlement'].get('groups',{}).items():
            traffic.append(dict(version=v,policy=POLICY[v],scope=k,**c,
                           bid_bias=c['error']/c['evaluated'],bid_mae=c['absolute_error']/c['evaluated']))
        for key,group in res['comparisons'].items():
            for item in group['pairs']:
                costs.append(dict(version=v,policy=POLICY[v],contrast=key,request=item['request'],
                    before=item['before'],after=item['after'],same_route=item['same_route'],
                    layers=item['layers'],same_output=item['same_output'],**item['delta']))
    frozen=[]
    for v,o in replay.items():
        for c,t in o['summary'].items():
            for contrast,y in t.items():
                frozen.append(dict(version=v,meaning=POLICY[v],concurrency=c,
                                   before_mode=contrast[0],after_mode=contrast[1],
                                   faster=y['faster']['elapsed'],pairs=len(y['pairs']),**y['avg']))
    export(folder,'path-counts.csv',traffic)
    export(folder,'paired-stages.csv',costs)
    export(folder,'frozen-costs.csv',frozen)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--index',type=Path,default=INDEX)
    p.add_argument('--out',type=Path,default=HERE/'results')
    p.add_argument('--job',help='only recompute one indexed W-series job, without prior exports')
    args=p.parse_args()
    runs=json.loads(args.index.read_bytes())['runs']
    if args.job:
        result=summarize(runs[args.job])
        args.out.mkdir(parents=True,exist_ok=True)
        name=args.out/('single-'+Path(args.job).name+'.json')
        name.write_text(json.dumps(result,indent=1,allow_nan=False))
        print(name)
        return
    skew=Path(runs['skew/s22rnv34']['path']).parent
    gains=skew.parents[1]
    history=legacy(args.index.parent,gains)
    endpoint=clients(gains,runs)
    grid=matrix(runs,HERE.parent/'client-pairs.csv')
    stages,replay={},{}
    for n,tag in GROUPS.items():
        folder=skew/'m64-probe-20261222'/f'goal-{tag}{n}'
        run=runs[f'skew/s22rnv{n}']
        if n<35:
            stages[n]=summarize(run)
            crosscheck(n,stages[n],folder)
        else:
            replay[n]=extract(folder,n)
            verify_devices(run,n,replay[n])
    args.out.mkdir(parents=True,exist_ok=True)
    tables(args.out,stages,replay)
    files={'origin':history,'stages':stages,'clients':endpoint,'matrix':grid,'frozen':replay}
    for name,item in files.items():
        (args.out/(name+'.json')).write_text(json.dumps(item,ensure_ascii=False,indent=1,allow_nan=False))
    stats=Counter()
    for item in stages.values():
        for c in item['settlement'].get('groups',{}).values():
            stats.update(c)
    receipt=dict(index=str(args.index),sha256=sha(args.index),
                 old_files=len(history['receipts']),deployments=history['verified_package_entries'],
                 client_pairs=len(grid),forward_rows=sum(len(x['frames']) for x in stages.values()),
                 replay_contrasts=sum(len(g['pairs']) for v in replay.values()
                                      for pool in v['summary'].values() for g in pool.values()),
                 matched_R_S=replay[35]['same_action_card_layers'],
                 event_counts={k:stats[k] for k in ['windows','late','missing','evaluated','issued','ready',
                                                    'primary','actual','uplift','tie']})
    print(json.dumps(receipt,ensure_ascii=False))
    receipt['files']={k:sha(args.out/k) for k in [*(s+'.json' for s in files),
                      'paired-stages.csv','frozen-costs.csv','path-counts.csv']}
    (args.out/'checked.json').write_text(json.dumps(receipt,indent=2)+'\n')


if __name__=='__main__':
    main()
