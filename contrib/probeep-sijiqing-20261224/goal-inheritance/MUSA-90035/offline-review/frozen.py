"""Within-frame frozen MoE replay. S means a different intervention in group 36."""
import csv
from collections import Counter, defaultdict
from statistics import mean
from origin import require, sha

FIELDS = ('elapsed','pre','pre_dispatch','dispatch','ffn','combine','tail','gap')


def extract(folder, version):
    require(version in (35, 36), 'unmapped policy')
    sources = {}
    def read(name, cols):
        path = folder / f'{name}{version}.csv'
        sources[str(path)] = sha(path)
        data = {}
        with path.open(encoding='utf-8-sig',newline='') as f:
            for row in csv.DictReader(f):
                key = tuple(row[k] for k in ('c','frame','half',*cols))
                require(key not in data, 'duplicate replay key')
                data[key] = row
        return data
    runs = read('runs', ['mode'])
    layers = read('layers', ['mode','layer'])
    published = read('pairs', ['contrast'])
    cases = {k[:3] for k in runs}
    require(Counter(k[0] for k in cases)=={'1':4,'8':4,'32':4} and len(runs)==4*len(cases)
            and len(layers)==40*len(runs), 'incomplete replay')
    rows = defaultdict(list)
    shared = 0
    for key in sorted(cases):
        c,frame,half = key
        arms = {k:runs[(*key,k)] for k in 'ERCS'}
        require(len({a['tokens'] for a in arms.values()})==1, 'token mismatch')
        require({a['position'] for a in arms.values()}==set('0123' if half=='1' else '4567'), 'order')
        for mode, record in arms.items():
            mirror = runs[(c,frame,str(3-int(half)),mode)]
            require(int(record['position'])+int(mirror['position'])==7 and
                    record['tokens']==mirror['tokens'], 'not mirrored')
        for l in range(40):
            data = {mode:layers[(*key,mode,str(l))] for mode in arms}
            if version==35:
                require(all(data['R'][k]==data['S'][k] for k in
                            ('action','source','dest','recv','expert_rows','changed','elements','maxabs','err','sq')),
                        'not a same-action control')
                shared += 1
        for diff in ('ER','RS','SC' if version==35 else 'CS','RC','EC','ES'):
            before,after = (arms[k] for k in diff)
            delta = {k:float(after[k])-float(before[k]) for k in FIELDS}
            ref = published.pop((*key,diff))
            require(all(abs(delta[k]-float(ref[k]))<1e-6 for k in FIELDS), 'pair drift')
            rows[c,diff].append(dict(frame=frame,half=half,before=float(before['elapsed']),
                                     after=float(after['elapsed']),**delta))
    require(not published, 'unmatched replay records')
    script=folder/f'replay{version}.py'
    sources[str(script)]=sha(script)
    summary = {}
    for (c,diff), items in rows.items():
        summary.setdefault(c,{})[diff] = dict(
            avg={k:mean(i[k] for i in items) for k in (*FIELDS,'before','after')},
            faster={k:sum(i[k]<0 for i in items) for k in FIELDS},pairs=items)
    return dict(sources=sources, S='same live choice supplied in advance' if version==35
                else 'history veto', same_choice_layers=shared if version==35 else None, summary=summary)


def verify_devices(run, version, result):
    """Reject mismatched tables and compute the cost of moving the decision out of the interval."""
    from pathlib import Path
    import json
    root, = run['clients']
    ranks=[]
    for rank in range(8):
        k=f'{root}/q4clock-rank{rank}.jsonl'
        f=Path(run['path'])/'mirror'/k
        digest=sha(f)
        require(digest==run['manifest_files'][k]['hash'], 'replay manifest')
        result['sources'][str(f)]=digest
        meta={}
        with f.open() as stream:
            for line in stream:
                x=json.loads(line)
                if 'pair' not in x:
                    continue
                frame=x['shadow']['frame']
                require(frame not in meta and x['rank']==rank and x['world']==8 and len(x['pair']['frozen'])==40,
                        'unknown replay frame')
                meta[frame]=x
        ranks.append(meta)
    require(len(ranks[0])==6 and all(r.keys()==ranks[0].keys() for r in ranks), 'frame mismatch')
    chosen=Counter()
    checked=0
    controls=0
    data={}
    for frame in ranks[0]:
        records=[r[frame] for r in ranks]
        c=records[0]['arm'].split('_')[0][1:]
        require(all(r['arm']==records[0]['arm'] and r['layout_sha256']==records[0]['layout_sha256']
                    and len(r['pair']['runs'])==8 for r in records),'input mismatch')
        pair=records[0]['pair']
        for quote,real,forecast in zip(pair['quotes'],pair['oracle'],pair['predicted'],strict=True):
            if quote[0]>=4:
                both=real[0]>=0 and forecast[0]>=0
                same=real[:2]==forecast[:2]
                chosen.update(eligible=1,same=int(same),both=int(both),same_both=int(same and both))
        for i in range(8):
            parts=[r['pair']['runs'][i] for r in records]
            mode=parts[0]['mode']
            half=str(1+i//4)
            key=(c,str(frame),half,mode)
            require(key not in data and all(p['mode']==mode and len(p['layers'])==40 for p in parts),'bad mode')
            slow=max(parts,key=lambda x:x['total_ms'])
            summary=dict(zip(('pre','dispatch','ffn','combine','tail'),
                             map(sum,zip(*(a['ms'][1:] for a in slow['layers']),strict=True))))
            summary['elapsed']=slow['total_ms']
            data[key]=summary
            for rank,p in enumerate(parts):
                for l,rec in enumerate(p['layers']):
                    require(not rec['issued'] and not rec['slot_write'] and rec['logical_ok'] and
                            rec['input_ok'] and rec['restored'], 'not a frozen resident path')
                    checked+=1
                    if version==35 and mode=='S':
                        twin,=[run for run in records[rank]['pair']['runs'][i//4*4:i//4*4+4] if run['mode']=='R']
                        ref=twin['layers'][l]
                        require(all(rec[k]==ref[k] for k in ('action','native','counts','recv_rows','weight','error')),
                                'R and S differ beyond timing')
                        controls+=1
    for c,summaries in result['summary'].items():
        for diff,group in summaries.items():
            for p in group['pairs']:
                x,y=(data[c,p['frame'],p['half'],k] for k in diff)
                require(abs(x['elapsed']-p['before'])<1e-6 and abs(y['elapsed']-p['after'])<1e-6
                        and all(abs(y[k]-x[k]-p[k])<1e-6 for k in x),'replay export drift')
    result.update(checked_rank_layers=checked,same_action_card_layers=controls if version==35 else None,
                  choices=chosen)
