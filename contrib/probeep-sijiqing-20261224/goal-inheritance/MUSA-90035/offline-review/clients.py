"""Keep each client job separate. A request is joinable only if its actual input agrees."""
import json
import math
from collections import Counter
from pathlib import Path
from statistics import mean
from origin import sha, require

POOLS = {'C1':64,'C8':192,'C32':256}


def parse(path, digest):
    require(sha(path)==digest,'unverified client: '+str(path))
    data = {}
    with Path(path).open() as file:
        for line in file:
            r=json.loads(line)
            pool=r.get('phase','').split('_')[0]
            if pool not in POOLS:
                continue
            key=tuple(r[k] for k in ('phase','id','body_sha256','prompt_sha256','answer','prompt_tokens'))
            require(key not in data and r['body_sha256'] and r['prompt_sha256'], 'duplicate or unnamed request')
            require(0 < r['ttft_ms'] <= r['e2e_ms'] and math.isfinite(r['e2e_ms']), 'invalid duration')
            data[key]=dict(pool=pool,ttft=r['ttft_ms'],e2e=r['e2e_ms'],output=r['output'],
                           match=str(r['answer'])==r['output'].strip(),generated=r['completion_tokens'])
    require(Counter(x['pool'] for x in data.values())==POOLS and
            len({k[:2] for k in data})==sum(POOLS.values()),'wrong request mix')
    return data


def compare(files, target=None, labeled=True):
    arms={name:parse(path,digest) for name,(path,digest) in files.items()}
    first=next(iter(arms.values()))
    require(all(x.keys()==first.keys() for x in arms.values()),'different body, ID, label or length')
    out={}
    for pool in ['all',*POOLS]:
        keys=[k for k,r in first.items() if pool=='all' or r['pool']==pool]
        summary={}
        for name,data in arms.items():
            summary[name]=dict(ttft=mean(data[k]['ttft'] for k in keys),
                               e2e=mean(data[k]['e2e'] for k in keys),
                               correct=sum(data[k]['match'] for k in keys) if labeled else None,
                               generated=sum(data[k]['generated'] for k in keys))
        contrasts={}
        for i,left in enumerate(arms):
            for right in list(arms)[i+1:]:
                x,y=arms[left],arms[right]
                delta=mean(y[k]['ttft']-x[k]['ttft'] for k in keys)
                contrasts[left+' -> '+right]=dict(delta_ms=delta,percent=100*delta/summary[left]['ttft'],
                       output_changes=sum(x[k]['output']!=y[k]['output'] for k in keys),
                       lost=sum(x[k]['match'] and not y[k]['match'] for k in keys) if labeled else None,
                       gained=sum(y[k]['match'] and not x[k]['match'] for k in keys) if labeled else None)
        out[pool]=dict(n=len(keys),input_tokens=sum(k[5] for k in keys),means=summary,deltas=contrasts)
    result=dict(inputs=files,pools=out)
    if target is not None:
        ref,tuned,enabled=(x['ttft'] for x in out['all']['means'].values())
        required=ref*target
        c32=out['C32']
        c32_tuned=list(c32['means'].values())[1]['ttft']
        only32=required*out['all']['n']/c32['n']
        result['necessary']=dict(reference_drop_ms=required,threshold_ms=ref-required,
            increment_ms=enabled-tuned, share_of_tuned=required/tuned,
            if_only_C32_ms=only32, if_only_C32_fraction=only32/c32_tuned,
            if_net_reduction_requires_share={str(k):required/(k*tuned) for k in (1,.5,.25)})
    return result


def clients(gains, runs):
    series={}
    for n in ('g17','g18'):
        meta=json.loads((gains/n/'paired.json').read_text())['arms']
        series[n]=compare({k:[meta[k]['detail_path'],meta[k]['detail_sha256']] for k in ('A','D')})
    paths={}
    for short in ('anv2','anv12','rnv12'):
        c,=runs['skew/s22'+short]['clients'].values()
        paths[short]=[c['file'],c['sha256']]
    series['f6ade2cf']=compare(paths, .1)
    return series
