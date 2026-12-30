"""Offline ProbeEP assessment. All inputs are read-only; no GPU or service calls."""
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path('/home/elongao/.codex/reviews/prefill-live-20261201/predictor-competition/qwen-baseline-20261204/22-ep2-baseline-20261214/qwen4-replay-20261218/status-20261220T0811/q4-gains/f6ade2cf-adaptation/skew')
OUT = Path(__file__).resolve().parent
B = OUT.parent
JOBS = {"s22anv2":64, "s22anv12":128, "s21a100v4":64, "s22a100v12":128}
POPCOUNT = np.array([i.bit_count() for i in range(1,256)])


def jsonlines(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def minimum_blocks(rows, layout, tile):
    # Integer load model: one unit = at most tile rows of a logical expert.
    w = np.bincount(layout, weights=rows.ravel(), minlength=256).astype(int)
    w = (w + tile-1)//tile
    masks = np.zeros(256, int)
    np.bitwise_or.at(masks, layout, np.repeat(1 << np.arange(8),35)*(rows.ravel()>0))
    loads = np.bincount(masks, weights=w, minlength=256).astype(int)
    assert loads[0] == 0
    for size in (1,2,4,8,16,32,64,128):
        h = loads.reshape(-1,2,size)
        h[:,1] += h[:,0]
    capacity = (loads[1:] + POPCOUNT-1)//POPCOUNT
    return capacity.max(), (w.sum()+7)//8, capacity.argmax()+1


def frames(job, tile, traffic_rows):
    root = ROOT/job
    data = root/'mirror/q4f6a-data'
    layout = np.load(data/'layout.npz')['physical_to_logical_map'].astype(int)
    assert layout.shape == (40,280)
    clocks = []
    for rank in range(8):
        lines = jsonlines(data/f'q4clock-rank{rank}.jsonl')
        by_key = {(r['arm'],r['step']):r for r in lines if 'ffn' in r}
        assert len(by_key)==48 and all(r['rank']==rank for r in by_key.values())
        clocks.append(by_key)
    rows_out, layer_out = [], []
    peaks = traffic_rows.set_index(['source','mode']).peak
    p18 = 1-peaks['18','bounded']/peaks['18','original']
    p480 = 1-peaks['480','resident']/peaks['480','original']
    samples = json.loads((root/'measure.json').read_text())['samples']
    assert len(samples)==48
    for s in samples:
        pool, step, line = s['pool'],s['clock_step'],s['batch_line']
        q = [c[pool,step] for c in clocks]
        assert all(r['stages']==['dispatch_barrier','dispatch','expert_interval','combine_barrier','combine'] for r in q)
        times = np.array([r['times_ms'] for r in q])
        assert times.shape==(8,40,5)
        m = np.array([r['moe_inclusive_ms'] for r in q]).sum(axis=1)
        d, c = times[:,:,1].sum(axis=1), times[:,:,4].sum(axis=1)
        dc = d+c
        def save(amount):
            return m.max()-(m-amount).max()
        rows_out.append(dict(pool=pool,step=step,line=line,tokens=s['tokens'],M=m.max(),
                       noD=save(d),noC=save(c),noU=save(dc),halfU=save(dc/2),
                       barrier=times[:,:,[0,3]].sum()/8,
                       slow=m.argmax(),new_slow=(m-dc).argmax()))
        # Sensitivity only: impose a common fractional *time* change on all ranks.
        if '100' in job:
            rows_out[-1].update(two=save(dc*4/7),four=save(dc*6/7))
        else:
            rows_out[-1].update(peak18=save(dc*p18),peak480=save(dc*p480))
        for i in range(40):
            ff = [r['ffn'][i] for r in q]
            assert all(set(f['block_size_m'])=={tile} and f['runner_returned'] for f in ff)
            n = np.array([f['dispatch_expert_rows'] for f in ff],dtype=int)
            assert n.shape==(8,35) and n.sum()==8*s['tokens']
            if '100' in job:
                assert set(layout[i][n.ravel()>0])==set(range(8))
                assert np.all((n>0).sum(axis=1)==1) and np.all(n.sum(axis=1)==s['tokens'])
                assert np.all((layout[i].reshape(8,35)<8).sum(axis=1)==1)
            blocks = ((n+tile-1)//tile).sum(axis=1)
            fixed, relaxed, subset = minimum_blocks(n,layout[i],tile)
            y = times[:,i,2]
            x0, y0 = blocks-blocks.mean(), y-y.mean()
            layer_out.append(dict(pool=pool,step=step,line=line,layer=i,tokens=s['tokens'],
                     peak=blocks.max(),fixed=fixed,relaxed=relaxed,subset=subset,
                     peak_rank_agrees=int(blocks[y.argmax()]==blocks.max()),
                     gap=y.max()-y.mean(),xx=x0@x0,xy=x0@y0,yy=y0@y0,
                     rows_largest=n.max(),remote_lower_bound=sum(f['recv_rows'] for f in ff)-s['tokens']))
    layers = pd.DataFrame(layer_out)
    old = pd.read_csv(B/'reach-layers.csv')
    old = old[old.job==job].rename(columns={'server_line':'line','clock_step':'step'})
    keys = ['pool','line','step','layer']
    checked = layers.merge(old, on=keys, validate='1:1')
    assert len(checked)==1920
    for name in ('peak','fixed','relaxed','tokens'):
        assert (checked[name+'_x']==checked[name+'_y']).all(), (job,name)
    if '100' not in job:
        # Leave an entire workload pool out, not individual ranks within a layer.
        def rest(col):
            return layers[col].sum()-layers.groupby('pool')[col].transform('sum')
        beta = rest('xy')/rest('xx')
        layers['slope_us'] = beta*1000
        layers['resid_sq'] = layers.yy-2*beta*layers.xy+beta**2*layers.xx
        layers['resident_ms'] = beta*(layers.peak-layers.fixed)
        layers['free_ms'] = beta*(layers.peak-layers.relaxed)
    return pd.DataFrame(rows_out),layers


def project(job, fr, layers):
    # Reuse the original validated pool/line matching and three exposure counts.
    steps = pd.read_csv(B/'reach-steps.csv')
    st = steps[steps.job==job].copy()
    assert len(st)==270 and st.measured.sum()==48
    terms = ['gap'] + (['resident_ms','free_ms'] if '100' not in job else [])
    fr = fr.join(layers.groupby('line')[terms].sum(),on='line')
    series = ['noD','noC','noU','halfU','M','barrier']+terms
    if '100' in job:
        series += ['two','four']
    else:
        series += ['peak18','peak480']
    merged = st[['pool','c','line','tokens','measured','batch','queue','full']].merge(
            fr[['pool','line','tokens']+series],on=['pool','line','tokens'],how='left',validate='1:1')
    assert (merged.M.notna()==merged.measured.astype(bool)).all()
    for name in series:
        ratios = fr.groupby('pool')[name].sum()/fr.groupby('pool').tokens.sum()
        merged[name] = merged[name].fillna(merged.pool.map(ratios)*merged.tokens)
        assert merged[name].notna().all()
    for key in ('M','noU','halfU','noD','noC'):
        np.testing.assert_allclose(merged[key],st[key],rtol=1e-6,atol=1e-5)
    clients = [r for r in jsonlines(ROOT/job/'mirror/q4f6a-data/client.jsonl')
               if r.get('phase','').startswith('C')]
    assert len(clients)==len({(r['phase'],r['id'],r['body_sha256'],r['prompt_sha256']) for r in clients})==512
    targets = pd.read_csv(B/'reach-targets.csv')
    totals = []
    for c in ('1','8','32','all'):
        group = merged if c=='all' else merged[merged.c==int(c)]
        tt = np.array([r['ttft_ms'] for r in clients if c=='all' or r['phase'].startswith('C'+c+'_')])
        control = targets[(targets.job==job)&(targets.c==c)].iloc[0]
        assert len(tt)==control.requests and abs(tt.mean()-control.reference_off_ms)<0.0001
        for scope in ('batch','queue','full'):
            wt = group[scope]/len(tt)
            result = {name:wt@group[name] for name in series}
            # Same nearest-rank convention as the archived client-pairs.csv.
            result.update(job=job,c=c,scenario=scope,n=len(tt),ttft_ms=tt.mean(),
                          p50=np.sort(tt)[int(np.ceil(len(tt)*.5))-1],
                          p95=np.sort(tt)[int(np.ceil(len(tt)*.95))-1],cost_per_ms=wt.sum(),
                          sampled_only=wt@(group.noU*group.measured),
                          need_original=control.net_required_ms, need_own=tt.mean()/10)
            for name in ('halfU','noU','resident_ms','free_ms','two','four','peak18','peak480'):
                if name in result:
                    result[name+'_net1_pct'] = 100*(wt.sum()-result[name])/tt.mean()
            totals.append(result)
    return totals,merged


def traffic():
    raw = ROOT/'m64-probe-20261222/goal-theory-dec23/traffic_oracle.json'
    rows = json.loads(raw.read_text())['rows']
    assert len(rows)==18
    result=[]
    for mode in ('original','bounded','oracle'):
        rec = pd.DataFrame([r['modes'][mode] for r in rows])
        n = sum(r['tokens'] for r in rows)
        result.append(dict(source='18',mode=mode,tokens=n,remote=rec.remote_rows.sum(),
                   C=rec.remote_rows.sum()/n,I=rec.ffn_peak.sum()/n,blocks=rec.peak128.sum(),
                   peak=np.maximum(rec.send_remote_peak, rec.recv_remote_peak).sum()))
    r = pd.read_csv(B/'resident.csv')
    assert len(r)==480
    for start in (3,7):
        result.append(dict(source='480',mode='original' if start==3 else 'resident',
                      remote=r.iloc[:,start].sum(),peak=np.maximum(r.iloc[:,start+1],r.iloc[:,start+2]).sum()))
    return pd.DataFrame(result)


def main():
    totals, details, loads, inputs, stats = [], [], [], [], []
    traffic_rows = traffic()
    for job, tile in JOBS.items():
        fr, l = frames(job,tile,traffic_rows)
        results,st = project(job,fr,l)
        totals.extend(results)
        details.append(fr.assign(job=job))
        loads.append(l.assign(job=job))
        inputs.append(st.assign(job=job))
        row = dict(job=job,frames=len(fr),layers=len(l),peak=l.peak.sum(),fixed=l.fixed.sum(),
                   relaxed=l.relaxed.sum(),improved=(l.fixed<l.peak).sum(),match=l.peak_rank_agrees.sum(),
                   gap=l.gap.sum()/48,barrier=fr.barrier.mean(),slot=l.rows_largest.sum(),
                   remote_lower_bound=l.remote_lower_bound.sum(),
                   reranked=(fr.slow!=fr.new_slow).sum())
        if '100' not in job:
            row.update(low=l.slope_us.min(),high=l.slope_us.max(),r2=1-l.resid_sq.sum()/l.yy.sum(),
                       fixed_ms=l.resident_ms.sum()/48,free_ms=l.free_ms.sum()/48)
        stats.append(row)
    for key,df in [('jobs',pd.DataFrame(stats)),('traffic',traffic_rows),('projection',pd.DataFrame(totals)),
                   ('frames',pd.concat(details)),('layers',pd.concat(loads)),('steps',pd.concat(inputs))]:
        df.to_csv(OUT/f'{key}.csv',encoding='utf-8-sig',index=False,float_format='%.9f')
    print(pd.DataFrame(stats).to_string(index=False))
    print(traffic_rows.to_string(index=False))


if __name__=='__main__':
    main()
