"""Cross-check physical expert counts against eight FFN receipts for each evaluated layer."""
import ast
from collections import Counter, defaultdict
from pathlib import Path
from origin import require, sha


def physical(tables, steps, run):
    root=Path(run['package_dir'])/'q4act.py'
    require(sha(root)==run['package']['q4act.py']['hash'], 'unknown transfer code')
    config=[node for node in ast.parse(root.read_text()).body if isinstance(node,ast.Assign)
            and any(getattr(t,'id',None)=='TRANSFER_MODES' for t in node.targets)]
    if not config:
        return {'status':'no TRANSFER_MODES; no physical contrast inferred'}
    modes=ast.literal_eval(config[0].value)
    scorer=root.with_name('rolling_cpu.cpp')
    require(sha(scorer)==run['package'][scorer.name]['hash'] and
            'const I score = peak[src] - *std::max_element(after.begin(),after.end()) - 1;' in scorer.read_text(),
            'unmapped score convention')
    require(len(tables)==8 and len(modes)==len(steps) and
            sorted(r['frame'] for r in steps.values())==list(range(len(modes))), 'unsupported cohort')
    def peak(rows):
        return max(sum((x+127)//128 for x in rows[j:j+35]) for j in range(0,280,35))
    groups=defaultdict(Counter)
    details=[]
    for step,count in steps.items():
        f=count['frame']
        mode=modes[f]
        if mode in ('base','seed'):
            continue
        records=[t[step] for t in tables]
        phase=count['arm']
        if phase.startswith('W'):
            require(phase.split('_',1)[1]==mode,'arm order')
            key='C1 '+mode
        else:
            require(phase.startswith('C32_'),'unknown concurrency')
            key='C32 '+mode
        require(all(x['rank']==rank and x['world']==8 and x['shadow']['frame']==f and
                    x['arm']==phase and x['layers']==len(x['whole_actions'])==len(x['ffn'])==40
                    for rank,x in enumerate(records)), 'incomplete devices')
        acc=groups[key]
        acc.update(frames=1)
        for l in range(40):
            actions=[x['whole_actions'][l] for x in records]
            a=actions[0]
            require(all(all(y[k]==a[k] for k in ('issued','ready','action','evaluated')) for y in actions),
                    'rank actions disagree')
            if l:
                after=sent=0
                tickets=set()
                for row,act in zip(records,actions):
                    take,ticket,*_=row['shadow']['calls'][l]
                    tickets.add(ticket)
                    start,end=row['shadow']['calls'][l-1][2:]
                    commit=row['whole_actions'][l-1]['pre_ns'][-1]
                    after+=int(commit<take)
                    require(start<=end and take<act['pre_ns'][0], 'ticket timestamps')
                    launch=act['sender_launch_ns']
                    if launch is not None:
                        require(take<=launch<act['pre_ns'][0] and ticket==2, 'launch order')
                        sent+=1
                require(len(tickets)==1 and tickets<={-1,1,2} and sent==int(a['issued']), 'ticket disagreement')
                acc.update(windows=1,late=int(after==8),late_cards=after,plans=int(tickets=={2}),
                           missing=int(tickets=={-1}),empty=int(tickets=={1}),sent=sent)
            if not a['evaluated']:
                require(not a['issued'] and a['action']=='original','unaccounted action')
                continue
            pick=records[0]['shadow']['picks'][l]
            ff=[v['ffn'][l] for v in records]
            require(all(y['shadow']['picks'][l]==pick for y in records) and
                    all(v['runner_returned'] and len(v['dispatch_expert_rows'])==35 and
                        v['block_size_m']==[128] for v in ff), 'layout or FFN changed')
            hist=list(map(sum,zip(*(act['local_hist'] for act in actions),strict=True)))
            require(len(hist)==282 and hist[-1]==0 and hist[:-1]==a['hist'],'histogram disagreement')
            old,moved=hist[:280],hist[280]
            _,src,dst,alt,*_=pick
            require(len({src,dst,alt})==3 and all(0<=i<280 for i in (src,dst,alt)),'slot index')
            new=old.copy()
            new[alt]+=old[dst]
            new[src]-=moved
            new[dst]=moved
            gain=peak(old)-peak(new)
            frm,to,resident,_,n=a['native']
            if a['action']=='native':
                expected=old.copy()
                expected[frm]-=n
                expected[to]+=n
            elif a['action']=='primary':
                require(a['issued'] and a['ready'],'weight not ready')
                expected=new
            else:
                require(a['action']=='original','unknown branch')
                expected=old
            actual=[v for item in ff for v in item['dispatch_expert_rows']]
            require(actual==expected and sum(actual)==sum(old) and min(actual)>=0, 'physical FFN mismatch')
            used=a['action']=='primary'
            require(used==bool(a['ready'] and moved and gain>=max(2,resident)), 'unknown tie-break')
            bid=pick[0]+1
            extra=max(0,gain-resident) if moved and gain>=2 else 0
            acc.update(error=bid-gain,absolute_error=abs(bid-gain),strict_candidate=int(extra>0),
                       ready_unused=int(a['ready'] and not used),filtered=int(not a['issued'] and mode=='split'))
            acc.update(evaluated=1,issued=int(a['issued']),ready=int(a['ready']),primary=int(used),
                       native=int(a['action']=='native'),uplift=int(used and extra>0),
                       tie=int(used and gain==resident),lower=int(used and gain<resident),
                       selected=moved if used else 0,actual=actual[dst] if used else 0,
                       possible=extra, realized=extra*used,unissued=extra*(not a['issued']),
                       unready=extra*(a['issued'] and not a['ready']))
            details.append(dict(scope=key,frame=f,layer=l,action=a['action'],issued=a['issued'],
                                ready=a['ready'],source=src,destination=dst,evacuate_to=alt,moved=moved,
                                actual_destination=actual[dst],gain=gain,resident=resident,extra=extra,bid=bid))
    return dict(status='8×35 M128',groups=groups,decisions=details)
