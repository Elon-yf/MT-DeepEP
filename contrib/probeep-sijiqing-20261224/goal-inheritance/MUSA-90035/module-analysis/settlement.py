"""Join the original 8-rank receipts to the decisions; never assume issued == used."""
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

ORDER = "q4-order-20261229.json"
WHOLE = "q4-whole-20261229.json"


def check(ok, *context):
    if not ok:
        raise ValueError(context)


def peak(a):
    return max(sum((v+127)//128 for v in a[i:i+35]) for i in range(0, 280, 35))


def analyze(audit, data):
    order = json.loads((audit/ORDER).read_bytes())
    whole = json.loads((audit/WHOLE).read_bytes())
    root = Path(whole["root"])
    paths = [root / "mirror/q4f6r-data" / f"q4clock-rank{i}.jsonl" for i in range(8)]
    ranks = []
    for i, path in enumerate(paths):
        body = path.read_bytes()
        check(hashlib.sha256(body).hexdigest() == order["files"][str(path)], path)
        rows = [json.loads(line) for line in body.splitlines()]
        check(len(rows) == 22 and all(x["rank"] == i and x["step"] == f+7 and x["world"] == 8
              and len(x["ffn"]) == len(x["whole_actions"]) == 40 for f,x in enumerate(rows)), i)
        ranks.append(rows)
    windows = {(x["frame"], x["target_layer"]):x for x in order["pairs"]}
    check(len(windows) == len(order["pairs"]) == 546, "adjacent pairs")
    scenes = defaultdict(Counter)
    eligible = {}
    for f, rec in enumerate(whole["records"]):
        if rec["mode"] in ("seed", "base"):
            continue
        scope = "C32" if rec["phase"].startswith("C32_") else "C1"
        for l in range(40):
            actions = [rank[f]["whole_actions"][l] for rank in ranks]
            if actions[0]["evaluated"]:
                eligible[f,l] = scope + " " + rec["mode"]
            if not l:
                continue
            saved = windows.pop((f,l))
            after = 0
            for i,rank in enumerate(ranks):
                row = rank[f]
                take, ticket, _, _ = row["shadow"]["calls"][l]
                start, end = row["shadow"]["calls"][l-1][2:]
                last = row["whole_actions"][l-1]["pre_ns"][-1]
                a = actions[i]
                event = [i,last,start,end,take,ticket,a["sender_launch_ns"],a["pre_ns"][0]]
                check(event in saved["rank_events"], "raw timing", f,l,i)
                after += int(last < take)
            s = scenes[scope]
            s.update(windows=1, after=int(after == 8), ranks_after=after,
                     current_evaluated=int(ranks[0][f]["whole_actions"][l-1]["evaluated"]),
                     next_evaluated=int(actions[0]["evaluated"]))
    check(not windows and len(eligible) == 401, "incomplete windows")
    counts, detail = defaultdict(Counter), []
    with (data/"decisions34.csv").open(encoding="utf-8-sig", newline="") as stream:
        for decision in csv.DictReader(stream):
            f,l = int(decision["frame"]),int(decision["layer_id"])
            key = eligible.pop((f,l))
            check(key == decision["scope"]+" "+decision["mode"], "mode", f,l)
            pick = ranks[0][f]["shadow"]["picks"][l]
            actions = [r[f]["whole_actions"][l] for r in ranks]
            action = decision["action"]
            ffns = [r[f]["ffn"][l] for r in ranks]
            check(all(a["evaluated"] and a["action"] == action and
                      r[f]["shadow"]["picks"][l] == pick and u["runner_returned"]
                      and len(u["dispatch_expert_rows"]) == 35 and u["block_size_m"] == [128]
                      for r,a,u in zip(ranks,actions,ffns)), "FFN path",f,l)
            hist = list(map(sum, zip(*(a["local_hist"] for a in actions), strict=True)))
            check(len(hist)==282 and hist[281]==0 and hist[:281]==actions[0]["hist"], "hist",f,l)
            old, moved = hist[:280],hist[280]
            _,src,dst,alt,_,_,_ = pick
            new = old.copy()
            new[alt] += old[dst]
            new[src] -= moved
            new[dst] = moved
            gain = peak(old)-peak(new)
            frm,to,resident,_,n = actions[0]["native"]
            check((moved,gain,resident) == tuple(int(decision[k]) for k in
                  ("would_move","new_gain","resident_gain")), "decision",f,l)
            actual = [v for u in ffns for v in u["dispatch_expert_rows"]]
            expected = old.copy()
            if action == "native":
                expected[frm] -= n
                expected[to] += n
            elif action == "primary":
                expected = new
            else:
                check(action == "original", f,l)
            check(actual == expected, "chosen slots vs FFN counts", f,l)
            used = action == "primary"
            extra = max(0, gain-resident) if gain >= 2 and moved else 0
            counts[key].update(evaluated=1, possible=extra, realized=int(used)*extra,
                               missed=int(not used)*extra, primary=int(used),
                               selected=moved if used else 0, actual=actual[dst] if used else 0)
            detail.append(dict(frame=f,layer=l,mode=key,action=action,src=src,dst=dst,
                               extra_if_ready=extra,extra_used=extra if used else 0,
                               selected_new_rows=moved if used else 0,
                               observed_new_rows=actual[dst] if used else 0))
    check(not eligible,"missing decision")

    files = ["audit/"+ORDER,"audit/"+WHOLE,"data/decisions34.csv",
             "data/witness34.py"] + ["raw/"+p.name for p in paths]
    total = sum(scenes.values(), Counter())
    check(total["after"] == total["windows"], "时序变化，请重审")
    competition = dict(
        id="competition", title="本层和下一层有没有共同选择", question="提前搬权重，是否等于两层已在竞争同一份通信资源？",
        finding=f'{total["after"]}/{total["windows"]}个窗口中，8卡都是先完成本层物理路由的主机决策，再取下一层方案。这个入口无法改变刚才的去向。',
        basis="每卡比较本层pre_ns末标记与下一层shadow.calls取票时间。q4act.py先执行route；q4clock.py到Combine入口才调用ahead_next。当前比较的是同层新槽与常驻副本。",
        action="增加一个更早可用的下一层候选，只和本层未提交的动作比较。已发的继续，预测未到不等。对照组也允许用空档预搬。",
        boundary="无法从这里算出跨层竞争值多少毫秒。主机先后不代表设备无重叠，也没有用权重发起代替Token预发送证据。",
        falsify="同一初态下记录两层候选、剩余资源、取舍与在途尾部；与本层优先方案算到相同终点。只有后续省时超过本层代价且结果等价，才有竞争净收益。",
        table=[["并发","相邻层窗口","8卡都在本层决定后取票","同卡记录"]] +
              [[k,v["windows"],v["after"],v["ranks_after"]] for k,v in sorted(scenes.items())],
        sources=files+["package/q4act.py","package/q4clock.py","design/report","design/paper"],
        metrics=dict(by_scope=scenes, totals=total))
    s,b = counts["C1 split"], counts["C32 split"]
    opportunity = dict(
        id="opportunity", title="已有候选还能多减多少负载", question="只改善发起和就绪，最多能补回多少计算块？",
        finding=f'筛选组在并发1兑现{ s["realized"]}/{s["possible"]}块，并发32兑现{b["realized"]}/{b["possible"]}块。未兑现的{b["missed"]}块来自筛选误拦。',
        basis="对每个已评估的候选，用8卡的改派前计数重建两种布局。新方案达2块门槛时，记它比常驻多降的非负块数；逐层累加。只有实际采用并核对FFN槽位才计入兑现。",
        action="并发1现有候选没有靠更早到达可追回的块数。优先降低选错与评估成本。并发32把误拦样本作为筛选规则的反例。",
        boundary="固定本次路由和候选，假定及时到达，不含新候选和时间成本。仅已有副本组按设计禁发。不能把块数换成时间或跨组相减。",
        falsify="若更广的候选集合出现新增机会，则重算边界；若同一批行数对不上，就撤销对应兑现值。",
        table=[["组别","候选","可多减/块","已多减/块","差额/块","选中新槽/行","FFN新槽/行"]]+
              [[k,*(v[j] for j in ("evaluated","possible","realized","missed","selected","actual"))]
               for k,v in sorted(counts.items())],
        sources=files, metrics=dict(by_group=counts, detail=detail))
    return [competition, opportunity]
