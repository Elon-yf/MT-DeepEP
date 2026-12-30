"""Decision-time availability and forecast quality use different denominators."""
import csv
import json
from collections import Counter, defaultdict
from statistics import mean

WHOLE = "q4-whole-20261229.json"
ORDER = "q4-order-20261229.json"
CHOICE = "q4-choice-20261229.json"


def require(condition, msg):
    if not condition:
        raise ValueError(msg)


def availability(audit, frames):
    log = json.loads((audit / ORDER).read_text())
    require(log["schema"] == ["rank", "current_route_last_marker_ns",
            "current_count_offer_start_ns", "current_count_offer_end_ns",
            "take_for_next_ns", "ticket_status", "next_sender_launch_ns",
            "next_route_entry_ns"], "unexpected event schema")
    pending = {(f, l) for f in frames for l in range(1, 40)}
    groups = defaultdict(Counter)
    totals = Counter()
    per_window = []
    for p in log["pairs"]:
        f, l = p["frame"], p["target_layer"]
        require((f, l) in pending and p["source_layer"] == l - 1, f"bad pair: {f}/{l}")
        pending.remove((f, l))
        require((p["step"], p["mode"]) == (frames[f]["step"], frames[f]["phase"]),
                "frame mismatch")
        ev = p["rank_events"]
        require(sorted(r[0] for r in ev) == list(range(8)), "missing or duplicate rank")
        tickets = {r[5] for r in ev}
        require(len(tickets) == 1 and tickets <= {1, 2}, "unexpected or inconsistent ticket")
        launches = 0
        for rank, route, offer, end, take, status, launch, entry in ev:
            require(route < offer <= end < take < entry, f"check order: {f}/{l}/{rank}")
            if launch is not None:
                require(take <= launch < entry and status == 2, "unexpected launch")
                launches += 1
        require(launches == int(p["issued"]), "sender vs issued")
        counts = Counter(windows=1, plans=int(tickets == {2}), no_plan=int(tickets == {1}),
                         sent=launches, positions=len(ev))
        scope = "C32" if p["mode"].startswith("C32_") else "C1"
        groups[scope].update(counts)
        totals.update(counts)
        per_window.append(dict(frame=f, target=l, ticket=ev[0][5], sent=launches))
    require(not pending and totals["positions"] == log["checks"]["per_rank_pairs"]
            and totals["sent"] == log["launches"]["later"]
            and totals["sent"] + log["launches"]["layer0"] ==
            sum(f["stats"]["issued"] for f in frames.values()), "incomplete timing series")
    return dict(
        id="prediction", title="预测何时可用", question="本层统计能改变哪一层的决策？",
        finding=f'{totals["windows"]}个相邻层窗口中，{totals["plans"]}个有候选，'
                f'{totals["no_plan"]}个已算完但无候选。{totals["sent"]}次预搬均在下一层路由入口前发起。',
        basis=f'{totals["positions"]}条同卡记录逐条满足：本层路由末标记→发布本层计数→取下一层方案→下一层路由入口。'
              'online.cpp中票值1＝无方案，2＝有方案。只在同一卡上比时间，8卡合为一个窗口。',
        action="现有提前量可用于下一层。要让下一层方案与本层争资源，先找本层决策前可用的历史状态，不能等本层分发后才发布计数。",
        boundary="不含首层。发起指主机提交前标记，不代表设备已传完。有候选不代表达到发送门槛。",
        falsify="若能在本层决定发出前取到独立下一层候选，并记录双方对同一资源的取舍，才计为跨层竞争。",
        sources=["audit/"+ORDER, "audit/"+WHOLE, "package/online.cpp", "package/q4clock.py",
                 "package/q4shadow.py", "package/image_dispatch.py"],
        table=[["并发", "窗口", "有候选", "无候选", "发起预搬"]] +
              [[s, g["windows"], g["plans"], g["no_plan"], g["sent"]]
               for s, g in sorted(groups.items())],
        metrics=dict(totals=totals, groups=groups, by_window=per_window))


def forecast(audit, data, frames):
    raw = json.loads((audit / CHOICE).read_text())["rows"]
    lookup = {(b["step"], b["layer"]): b for b in raw}
    require(len(lookup) == len(raw), "duplicate forecast")
    groups = defaultdict(list)
    with (data / "decisions34.csv").open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            f, l = int(row["frame"]), int(row["layer_id"])
            frame = frames[f]
            scope = "C32" if frame["phase"].startswith("C32_") else "C1"
            require(scope == row["scope"] and frame["mode"] == row["mode"], "bad cohort")
            item = lookup.pop((frame["step"], l))
            bid, new, old = (int(row[k]) for k in ("raw_bid", "new_gain", "resident_gain"))
            require((bid, new, old) == (item["predicted_gain"] + 1, item["realized_candidate_drop"],
                    item["native_recorded_drop"]), f"bid mismatch {f}/{l}")
            groups[scope].append(dict(frame=f, layer=l, forecast=bid, observed=new, resident=old,
                                      error=bid-new, strict=new >= 2 and new > old))
    require(not lookup and sum(map(len, groups.values())) ==
            sum(v["stats"]["evaluated"] for v in frames.values()), "incomplete forecast data")
    table = [["并发", "候选", "预估降块均值", "真实路由降块均值", "平均高估", "平均绝对误差", "达标且胜常驻"]]
    summary = {}
    for scope, rows in sorted(groups.items()):
        stats = dict(n=len(rows), forecast=mean(x["forecast"] for x in rows),
                     observed=mean(x["observed"] for x in rows), bias=mean(x["error"] for x in rows),
                     mae=mean(abs(x["error"]) for x in rows), strict=sum(x["strict"] for x in rows))
        summary[scope] = stats
        table.append([scope, len(rows), *(f"{stats[k]:.2f}" for k in ("forecast","observed","bias","mae")),
                      stats["strict"]])
    return dict(
        id="accuracy", title="预测的收益能否兑现", question="预估能少算多少块？用真实路由重算，还能胜过已有副本吗？",
        finding="；".join(f'{k}平均高估{v["bias"]:.2f}块，{v["strict"]}/{v["n"]}个候选达标且严格胜过常驻'
                         for k, v in summary.items()) + "。",
        basis="rolling_cpu.cpp先扣1块再报分，比较前还原为raw_bid。逐帧逐层减去真实路由下同一候选的降块数。"
              "每卡各槽行数分别除以128向上取整再求和，最忙卡的块数下降≥2且超过已有方案才算严格胜出。",
        action="把发起前的目标从预测新副本能减多少块，改为预估比最佳已有副本还能多减多少块。将误发和错过的严格胜出分别计数。",
        boundary="只含进入评估的候选，包含未发起的假设选择。筛选会影响误差；不能推到所有层，也不是逻辑Top8准确率或耗时。",
        falsify="若按独立请求留出后，比较相对收益没有减少误发，或漏掉更多有价值的候选，不能据此替换现有规则。",
        sources=["audit/"+CHOICE, "audit/"+WHOLE, "data/decisions34.csv", "package/rolling_cpu.cpp",
                 "package/pair_device.py"], table=table, metrics=dict(by_scope=summary, rows=groups))


def analyze(audit, data):
    records = json.loads((audit / WHOLE).read_text())["records"]
    frames = {v["frame"]: v for v in records if v["mode"] in {"car", "split", "local"}}
    require(len(frames) == 14 and len(records) == len({v["frame"] for v in records}) == 22,
            "not the complete 34 diagnostic")
    return [availability(audit, frames), forecast(audit, data, frames)]
