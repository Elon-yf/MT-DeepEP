"""Read-only reconstruction of s22rnv34's pre-send, transfer and Router decisions."""

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path


MIB = 1 << 20
PAYLOAD = 6 * MIB
FILES = ["audit/q4-whole-20261229.json", "audit/q4-choice-20261229.json",
         "data/decisions34.csv", "data/polls34.csv", "data/analyze34.py"]


def _check(ok, message):
    if not ok:
        raise ValueError(f"s22rnv34: {message}")


def _index(rows, *fields):
    result = {}
    for row in rows:
        key = tuple(int(row[name]) for name in fields)
        _check(key not in result, f"重复键 {fields}={key}")
        result[key] = row
    return result


def _csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return _index(csv.DictReader(f), "frame", "layer_id")


def _match(row, key, **expected):
    for field, value in expected.items():
        _check(row[field] == str(value), f"{key} {field}: {row[field]} != {value}")


def _reconcile(audit, data):
    whole, choices = [json.loads((audit / name.split("/")[1]).read_text(encoding="utf-8"))
                      for name in FILES[:2]]
    _check(whole["root"] == choices["root"] and Path(whole["root"]).name == "s22rnv34",
           "审计批次不符")
    frames = _index(whole["records"], "frame")
    _check(set(frames) == {(i,) for i in range(22)} and not whole["mismatches"], "帧或回执不完整")
    steps = _index(whole["records"], "step")
    choices_by_key = _index(choices["rows"], "step", "layer")
    dec, polls = _csv(data / "decisions34.csv"), _csv(data / "polls34.csv")
    _check(all((s,) in steps and 0 <= l < 40 for s, l in choices_by_key), "未知步或层")
    _check({(steps[s,]["frame"], l) for s, l in choices_by_key} == set(dec), "候选与决策键不一致")
    _check({k for k, r in dec.items() if r["issued"] == "True"} == set(polls), "发起与轮询键不一致")
    _check(Counter(x["reason"] for x in choices["rows"]) == choices["counts"], "候选原因总数不符")
    by_frame, groups = defaultdict(Counter), defaultdict(Counter)
    misses, late = [], []
    for key, r in sorted(dec.items()):
        frame, layer = key
        f = frames[frame,]
        scope, mode = ("C32" if f["phase"].startswith("C32_") else "C1"), f["mode"]
        _check(mode in ("car", "split", "local"), f"{key} 策略不符")
        x = choices_by_key[f["step"], layer]
        new, native, moved = x["realized_candidate_drop"], x["native_recorded_drop"], x["moved_candidate"]
        flag = int(r["flag"])
        _check(flag in (0, 1, 2) and moved > 0, f"{key} 标记或候选行数异常")
        skip = mode == "split" and flag == 2
        sent = mode != "local" and not skip
        ready = sent and polls[key]["late"] == "True"
        strict, tie = new >= 2 and new > native, new >= 2 and new == native
        used = ready and (strict or tie)
        action = "primary" if used else ("native" if native else "original")
        reason = ("no_issue" if not sent else "not_ready" if not ready else
                  "under_2" if new < 2 else "better_native" if native > new else "selected")
        _check((x["action"], x["reason"]) == (action, reason), f"{key} Router判定不符")
        _match(r, key, scope=scope, mode=mode, raw_bid=x["predicted_gain"] + 1,
               new_gain=new, resident_gain=native, would_move=moved, skipped=skip,
               issued=sent, ready=ready, consumed=used, action=action, strict_if_on_time=strict,
               tie_if_on_time=tie, used_resident=action == "native", bytes_avoided=PAYLOAD * skip,
               missed_extra128=(new - native if skip and strict else 0),
               saved_on_route128=new if used else native)
        c = groups[f"{scope} {mode}"]
        counts = dict(evaluated=1, issued=int(sent), ready=int(ready), **{action: 1})
        by_frame[frame].update(counts)
        c.update(counts)
        c.update(skipped=int(skip), skipped_strict=int(skip and strict), skipped_tie=int(skip and tie),
                 avoided_MiB=6 * skip, missed_blocks=(new - native if skip and strict else 0),
                 strict=int(used and strict), tie=int(used and tie), extra_blocks=(new - native if used else 0),
                 unused_MiB=6 * (sent and not used), flag1_issued=int(sent and flag == 1),
                 flag1_used=int(used and flag == 1), under_2=int(reason == "under_2"),
                 better_native=int(reason == "better_native"), not_ready=int(reason == "not_ready"),
                 no_issue=int(not sent))
        detail = dict(frame=frame, step=f["step"], layer=layer, candidate=new, resident=native)
        if skip and strict:
            misses.append(detail)
        if sent:
            p = polls[key]
            _check(p["early"] in ("True", "False") and (p["early"] == "False" or ready),
                   f"{key} 轮询次序不符")
            late_only = ready and p["early"] == "False"
            _match(p, key, scope=scope, mode=mode, ready=ready, late=ready, competitive=strict or tie,
                   used=used, would_move=moved, actually_installed_rows=moved if used else 0,
                   moved_bytes=PAYLOAD, late_only=late_only, action_changed=late_only and used)
            c.update(late_only=int(late_only), changed=int(late_only and used))
            if not ready:
                late.append(detail)
    total = Counter()
    for (frame,), f in frames.items():
        got = by_frame[frame]
        got["original"] += 40 - got["evaluated"]
        _check(got == Counter(f["stats"]), f"帧{frame}与整帧回执不符")
        total.update(got)
    _check(total == Counter(whole["counts"]) and total["primary"] == whole["weight_hash_verified"],
           "整批动作或权重核验数不符")
    _check(len(dec) == 401 and len(polls) == 262, "归档行数变化")
    return dict(sorted(groups.items())), misses, late


def analyze(audit: Path, data: Path) -> list[dict]:
    groups, misses, late = _reconcile(audit, data)
    totals = sum(groups.values(), Counter())
    net = groups["C1 car"]["issued"] - groups["C1 split"]["issued"]
    s, b = groups["C1 split"], groups["C32 split"]
    _check(len(misses) == len(late) == 1, "误拦或未就绪样本变化，需复核结论")
    m, l = misses[0], late[0]

    def table(labels, fields):
        return [["并发与策略", *labels]] + [[k, *(v[f] for f in fields)] for k, v in groups.items()]

    def metrics(fields, **extra):
        return dict(by_group={k: {f: v[f] for f in fields} for k, v in groups.items()},
                    totals={f: totals[f] for f in fields}, **extra)

    screen = dict(
        id="screen", title="发起前筛选：少发了多少，误拦了谁",
        question="用历史负载提前否决预搬，会放弃比常驻副本更好的方案吗？",
        finding=f"C1 Split在本组拦下{s['skipped']}次（{s['avoided_MiB']}MiB），其中{s['skipped_tie']}次打平、无严格误拦。"
                f"C32拦下{b['skipped']}次，帧{m['frame']}层号{m['layer']}误拦：新方案降{m['candidate']}块，常驻降{m['resident']}块。",
        basis=f"Car全发，Local只用常驻，Split在预测和前两次历史都判常驻更优时跳过。C1两组候选数不同，"
              f"Split对Car净少发{net}次（{net * 6}MiB），与本组跳过数分开算。",
        action="C32先把否决改为只记录，保留发起。按层记录历史与当前的胜负翻转，优先复核层号27。",
        boundary="误拦按同次真实路由、假设及时到达计算。C32每策略仅一帧，不能把16块折算成时延损失。",
        falsify="若独立C32输入上严格误拦消失，且配对耗时稳定下降，再考虑启用硬筛选。",
        sources=FILES + ["data/gate34.cpp"],
        table=table(["评估", "发起", "跳过", "误拦", "跳过中打平"],
                    ["evaluated", "issued", "skipped", "skipped_strict", "skipped_tie"]),
        metrics=metrics(["evaluated", "issued", "skipped", "skipped_strict", "skipped_tie",
                         "avoided_MiB", "missed_blocks"], missed=misses, c1_net_fewer=net))
    transfer = dict(
        id="transfer", title="预搬成效：权重到达后有没有用上",
        question="发起后未采用，是权重来晚了，还是候选没有胜出？",
        finding=f"{totals['issued']}次发起，{totals['ready']}次就绪，{totals['primary']}次采用。"
                f"未采用的{totals['issued'] - totals['primary']}次对应{totals['unused_MiB']}MiB。"
                f"唯一未就绪的是C32 Split层号{l['layer']}，即使赶上也以{l['candidate']}比{l['resident']}落后。",
        basis=f"按帧和层号逐条核对轮询、采用及安装行数。每次按6MiB计，第二次轮询新增就绪{totals['late_only']}次，"
              f"改变选择{totals['changed']}次。",
        action=f"预测偏向常驻、但两次历史未同时支持的标记1发起{totals['flag1_issued']}次，采用{totals['flag1_used']}次。"
               "先在独立输入上复核这组，比较暂缓发起与照常发起。",
        boundary="未采用量是本轮发起的权重载荷；不等于链路实测流量，更不能直接换算为可节省时间。",
        falsify="若更多样本中迟到者本可严格胜出，且提前就绪能缩短整帧耗时，再优先改搬运时序。",
        sources=FILES + ["data/gate34.cpp"],
        table=table(["发起", "就绪", "采用", "严格优", "未用MiB"],
                    ["issued", "ready", "primary", "strict", "unused_MiB"]),
        metrics=metrics(["issued", "ready", "primary", "strict", "tie", "unused_MiB", "late_only",
                         "changed", "flag1_issued", "flag1_used"], not_ready=late))
    router = dict(
        id="router", title="真实路由复核：打平也会采用",
        question="把真实路由代入后，预搬方案有多少次比常驻方案多减了计算块？",
        finding=f"{totals['primary']}次采用中，{totals['strict']}次严格优于常驻，{totals['tie']}次打平。"
                f"已就绪但未用的候选中，{totals['under_2']}次降幅不到2块，{totals['better_native']}次输给常驻。",
        basis="每张卡按35个槽分别将行数除以128向上取整再求和，取各卡最大值。峰值降幅至少2块且不低于常驻才采用就绪候选。表中后四列只统计就绪项。",
        action="对打平项单独比较优先常驻与优先预搬，观察安装、恢复和整帧耗时。路由后改选无法追回已发的权重。",
        boundary="按真实路由估计的是计算块峰值变化，不是实测算力或耗时。只统计评估过的候选，未发起和未就绪不参加胜负比较。",
        falsify="若打平时优先常驻未减少整帧耗时，或导致输出退化，就保留原有打平规则。",
        sources=FILES + ["data/witness34.py"],
        table=table(["就绪", "不足2块", "常驻更优", "打平", "严格优"],
                    ["ready", "under_2", "better_native", "tie", "strict"]),
        metrics=metrics(["evaluated", "no_issue", "not_ready", "ready", "under_2", "better_native",
                         "tie", "strict", "extra_blocks", "primary", "native", "original"]))
    return [screen, transfer, router]
