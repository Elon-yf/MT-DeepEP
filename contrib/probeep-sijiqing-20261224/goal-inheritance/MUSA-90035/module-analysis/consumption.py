"""R34 offline evidence: physical FFN consumption and paired output controls."""

from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import combinations
from pathlib import Path


WHOLE = "q4-whole-20261229.json"
MODES = ("seed seed base car split local local split car base "
         "base local split car car split local base seed seed car split").split()
FIXED = {32002: range(2, 10), 32003: range(10, 18)}
ACTIONS = ("original", "native", "primary")


def _check(ok: bool, where: object) -> None:
    if not ok:
        raise ValueError(f"s22rnv34数据不全或记录冲突：{where}")


def _rows(path: Path):
    with path.open(encoding="utf-8-sig", newline="") as fp:
        yield from csv.DictReader(fp)


def _consumption(whole: dict, within: dict, data: Path) -> dict:
    records = whole["records"]
    _check(len(records) == len(within["frames"]) == 22, "帧数")
    _check(whole["receipts"] == within["audited_rank_layers"] == 22 * 40 * 8
           and whole["mismatches"] == [], "收发与FFN回执")
    details = {}
    by_frame = defaultdict(Counter)
    groups = defaultdict(Counter)
    late = []
    for row in _rows(data / "decisions34.csv"):
        f, layer = int(row["frame"]), int(row["layer_id"])
        scope, mode, action = row["scope"], row["mode"], row["action"]
        _check(0 <= f < 22 and 0 <= layer < 40 and (f, layer) not in details, (f, layer))
        _check(mode == MODES[f] and scope == ("C1" if f < 18 else "C32")
               and action in ACTIONS, (scope, mode, action))
        details[f, layer] = action
        issued, ready, consumed = (row[k] == "True" for k in ("issued", "ready", "consumed"))
        new, native = int(row["new_gain"]), int(row["resident_gain"])
        eligible = int(row["would_move"]) > 0 and new >= max(2, native)
        _check((not ready or issued) and consumed == (action == "primary") == (ready and eligible),
               ("新槽采用条件", f, layer))
        if issued and not ready:
            late.append(dict(frame=f, layer=layer, new=new, native=native, eligible=eligible))
        counts = Counter(evaluated=1, issued=int(issued), ready=int(ready), **{action: 1})
        by_frame[f].update(counts)
        counts.update(strict=int(consumed and new > native), tie=int(consumed and new == native),
                      ready_unused=int(ready and not consumed))
        groups[f"{scope} {mode}"].update(counts)

    totals = Counter()
    for f, (rec, forward) in enumerate(zip(records, within["frames"])):
        _check(rec["frame"] == forward["frame"] == f and rec["step"] == f + 7
               and rec["mode"] == forward["mode"] == MODES[f], ("帧", f))
        counts = by_frame[f]
        counts["original"] += 40 - counts["evaluated"]
        _check(dict(+counts) == {k: v for k, v in rec["stats"].items() if v}
               and {k: counts[k] for k in ACTIONS if counts[k]} == forward["actions"],
               ("动作", f))
        first = next((l for l in range(40) if details.get((f, l), "original") != "original"), None)
        _check(first == forward["first_reroute"], ("改派起点", f))
        n = counts["primary"]
        _check(n == rec["saved_restored"] and rec["flags"] == ({"[1, 1, -1, -1]": n} if n else {}),
               ("保存恢复", f))
        totals.update(counts)
    _check(dict(totals) == whole["counts"] and totals["primary"] == whole["weight_hash_verified"],
           "累计动作及权重")
    all_decisions = sum(groups.values(), Counter())
    strict, tie = all_decisions["strict"], all_decisions["tie"]
    table = [["并发与模式", "发起", "就绪", "用新槽", "严格占优", "持平"]]
    keys = ("issued", "ready", "primary", "strict", "tie")
    for name, counts in [*sorted(groups.items()), ("合计", all_decisions)]:
        table.append([name, *(counts[k] for k in keys)])
    _check(len(late) == 1 and not late[0]["eligible"], "未就绪样本")
    miss = late[0]
    return dict(
        id="consumption", title="预搬的权重有多少真正进入专家计算",
        question="权重发出后，专家计算用了新槽位、已有副本，还是原来的位置？",
        finding=f"{totals['issued']}次发起中{totals['ready']}次就绪，实际用新槽{totals['primary']}次。"
                f"按每128行分块的最忙卡负载比较，只有{strict}次比常驻方案更好，{tie}次持平。",
        basis=f"22帧×40层×8卡共{whole['receipts']}份收发及专家计算回执。按帧和层计，"
              f"新槽{totals['primary']}次均有权重与恢复记录，另用常驻副本{totals['native']}次、"
              f"保持原位{totals['original']}次。表中只列有候选评估的模式。",
        action=f"先检查{all_decisions['ready_unused']}次就绪却未采用的预搬。唯一未就绪在C32帧"
               f"{miss['frame']}第{miss['layer']}层，新槽只能减少{miss['new']}块，常驻可减少"
               f"{miss['native']}块，按时到达也不会获选。",
        boundary="回执核对发送与接收签名、行数和槽位分布。分块数是负载指标，不能证明提速或跨次输出等价。",
        falsify="任一层的实际槽位行数、权重或恢复记录与所选动作冲突，就不能计作已核实消费。",
        sources=["audit/" + WHOLE, "data/decisions34.csv", "data/quality34.json",
                 "data/witness34.py", "data/analyze34.py"],
        table=table, metrics=dict(**totals, receipts=whole["receipts"], strict=strict, tie=tie,
                                  ready_unused=all_decisions["ready_unused"], late=late,
                                  by_scope_mode=dict(groups)),
    )


def _quality(q: dict, data: Path) -> dict:
    path = data / "quality34.csv"
    _check(sha256(path.read_bytes()).hexdigest() == q["csv_sha256"], "逐层表摘要")
    frames = q["within_forward"]["frames"]
    answers = q["answers"]
    fixed = {v["frame"]: v for v in answers["requests"] if v["frame"] in range(2, 18)}
    c32 = [v for v in answers["requests"] if v["phase"] == "C32_32048"]
    _check(len(answers["requests"]) == 84 and len(fixed) == 16 and len(c32) == 64
           and {v["request"] for v in c32} == set(range(32048, 32112))
           and all(v["mode"] is None and v["frame"] is None for v in c32), "请求覆盖")
    expected = {(qid, a, b) for qid, fs in FIXED.items() for a, b in combinations(fs, 2)}
    rows = defaultdict(dict)
    for row in _rows(path):
        a, b, layer = (int(row[k]) for k in ("baseline", "frame", "layer"))
        key = (int(row["request"]), min(a, b), max(a, b))
        _check(key in expected and layer in range(40) and layer not in rows[key], (key, layer))
        rows[key][layer] = row
    pairs = q["across_forwards"]["pairs"]
    stats = defaultdict(Counter)
    divergent = []
    for p in pairs:
        a, b = p["baseline"], p["frame"]
        key = (p["request"], min(a, b), max(a, b))
        _check(key in expected and len(rows[key]) == 40, key)
        expected.remove(key)
        _check(fixed[a]["request"] == fixed[b]["request"] == key[0]
               and p["same_mode"] == (MODES[a] == MODES[b]), ("配对", key))
        group = "同模式" if p["same_mode"] else "跨模式"
        s = stats[f"{key[0]} {group}"]
        s["pairs"] += 1
        s["same_output"] += int(p["same_output"])
        if not p["same_output"]:
            divergent.append([a, b])
        first_action = min((frames[f]["first_reroute"] for f in (a, b)
                            if frames[f]["first_reroute"] is not None), default=40)
        for l, r in rows[key].items():
            _check(all(r[k] == str(p[k]) for k in ("baseline", "frame", "same_output", "same_mode",
                                                    "reference_mode", "mode")), (key, l))
        for field in ("logical", "gates"):
            diff = [l for l, r in rows[key].items() if r[field + "_equal"] == "False"]
            first = min(diff, default=None)
            _check(first == p[field]["first_layer"] and 40 - len(diff) == p[field]["matched_layers"],
                   (key, field))
            _check(first in (0, 1) and first < first_action, ("改派前差异", key, field))
            s[f"{field}_L{first}"] += 1
    _check(not expected and len(rows) == len(pairs) == 56, "C1配对覆盖")
    wrong = [f for f, v in fixed.items() if not v["correct"]]
    _check(wrong == [16] and divergent and all(16 in ab for ab in divergent), "错答关联")
    table = [["C1输入与配对", "对数", "Top8首差层0/1", "门控首差层0/1", "原文相同"]]
    for name, s in sorted(stats.items()):
        table.append([name, s["pairs"], f"{s['logical_L0']}/{s['logical_L1']}",
                      f"{s['gates_L0']}/{s['gates_L1']}", s["same_output"]])
    batch = answers["c32"]
    _check(batch["correct"] == sum(v["correct"] for v in c32)
           and batch["changed"] == [v["request"] for v in c32 if not v["same_output_as_A24"]]
           and batch["lost"] == [v["request"] for v in c32 if v["A24_correct"] and not v["correct"]]
           and batch["recovered"] == [v["request"] for v in c32 if v["correct"] and not v["A24_correct"]],
           "C32与A24的逐请求对照")
    return dict(
        id="quality", title="同一次改写正确，跨次答案是否也相同",
        question="固定输入重复运行时，逻辑Top8专家、门控权重和最终输出从哪里开始不同？",
        finding="C1同模式8对、跨模式48对的Top8与门控签名都在第0或1层出现差异。"
                f"两对基线重复也有差异。16次答对15次，{len(divergent)}对原文不同都涉及"
                "请求32003在W16_local的一次错答。",
        basis="同次前向核验了逻辑专家映射与门控字节。跨次对两条输入各跑四种模式、每种两次，"
              "逐层比较8卡改写前的有序签名。表中斜线两侧分别为首差在第0层、第1层的对数。",
        action="先定位改派前的重复波动。C1实际改派最早在第2或3层，不能用后续的槽位选择解释首差。",
        boundary=f"C32答对{batch['correct']}/64，较A24有{len(batch['changed'])}条原文变化，"
                 f"由对变错{len(batch['lost'])}条、由错变对{len(batch['recovered'])}条。"
                 "请求未绑定模式，不能归因。C1配对共享样本，签名差异也不是逐词错误率。",
        falsify="若固定改派前输入后基线能稳定复现，而某模式只在改派后出现差异，再检查该模式的数值路径。",
        sources=["data/quality34.csv", "data/quality34.json", "data/quality34.py"],
        table=table, metrics=dict(pair_layers=sum(map(len, rows.values())), by_pair_group=dict(stats),
                                  differing_output_frames=divergent, fixed=answers["fixed"],
                                  by_mode=answers["by_mode"], c32=batch),
    )


def analyze(audit: Path, data: Path) -> list[dict]:
    """Read only derived R34 tables, never the service or client logs."""
    whole = json.loads((audit / WHOLE).read_bytes())
    q = json.loads((data / "quality34.json").read_bytes())
    _check(Path(whole["root"]).name == q["job"] == q["source"]["job"] == "s22rnv34"
           and q["source"]["status"] == "passed" and not q["source"]["missing"]
           and q["selftest"] is False, "审计来源")
    return [_consumption(whole, q["within_forward"], data), _quality(q, data)]
