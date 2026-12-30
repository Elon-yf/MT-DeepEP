"""Rebuild the s22rnv34 C1 contrasts. Every time is after minus before in ms."""
import csv
import json
import math
from pathlib import Path
from statistics import fmean

PRE = ("entry_clone_ms", "hist_publish_ms", "reduction_ms", "readiness_ms",
       "evaluate_ms", "install_ms", "pre_tail_ms")
MOE = ("pre_ms", "dispatch_ms", "ffn_interval_ms", "combine_ms", "moe_tail_ms")
LAYER = (*PRE, *MOE, "moe_ms", "outside_moe_ms", "layer_ms", "gap_ms")
TIMES = (*LAYER, "rounding_ms", "span_ms")
SAMPLES = ((32002, 1), (32002, 2), (32003, 1), (32003, 2))
LABELS = {"local_minus_base": "仅已有副本", "car_minus_base": "达标即预搬",
          "split_minus_base": "筛选后预搬", "split_minus_car": "筛选减达标"}
KEY = ("contrast", "request", "half", "before_frame", "after_frame")
INDEX = "q4-run-index-v2-20261229.json"


def _require(ok, *context):
    if not ok:
        raise ValueError(context)


def _equal(actual, expected, *context):
    _require(math.isfinite(actual) and abs(actual - expected) < 1e-7,
             *context, actual, expected)


def _read(data, stem, keys):
    rows = {}
    with (data / f"{stem}34.csv").open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            if "contrast" in keys and row["contrast"] not in LABELS:
                continue
            key = tuple(row[k] if k == "contrast" else int(row[k]) for k in keys)
            _require(key not in rows, stem, "重复键", key)
            rows[key] = row
    return rows


def _flag(row, key):
    _require(row[key] in ("True", "False"), key, row[key])
    return row[key] == "True"


def _check_parts(t, key):
    _equal(t["pre_ms"], math.fsum(t[k] for k in PRE), key, "pre")
    _equal(t["moe_ms"], math.fsum(t[k] for k in MOE), key, "moe")
    _equal(t["layer_ms"], t["moe_ms"] + t["outside_moe_ms"], key, "layer")
    _equal(t["span_ms"], t["layer_ms"] + t["gap_ms"] + t["rounding_ms"], key, "span")


def _load(data):
    frames = _read(data, "forwards", ("frame",))
    layers = _read(data, "layers", ("frame", "layer_id"))
    pairs = _read(data, "pairs", KEY)
    matched = _read(data, "matched", (*KEY, "layer_id"))
    _require(set(frames) == {(i,) for i in range(2, 18)}, "前向覆盖")
    _require(set(layers) == {(i, l) for i, in frames for l in range(40)}, "层覆盖")
    expected = {(c, q, h) for c in LABELS for q, h in SAMPLES}
    _require(len(pairs) == len(expected) and {k[:3] for k in pairs} == expected, "配对覆盖")
    _require(set(matched) == {(*k, l) for k in pairs for l in range(40)}, "差值覆盖")
    for (i,), f in frames.items():
        rows = [layers[i, l] for l in range(40)]
        _require(int(f["layers"]) == 40 and int(f["span_rank"]) in range(8), i, "前向")
        for r in rows:
            _require(all(r[k] == f[k] for k in ("request", "mode", "span_rank")),
                     i, r["layer_id"], "层与前向不符")
            _require(not _flag(r, "issued") or _flag(r, "evaluated"), i, "未评估却发起搬运")
        for field in ("evaluated", "issued"):
            _require(sum(_flag(r, field) for r in rows) == int(f[field]), i, field)
            if f["mode"] == "base":
                _require(int(f[field]) == 0, i, "基线", field)
        for field in LAYER:
            _equal(math.fsum(float(r[field]) for r in rows), float(f[field]), i, field)
        _equal(float(rows[-1]["gap_ms"]), 0, i, "末层无层间间隔")
        _check_parts({k: float(f[k]) for k in TIMES}, i)
    return frames, layers, pairs, matched


def _pair(key, frames, layers, pairs, matched):
    c, q, h, i, j = key
    a, b, p = frames[i,], frames[j,], pairs[key]
    start = 2 + 4 * SAMPLES.index((q, h))
    _require(start <= i < start+4 and start <= j < start+4
             and a["request"] == b["request"] == str(q)
             and c == b["mode"] + "_minus_" + a["mode"]
             and _flag(p, "after_ran_first") == (j < i), key, "前向配对错误")
    delta = {k: float(b[k]) - float(a[k]) for k in TIMES}
    for k in TIMES:
        _equal(delta[k], float(p[k]), key, k)
    _check_parts(delta, key)
    for field in ("evaluated", "issued"):
        _require(int(b[field]) - int(a[field]) == int(p[field]), key, field)
    pre = {True: [], False: []}
    same = same_eval = 0
    for l in range(40):
        x, y, m = layers[i, l], layers[j, l], matched[(*key, l)]
        _require(_flag(m, "after_ran_first") == (j < i), key, l, "顺序")
        for k in LAYER:
            _equal(float(y[k]) - float(x[k]), float(m[k]), key, l, k)
        for field, tag in (("evaluated", "evaluation"), ("issued", "issue")):
            state = ("neither", "after_only", "before_only", "both")[
                2 * _flag(x, field) + _flag(y, field)]
            _require(m[tag] == state, key, l, tag)
        evaluated = _flag(y, "evaluated")
        pre[evaluated].append(float(y["pre_ms"]) - float(x["pre_ms"]))
        equivalent = _flag(m, "same_logical_and_gates")
        same += equivalent
        same_eval += equivalent and evaluated
    grouped = dict(evaluated_pre_ms=math.fsum(pre[True]), other_pre_ms=math.fsum(pre[False]))
    _equal(math.fsum(grouped.values()), delta["pre_ms"], key, "分组还原")
    return dict(request=q, half=h, before_frame=i, after_frame=j,
                before_rank=int(a["span_rank"]), after_rank=int(b["span_rank"]),
                evaluated=len(pre[True]), issued=int(b["issued"]), issued_delta=int(p["issued"]),
                same_logical_and_gates=same, same_evaluated=same_eval,
                **grouped, **delta)


def _group(rows):
    means = {k: fmean(r[k] for r in rows) for k in (*TIMES, "evaluated_pre_ms", "other_pre_ms")}
    counts = {k: sum(r[k] for r in rows) for k in
              ("evaluated", "issued", "issued_delta", "same_logical_and_gates", "same_evaluated")}
    return dict(pairs=rows, mean_ms=means, **counts)


def analyze(audit: Path, data: Path) -> list[dict]:
    job = json.loads((audit / INDEX).read_text(encoding="utf-8"))["runs"]["skew/s22rnv34"]
    _require(str(job["host"]) == "79" and job["settings"]["ep_size"] == 8
             and job["diagnostic_only"] is True, "s22rnv34作业不符")
    tables = _load(data)
    groups = {c: _group([_pair(k, *tables) for k in sorted(tables[2]) if k[0] == c])
              for c in LABELS}
    base = {c: g for c, g in groups.items() if c.endswith("_minus_base")}
    local, split, inc = groups["local_minus_base"], groups["split_minus_base"], groups["split_minus_car"]
    _require(local["issued"] == 0, "仅已有副本组出现新搬运")
    sources = [f"audit/{INDEX}", "data/pairs34.csv", "data/forwards34.csv",
               "data/layers34.csv", "data/matched34.csv", "data/contrast34.py"]
    dispatch_table = [["相对仅EPLB", "评估/160", "新搬运", "评估层/ms", "未评估层/ms", "分发前/ms"]]
    for c, g in base.items():
        dispatch_table.append([LABELS[c], g["evaluated"], g["issued"],
                               *(f"{g['mean_ms'][k]:+.3f}" for k in
                                 ("evaluated_pre_ms", "other_pre_ms", "pre_ms"))])
    four = "、".join(f"{r['pre_ms']:+.3f}" for r in local["pairs"])
    dispatch = dict(
        id="dispatch", title="分发前：不搬新权重也多花时间",
        question="要消除分发前的额外耗时，是否应先加快权重复制？",
        finding=f"仅用已有副本时没有新搬运，四对仍多耗时{four} ms，"
                f"平均{local['mean_ms']['pre_ms']:+.3f} ms，增量集中在参与评估的层。",
        basis="每对按当前模式是否评估分组，逐层用当前模式减仅调优EPLB，先求和再平均。"
              "q4act.py的take分别判定评估和搬运；route即使不搬也会计数、跨卡汇总和选副本。",
        action="分发前先查共用评估路径。对齐各卡到达和完成时间，区分到得晚与到齐后汇总慢，再决定是否改归约。",
        boundary=f"仅已有副本的评估层中，逻辑路由与门控联合一致仅{local['same_evaluated']}/{local['evaluated']}。"
                 f"归约区间差{local['mean_ms']['reduction_ms']:+.3f} ms含可能的排队与等待，不能归为算子净成本。",
        falsify="固定路由输入、选择与插桩。若只缩短复制就能稳定压低分发前和40层耗时，且输出一致，再提高复制优化优先级。",
        sources=[*sources, "package/q4act.py"], table=dispatch_table, metrics=base)
    net_table = [["耗时差/ms", "32002正", "32002反", "32003正", "32003反", "均值"]]
    for c, g in groups.items():
        for k, label in (("moe_ms", "MoE"), ("span_ms", "40层")):
            net_table.append([LABELS[c] + "·" + label, *(f"{r[k]:+.3f}" for r in g["pairs"]),
                              f"{g['mean_ms'][k]:+.3f}"])
    s, d = split["mean_ms"], inc["mean_ms"]
    net = dict(
        id="net", title="从MoE到40层：筛选省下的搬运是否换来提速",
        question="筛选后预搬相对仅EPLB和达标即预搬，分别能省多少时间？",
        finding=f"相对仅EPLB，筛选组分发与合并合计{s['dispatch_ms']+s['combine_ms']:+.3f} ms，"
                f"分发前{s['pre_ms']:+.3f} ms、FFN区间{s['ffn_interval_ms']:+.3f} ms、尾段{s['moe_tail_ms']:+.3f} ms，"
                f"合计MoE为{s['moe_ms']:+.3f} ms，40层为{s['span_ms']:+.3f} ms。"
                f"相对达标即预搬，四对共少搬{-inc['issued_delta']}次，MoE为{d['moe_ms']:+.3f} ms，"
                f"层内其余部分为{d['outside_moe_ms']:+.3f} ms，40层为{d['span_ms']:+.3f} ms。",
        basis="前三组均减仅调优EPLB，末组为筛选减达标；正数更慢。每次前向取总跨度最长的卡，"
              "40层跨度＝MoE＋层内其余部分＋39个层间间隔＋计时舍入差。",
        action="暂不按少搬次数选择筛选方案。保留仅EPLB和达标即预搬两组对照，检查分发前与FFN区间的增量能否缩小，再看40层是否稳定提速。",
        boundary=f"并发1，两条请求各正反一次。筛选与达标仅{inc['same_logical_and_gates']}/160个位置逻辑路由和门控联合一致。"
                 "最长跨度卡可能不同，不能据此归因单一机制或推断客户端首字延迟。",
        falsify="固定输入、初态、计时终点和插桩，核对路由、门控与输出；若筛选相对两个对照都能重复缩短40层跨度，再支持其净收益。",
        sources=sources, table=net_table, metrics=groups)
    return [dispatch, net]
