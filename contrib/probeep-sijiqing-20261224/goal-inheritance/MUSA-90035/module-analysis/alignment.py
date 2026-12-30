"""Can the recorded cross-rank intervals isolate reduction from arrival skew?"""
from collections import defaultdict, Counter
import csv


def analyze(audit, data):
    def read(name):
        with (data / name).open(encoding="utf-8-sig", newline="") as stream:
            yield from csv.DictReader(stream)
    groups = defaultdict(Counter)
    names = {"local_minus_car":"已有副本与达标", "split_minus_car":"筛选与达标",
             "split_minus_local":"筛选与已有副本"}
    seen = set()
    for r in read("matched34.csv"):
        label = r["contrast"]
        if label not in names:
            continue
        key = label,int(r["request"]),int(r["half"]),int(r["layer_id"])
        if key in seen or key[1] not in (32002,32003) or key[2] not in (1,2) or not 0<=key[3]<40:
            raise ValueError(key)
        seen.add(key)
        if r["evaluation"] == "both":
            flags = [r[k] for k in ("same_quote","same_histograms","same_decision_inputs")]
            if not set(flags) <= {"True","False"}:
                raise ValueError(key)
            groups[label].update(both=1, quote=int(flags[0]=="True"), hist=int(flags[1]=="True"),
                                 inputs=int(flags[2]=="True"))
    records = set()
    for r in read("host34.csv"):
        key = int(r["frame"]),int(r["layer_id"]),int(r["rank"])
        if key in records or not (2<=key[0]<18 and 0<=key[1]<40 and 0<=key[2]<8):
            raise ValueError(key)
        records.add(key)
        if not {"reduction_entry_ns","reduction_host_us","reduction_device_us"} <= r.keys():
            raise ValueError("unexpected timing schema")
    count = sum(groups.values(),Counter())
    if len(records)!=16*40*8 or len(seen)!=480 or count["inputs"] or count["hist"]:
        raise ValueError("覆盖或输入一致性已变，更正归约判断后再导出")
    return [dict(id="alignment", title="能否把增量归给跨卡汇总",
        question="慢在各卡到达不齐，还是到齐之后的计算？",
        finding=f'并发1三组对比中，双方都评估的{count["both"]}个层对，决策输入完全相同的为0。不能把整个归约区间算成算子可节省时间。',
        basis=f'{len(records)}条分卡记录有主机进入时刻、主机耗时和设备区间长度，不能据此确定各卡在设备上到齐的共同时间点。'
              '按请求、正反序和层号配对，比较统计、报价与就绪状态。相同报价不保证相同决策输入。',
        action="先固定同一份路由统计、候选和就绪状态。若差异来自到达错位，前移统计发布；只有到齐后仍慢，才考虑合并计数和汇总。",
        boundary="同一层可参加多组配对，表中是层对，不是独立样本。主机提交不等于设备开始执行。",
        falsify="取得同输入、可对齐的设备到达和结束时刻后，分别计算最晚到达前的等待和到达后的剩余区间，再用40层净时间检验。",
        sources=["data/matched34.csv","data/host34.csv","data/witness34.py","package/q4act.py"],
        table=[["策略对比","共同评估","相同报价","相同统计","相同决策输入"]]+
              [[v,*(groups[k][i] for i in ("both","quote","hist","inputs"))] for k,v in names.items()],
        metrics=dict(by_pair=groups, total=count, rank_records=len(records)))]
