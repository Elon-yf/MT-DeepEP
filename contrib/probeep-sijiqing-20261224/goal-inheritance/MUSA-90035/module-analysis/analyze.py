#!/usr/bin/env python3
"""Reproduce one ProbeEP decision or publish a complete local snapshot (standard library)."""
import argparse
import csv
import hashlib
import importlib
import json
import os
from pathlib import Path
import sys
import tempfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
AUDIT = Path("/home/elongao/.codex/reviews/probeep-full-audit-20261228")
INDEX = "q4-run-index-v2-20261229.json"
RUN = "skew/s22rnv34"
DESIGN = {
    "design/report": Path("/home/elongao/Paper/big/doc/Benefit-Aware-Predictive-Expert-Localization-for-ProbeEP.md"),
    "design/paper": Path("/home/elongao/Paper/papers/Benefit-Aware-Predictive-Expert-Localization-for-ProbeEP/ieee-draft/main.tex"),
}
MODULES = {
    "prediction": "prediction", "accuracy": "prediction", "competition": "settlement",
    "screen": "decisions", "transfer": "decisions", "router": "decisions",
    "opportunity": "settlement", "consumption": "consumption", "quality": "consumption",
    "dispatch": "timing", "alignment": "alignment", "net": "timing",
}
FIELDS = ("id","title","script","question","finding","basis","action","boundary","falsify")


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def inputs(audit):
    job = json.loads((audit/INDEX).read_bytes())["runs"][RUN]
    root = Path(job["path"])
    cfg = job["settings"]
    if not (str(job["host"]) == "79" and root.parts[-2:] == ("skew","s22rnv34")
            and Path(job["package_dir"]) == root/"package" and job["diagnostic_only"] is True
            and job["manifest_verification"] is True and cfg["enable_eplb"] is True
            and cfg["served_model_name"] == "Qwen4-35B-A3B" and cfg["ep_size"] == 8
            and job["revision"] == "f6ade2cfd5319390b8d892863ebfb0ebfb37a5f5"):
        raise ValueError("作业或版本不符，拒绝混用")
    for name in ("q4-whole-20261229.json", "q4-choice-20261229.json"):
        if Path(json.loads((audit/name).read_bytes())["root"]) != root:
            raise ValueError("批次不一致: "+name)
    return {"audit":audit, "package":root/"package", "raw":root/"mirror/q4f6r-data",
            "data":root.parent/"m64-probe-20261222/goal-race34", "code":HERE}


def analyze(audit, only=None):
    refs = inputs(audit)
    targets = [only] if only else list(MODULES)
    modules, sources = {}, {}
    for script in dict.fromkeys(MODULES[k] for k in targets):
        for r in importlib.import_module(script).analyze(audit, refs["data"]):
            k = r["id"]
            if k not in targets:
                continue
            if k in modules or MODULES[k] != script:
                raise ValueError("重复或错误的模块: "+k)
            r["script"] = script+".py"
            if any(not r[f] for f in (*FIELDS, "table","metrics","sources")):
                raise ValueError("模块记录不完整: "+k)
            r["sources"] = list(dict.fromkeys(["audit/"+INDEX, *r["sources"], "code/"+r["script"]]))
            for ref in r["sources"]:
                if ref not in sources:
                    kind, name = ref.split("/",1)
                    path = DESIGN[ref] if kind=="design" else refs[kind]/name
                    sources[ref] = dict(path=str(path), sha256=digest(path))
            modules[k] = r
    if not only:
        verify_links(modules)
    return [modules[k] for k in targets], sources


def verify_links(modules):
    m = {k:v["metrics"] for k,v in modules.items()}
    t = m["transfer"]["totals"]
    c = m["consumption"]
    o = m["opportunity"]["by_group"]
    if (any(t[k] != c[k] for k in ("primary","issued","ready","strict","tie")) or
        sum(g["realized"] for g in o.values()) != m["router"]["totals"]["extra_blocks"] or
        any(g["selected"] != g["actual"] or g["primary"] != c["by_scope_mode"][k]["primary"]
            for k,g in o.items()) or
        m["competition"]["totals"]["windows"] != m["prediction"]["totals"]["windows"]):
        raise ValueError("跨模块核对失败：检查时间窗口、动作、块数与新槽行数")


def encode(obj):
    return json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False)+"\n"


def export(rows, sources, out):
    from render import render
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        buf = Path(tmp)
        with (buf/"modules.csv").open("w",encoding="utf-8-sig",newline="") as fp:
            w = csv.writer(fp)
            w.writerow(["模块ID","模块","脚本","问题","计算结果","判断依据","优化建议","适用边界","改判条件"])
            for r in rows:
                w.writerow([r[k] for k in FIELDS])
                (buf/(r["id"]+".json")).write_text(encode(r))
                with (buf/(r["id"]+".csv")).open("w", encoding="utf-8-sig",newline="") as f:
                    csv.writer(f).writerows(r["table"])
        (buf/"index.html").write_text(render(rows))
        manifest = dict(job=RUN, diagnostic_only=True, sources=sources,
                        outputs={p.name:digest(p) for p in sorted(buf.iterdir())})
        (buf/"manifest.json").write_text(encode(manifest))
        for p in sorted(buf.iterdir(), key=lambda p:p.name=="manifest.json"):
            os.replace(p, out/p.name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", type=Path, default=AUDIT)
    parser.add_argument("--out", type=Path, default=HERE/"results")
    parser.add_argument("--module", choices=MODULES, help="只打印所选模块的JSON，不覆盖全表")
    parser.add_argument("--list", action="store_true")
    args = parser.parse_args()
    if args.list:
        for k,v in MODULES.items():
            print(k,v+".py")
        return
    rows,sources = analyze(args.audit.resolve(),args.module)
    if args.module:
        print(encode(rows[0]), end="")
    else:
        export(rows,sources,args.out.resolve())
        print(len(rows),"modules:",args.out.resolve()/"index.html")


if __name__ == "__main__":
    main()
