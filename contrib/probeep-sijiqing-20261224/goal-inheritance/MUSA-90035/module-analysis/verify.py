"""Regression checks for this audit snapshot; corruption tests use disposable copies."""
from pathlib import Path
import json
import shutil
import subprocess
import sys
import tempfile

base = Path(__file__).resolve().parent
sys.path.insert(0,str(base))
import analyze
import decisions
import timing

def invalid(fn, message):
    try:
        fn()
    except (KeyError,ValueError) as e:
        if message not in str(e):
            raise
        return message
    raise AssertionError("accepted "+message)


def verify():
    before = {p.name: analyze.digest(p) for p in sorted(base.glob("*.py"))}
    out = base/"results"
    manifest = json.loads((out/"manifest.json").read_text())
    for ref in manifest["sources"].values():
        assert analyze.digest(Path(ref["path"])) == ref["sha256"]
    for name,digest in manifest["outputs"].items():
        assert analyze.digest(out/name)==digest
    refs = analyze.inputs(analyze.AUDIT)
    data = refs["data"]
    checks = []
    with tempfile.TemporaryDirectory() as tmp:
        temp = Path(tmp)
        for stem in ["layers", "forwards", "matched", "pairs", "decisions", "polls"]:
            shutil.copy2(data/(stem+"34.csv"),temp)
        path=temp/"layers34.csv"
        lines=path.read_bytes().splitlines(keepends=True)
        path.write_bytes(b"".join(lines[:-1]))
        checks.append(invalid(lambda:timing.analyze(analyze.AUDIT,temp),"层覆盖"))
        path=temp/"decisions34.csv"
        path.write_bytes(path.read_bytes()+path.read_bytes().splitlines(keepends=True)[-1])
        checks.append(invalid(lambda:decisions.analyze(analyze.AUDIT,temp),"重复键"))
        wrong=json.loads((analyze.AUDIT/analyze.INDEX).read_text())
        wrong["runs"][analyze.RUN]["revision"]="other"
        (temp/analyze.INDEX).write_text(json.dumps(wrong))
        checks.append(invalid(lambda:analyze.inputs(temp),"作业或版本不符"))
        for k in analyze.MODULES:
            got=subprocess.check_output([sys.executable,"-IB",str(base/"analyze.py"),"--module",k],
                                        cwd=temp)
            assert json.loads(got) == json.loads((out/(k+".json")).read_text()), k
    rows={k:json.loads((out/(k+".json")).read_text())["metrics"] for k in analyze.MODULES}
    opp=rows["opportunity"]
    assert [v["extra_if_ready"] for v in opp["detail"] if v["frame"]==21 and v["layer"]==27
            and v["extra_used"]==0]==[16]
    assert sum(v["observed_new_rows"] for v in opp["detail"]) == 224872
    assert rows["consumption"]["ready_unused"] == 162
    assert rows["alignment"]["total"]["both"] == 331
    assert rows["net"]["local_minus_base"]["issued"] == 0
    assert round(rows["net"]["split_minus_base"]["mean_ms"]["span_ms"],3)==0.540
    assert before == {p.name:analyze.digest(p) for p in sorted(base.glob("*.py"))}
    result=dict(offline_only=True, passed=True, module_matches=list(analyze.MODULES),
                rejected_inputs=checks, code_sha256=before,
                manifest_sha256=analyze.digest(out/"manifest.json"))
    (base/"smoke.json").write_text(analyze.encode(result))
    print("PASS",len(analyze.MODULES),"modules",len(checks),"rejected inputs")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("verification requires normal Python assertions")
    verify()
