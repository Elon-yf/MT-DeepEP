"""Offline source check, or CPU-only build in the pinned Prefill image.

Use --client-plan in the original 79 client container, not in the new P.
No mode here launches a server, submits requests, or allocates GPUs.
"""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import sysconfig

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import gain_patch

IMAGE = "registry.mthreads.com/mcctest/inference/sglang@sha256:01ae69bcd4357ad9d3561a9bbd8fd0fcfc2a7640a19fecba8b3fd48c149bd86b"
REVISION = "f6ade2cfd5319390b8d892863ebfb0ebfb37a5f5"
SEAL = "13b93f037217c147e40256c886f7387ef6b86363fa72bac71630856a79a37ab1"


def hash_file(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_sources(root):
    reports = {arm: gain_patch.preflight(root, arm) for arm in "AD"}
    changed = {k for k in gain_patch.PINS if reports["A"][k] != reports["D"][k]}
    expected = {"sglang.srt." + x for x in ("models.qwen4_exp", "models.qwen2_moe",
                "layers.moe.token_dispatcher.deepep", "eplb.eplb_manager", "managers.scheduler")}
    if changed != expected:
        raise ValueError(f"unexpected A/D differences: {sorted(changed ^ expected)}")
    return reports


def cpu_probe():
    import numpy as np
    import q4plan as pr
    lib = HERE / ("q4_pr1_cpu" + sysconfig.get_config_var("EXT_SUFFIX"))
    if Path(pr.q4_pr1_cpu.__file__).resolve() != lib:
        raise ValueError("loaded another run's admission library")
    # Synthetic input for ABI verification, never used to construct D prices.
    price = pr.Prices(64, .001, .5, .01, .00001, 0.)
    geom = pr.prepare(np.r_[np.arange(256), np.arange(70, 94)])
    counts = np.zeros(280, dtype=np.int64)
    counts[:8] = 8192
    cold, audit = pr.choose(geom, counts, {}, {}, price)
    if not audit["native_calls"] or not cold or cold.ready:
        raise ValueError("cold admission failed")
    ready, audit = pr.choose(geom, counts, {cold.victim // 35: cold.source}, {}, price, cold=False)
    if not audit["native_calls"] or not ready or not ready.ready or pr.projected(counts, ready).sum() != counts.sum():
        raise ValueError("ready admission or route conservation failed")
    return dict(lib=lib.name, sha256=hash_file(lib), synthetic_cpu_only=True, audit=audit)


def client_plan():
    base = HERE.parent.parent / "gain15b-code"
    manifest = base / "manifest.json"
    if hash_file(manifest) != SEAL:
        raise ValueError("unexpected client manifest")
    pins = json.loads(manifest.read_bytes())
    for name in ("measure_client.py", "replay.py"):
        if (base / name).resolve() != base / name or hash_file(base / name) != pins[name]:
            raise ValueError("sealed client source mismatch")
    run = subprocess.run([sys.executable, "-IB", str(HERE / "concurrent_g18.py"), "plan",
                          "--replay", str(base / "replay.py")], check=True, stdout=subprocess.PIPE, text=True)
    rows = []
    for line in run.stdout.splitlines():
        if line.startswith("CODE "):
            fields = line.split()
            del fields[4]  # work duration, not part of the plan
            line = " ".join(fields)
        rows.append(line)
    canonical = "\n".join(rows) + "\n"
    if hashlib.sha256(canonical.encode()).hexdigest() != "ec1571d237d921df958261634f698f151122272662aac2ce700893aaa1f6709d":
        raise ValueError("different prompts, corpus, checks, schedule or footer")
    print(run.stdout, end="")


def main():
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--source", type=Path, help="extracted immutable SRT source, no build")
    mode.add_argument("--image-build", action="store_true", help="inside fresh, digest-pinned P only")
    mode.add_argument("--client-plan", action="store_true", help="inside the original client environment")
    args = parser.parse_args()
    if not __debug__ or "Q4_IMAGE_PORT" in os.environ or "MT_DEEPEP_SESSION_DIR" in os.environ:
        raise RuntimeError("use an isolated preflight process with no active patch or session")
    if args.source:
        print(json.dumps(dict(image=IMAGE, revision=REVISION, offline=True,
                              compiled=check_sources(args.source)), sort_keys=True))
        return
    if os.environ.get("MUSA_VISIBLE_DEVICES") != "" or os.environ.get("OMP_NUM_THREADS") != "1":
        raise RuntimeError("preflight requires explicitly hidden GPUs and one CPU thread")
    if args.client_plan:
        client_plan()
        return
    if sys.version_info[:2] != (3, 10) or platform.machine() != "x86_64":
        raise RuntimeError("unexpected serving Python or architecture")
    pkg = importlib.util.find_spec("sglang")
    root = Path(pkg.origin).resolve().parent / "srt"
    report = check_sources(root)
    if any(HERE.glob("*.so")) or (HERE / "prices.json").exists():
        raise RuntimeError("build in a fresh source-only staging directory")
    subprocess.run([sys.executable, "-IB", str(HERE / "build_admission.py")], check=True)
    print("Q4F6_CPU_READY", json.dumps(dict(python=sys.version, serving=False,
          revision=REVISION, compiled=report, **cpu_probe()), sort_keys=True))


if __name__ == "__main__":
    main()
