"""Build the R277AB Qwen EP2 planner in a private CPU container."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys


MODULE = "probeep_qwen_r277ab_ep2"
GEOMETRY = {
    "experts": 128, "hidden": 2048, "topk": 8, "intermediate": 768,
    "world": 2, "ranks_per_server": 2, "replica_slots": 16, "max_tokens": 1024,
}
BUILD_ENV = {
    "PROBEEP_MUSA_BUILD": "1", "PROBEEP_MUSA_PLANNER_ONLY": "1",
    "PROBEEP_EXTENSION_NAME": MODULE, "NUM_NODES": "1",
    "DEEPEP_RANKS_PER_SERVER": "2", "NUM_EXPERTS": "128", "HIDDEN": "2048",
    "TOP_K": "8", "FFN_INTERMEDIATE": "768", "MAX_TOKENS_PER_RANK": "1024",
    "PROBEEP_MUSA_REPLICA_SLOTS": "16", "PROBEEP_MUSA_NUM_SMS": "24",
    "PROBEEP_MUSA_DIRECT_COMBINE": "1", "PROBEEP_MUSA_INFERENCE_ONLY": "1",
    "DISABLE_SM90_FEATURES": "1", "TORCH_MUSA_ARCH_LIST": "31", "MAX_JOBS": "2",
    "PYTHONDONTWRITEBYTECODE": "1",
}
EXPORTS = ("CountsPlanner", "pack_indexed_bf16", "reduce_padded_bf16")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build(release, output):
    if (not Path("/.dockerenv").is_file() or release.parent != Path("/src")
            or output.parent != Path("/out") or os.environ.get("MUSA_VISIBLE_DEVICES") != ""):
        raise RuntimeError("build requires the private CPU container and its /src and /out mounts")
    output.mkdir()
    raw = release / "native/r277ab"
    source = output / "source-tree"
    shutil.copytree(raw, source)
    hashes = {p.relative_to(raw).as_posix(): sha(p) for p in sorted(raw.rglob("*")) if p.is_file()}
    if not hashes or any(sha(source / p) != expected for p, expected in hashes.items()):
        raise RuntimeError("copied planner source differs from the staged release")
    setup = source / "source/setup.py"
    text = setup.read_text()
    if text.count("/work/musa_compat") != 2:
        raise RuntimeError("unexpected setup.py include layout")
    setup.write_text(text.replace("/work/musa_compat", str(source / "musa_compat")))
    env = {k: v for k, v in os.environ.items() if not k.startswith("PROBEEP_") and k != "NVSHMEM_DIR"}
    env.update(
        BUILD_ENV, HOME="/tmp", XDG_CACHE_HOME="/tmp/r277ab-cache",
        TORCH_EXTENSIONS_DIR="/tmp/r277ab-ext", GIT_CEILING_DIRECTORIES=str(output),
        CPLUS_INCLUDE_PATH="/usr/local/lib/python3.10/dist-packages",
    )
    lib = output / "lib"
    lib.mkdir()
    argv = [sys.executable, "setup.py", "build_ext", "--force",
            "--build-temp", str(output / "obj"), "--build-lib", str(lib)]
    (output / "build-command.json").write_text(json.dumps({
        "argv": argv, "cwd": str(setup.parent), "overrides": BUILD_ENV,
        "inputs": hashes, "relocated_setup_sha256": sha(setup),
    }, indent=2) + "\n")
    with (output / "build.log").open("xb") as log:
        subprocess.run(argv, cwd=setup.parent, env=env, stdout=log,
                       stderr=subprocess.STDOUT, check=True, timeout=900)

    binaries = list(lib.glob(MODULE + "*.so"))
    if len(binaries) != 1:
        raise RuntimeError("expected one native planner module")
    binary, = binaries
    # torch_musa must be imported first to make its compiler runtime available.
    check = (
        "import importlib, json, torch, torch_musa; "
        f"m=importlib.import_module({MODULE!r}); cfg=dict(m.get_planner_config()); "
        f"assert all(cfg.get(k)==v for k,v in {GEOMETRY!r}.items()),cfg; "
        f"assert all(callable(getattr(m,k,None)) for k in {EXPORTS!r}); "
        "print('R277AB_PLANNER '+json.dumps(cfg,sort_keys=True),flush=True)"
    )
    env["PYTHONPATH"] = str(lib)
    proc = subprocess.run([sys.executable, "-Bu", "-c", check], env=env,
                          capture_output=True, text=True, timeout=90)
    (output / "import.stdout.log").write_text(proc.stdout)
    (output / "import.stderr.log").write_text(proc.stderr)
    proc.check_returncode()
    geometry = next(line.removeprefix("R277AB_PLANNER ") for line in proc.stdout.splitlines()
                    if line.startswith("R277AB_PLANNER "))
    (output / "result.json").write_text(json.dumps({
        "ok": True, "module": MODULE, "so": binary.name, "sha256": sha(binary),
        "geometry": json.loads(geometry), "symbols": EXPORTS,
        "device_run": False,
    }, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("release", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    build(args.release.resolve(strict=True), args.output.resolve())
