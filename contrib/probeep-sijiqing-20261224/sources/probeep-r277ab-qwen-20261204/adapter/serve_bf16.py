"""Run the private BF16 R277AB Qwen service and replay the previous request contract."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import traceback
import urllib.request


MODEL_FILES = {
    "config.json": "2850ddb3bf7aecad20b611e2d44f3077fc8193f4827c93beddd4c02ad63c2297",
    "model.safetensors.index.json": "df0d481ec595c55a0ba58426d517390c6214a566ec4ff1c8fc4bbce9f57b3c24",
}


def set_control(path, **record):
    new = path.with_suffix(".new")
    new.write_text(json.dumps(record) + "\n")
    os.replace(new, path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--port", required=True, type=int)
    parser.add_argument("--arm", choices=("prediction-off", "prediction-on"), required=True)
    parser.add_argument("--smoke", action="store_true", help="trace a short prefix of the first old request")
    parser.add_argument("--accuracy-sha", help="verify and replay the staged captured prompts")
    parser.add_argument("--replay-sha", help="use the exact captured prompts for a paired workload")
    parser.add_argument("--trace-replay", action="store_true", help="trace the paired replay without timing claims")
    args = parser.parse_args()
    if args.accuracy_sha and (args.smoke or args.replay_sha or args.arm != "prediction-off"):
        parser.error("matched-request accuracy needs the no-move diagnostic, separate from the smoke")
    if (args.trace_replay and not args.replay_sha) or (args.replay_sha and args.smoke):
        parser.error("a matched workload and the legacy smoke are separate runs")
    target, port = args.out.resolve(strict=True), args.port
    if target.parent != Path("/out") or os.environ.get("MUSA_VISIBLE_DEVICES") != "0,1":
        raise RuntimeError("requires the owned two-device container and its private case directory")
    base = f"http://127.0.0.1:{port}"
    for name, expected in MODEL_FILES.items():
        if sha256((Path("/weights") / name).read_bytes()).hexdigest() != expected:
            raise RuntimeError(f"Qwen model asset changed: {name}")
    target_layers = list(range(1, json.loads(Path("/weights/config.json").read_bytes())["num_hidden_layers"]))
    env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", PYTHONUNBUFFERED="1",
               GLOO_SOCKET_IFNAME="bond0", MCCL_SOCKET_IFNAME="bond0", NCCL_SOCKET_IFNAME="bond0",
               NVSHMEM_HCA="mlx5_0:1", NVSHMEM_IB_HCA="mlx5_0:1", NVSHMEM_IB_GID_INDEX="3",
               NVSHMEM_IBGDA_NIC_HANDLER="cpu", NVSHMEM_IBGDA_FORCE_NIC_BUF_MEMTYPE="hostmem",
               LD_LIBRARY_PATH="/usr/local/musa/lib:/usr/local/mtshmem/lib:/usr/local/openmpi/lib:/usr/local/lib:/usr/lib/x86_64-linux-gnu",
               TOKENIZERS_PARALLELISM="false", PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="4")
    control = target / "competition-case.json"
    set_control(control, mode="warmup")
    env["LIVE29_PREDICTION_CONTROL"] = str(control)
    env.pop("LIVE29_COMPETITION_CASE_FILE", None)
    cache = Path("/out/qwen-live29-jit")
    for key, subdir in {"HOME":"home", "TMPDIR":"tmp", "XDG_CACHE_HOME":"cache",
                        "TORCH_EXTENSIONS_DIR":"ext", "TRITON_CACHE_DIR":"triton",
                        "HF_HOME":"hf", "SGLANG_MUSA_JIT_CACHE_DIR":"sglang_musa_jit",
                        "MUSA_JIT_CACHE_DIR":"sglang_musa_jit", "TORCH_MUSA_JIT_CACHE_DIR":"sglang_musa_jit",
                        "MUSA_KERNEL_CACHE_DIR":"sglang_musa_jit"}.items():
        env[key] = str(cache / subdir)
    (cache / "tmp").mkdir(exist_ok=True)
    (cache / "home").mkdir(exist_ok=True)
    env["CPLUS_INCLUDE_PATH"] = "/usr/local/lib/python3.10/dist-packages:" + env.get("CPLUS_INCLUDE_PATH", "")
    cli = [sys.executable, "-u", "-B", str(Path(__file__).resolve().with_name("bf16_worker.py")),
           "--model-path", "/weights", "--dtype", "bfloat16", "--tp-size", "2", "--ep-size", "2",
           "--moe-a2a-backend", "deepep", "--deepep-mode", "auto", "--host", "127.0.0.1",
           "--port", str(port), "--dist-init-addr", f"127.0.0.1:{port+3}", "--context-length", "8192",
           "--max-total-tokens", "172032", "--chunked-prefill-size", "512", "--max-prefill-tokens", "512", "--mem-fraction-static", "0.78",
           "--max-running-requests", "32", "--disable-cuda-graph", "--disable-piecewise-cuda-graph",
           "--disable-radix-cache", "--disable-custom-all-reduce", "--disable-overlap-schedule",
           "--skip-server-warmup", "--random-seed", "20261129"]
    fields = ("GLOO_SOCKET_IFNAME", "MCCL_SOCKET_IFNAME", "NCCL_SOCKET_IFNAME", "NVSHMEM_HCA",
              "NVSHMEM_IB_HCA", "NVSHMEM_IB_GID_INDEX", "NVSHMEM_IBGDA_NIC_HANDLER",
              "NVSHMEM_IBGDA_FORCE_NIC_BUF_MEMTYPE", "TRITON_CACHE_DIR")
    (target / "server-launch.json").write_text(json.dumps(
        dict(argv=cli, env={k: env[k] for k in fields}, devices=env["MUSA_VISIBLE_DEVICES"],
             current_arm=args.arm, trace=args.smoke or args.trace_replay, competition_policy="craft",
             accuracy_inputs_sha256=args.accuracy_sha,
             replay_inputs_sha256=args.replay_sha,
             runtime=env["R277AB_RUNTIME"], inventory=env["R277AB_RUNTIME_INVENTORY"],
             adapter_inventory=env["R277AB_ADAPTER_INVENTORY"], target_layers=target_layers,
             planner_sha=env["R277AB_PLANNER_SHA"]), indent=2))

    def fetch(path, payload=None, timeout=5):
        data = None if payload is None else json.dumps(payload).encode()
        req = urllib.request.Request(base + path, data=data, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.read()

    diagnostic = args.smoke or args.trace_replay or bool(args.accuracy_sha)
    result = {"success": False, "requests": 0, "arm": args.arm,
              "diagnostic": diagnostic, "timing_comparable": not diagnostic,
              "target_layers": target_layers}
    if args.accuracy_sha:
        result["accuracy_inputs_sha256"] = args.accuracy_sha
    if args.replay_sha:
        result["replay_inputs_sha256"] = args.replay_sha
    with (target / "server.log").open("xb", buffering=0) as log:
        proc = subprocess.Popen(cli, env=env, stdout=log, stderr=subprocess.STDOUT,
                                stdin=subprocess.DEVNULL, start_new_session=True)
        try:
            deadline = time.monotonic() + 420
            while not (target / "model-info.json").exists():
                if proc.poll() is not None:
                    raise RuntimeError(f"worker exited before readiness: {proc.returncode}")
                try:
                    data = fetch("/get_model_info", timeout=2)
                except OSError:
                    if time.monotonic() >= deadline:
                        raise TimeoutError("SGLang readiness timed out")
                    time.sleep(2)
                    continue
                (target / "model-info.json").write_bytes(data)
            # The second token enters DECODE. Check that both EP workers
            # initialized their low-latency buffer before the measured burst.
            warmup = dict(text="Warm up the low-latency decode buffer.",
                          sampling_params={"temperature": 0, "max_new_tokens": 2, "ignore_eos": True})
            save = target / "warmup-response.json"
            data = fetch("/generate", warmup, timeout=420)
            save.write_bytes(data)
            response = json.loads(data)
            if response.get("meta_info", {}).get("completion_tokens") != 2:
                raise RuntimeError("the preflight request did not finish two output tokens")
            if (target / "server.log").read_text(errors="replace").count('"mode": "decode_low_latency"') != 2:
                raise RuntimeError("decode preflight did not initialize both low-latency buffers")
            (target / "server-info.json").write_bytes(fetch("/get_server_info", timeout=10))
            if args.accuracy_sha:
                from shadow_accuracy import run_frozen_requests

                def accuracy_case(**fields):
                    set_control(control, mode="paired", policy="craft", limit_ns=None,
                                predict=False, trace=False, accuracy_probe=True, **fields)

                result["workload"] = run_frozen_requests(
                    Path(__file__).with_name("qwen-accuracy-inputs.json"), args.accuracy_sha,
                    target / "workload", fetch, accuracy_case)
                result["target_layers"] = result["workload"]["target_layers"]
            elif args.replay_sha:
                set_control(control, mode="paired", policy="craft", limit_ns=None,
                            predict=args.arm == "prediction-on", trace=args.trace_replay)
                from workload import replay_captured
                result["workload"] = replay_captured(
                    port, target / "workload", 120,
                    Path(__file__).with_name("qwen-accuracy-inputs.json"), args.replay_sha)
            else:
                set_control(control, mode="paired", policy="craft", limit_ns=None,
                            predict=args.arm == "prediction-on", trace=args.smoke)
                from workload import run
                result["workload"] = run(port, target / "workload",
                                         timeout=420 if args.smoke else 3600, smoke=args.smoke)
            result["success"] = result["workload"]["passed"]
            result["requests"] = result["workload"]["completed_exactly"]
        except BaseException:
            result["error"] = traceback.format_exc()
            raise
        finally:
            (target / "service-result.json").write_text(json.dumps(result, indent=2))
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGTERM)
                try:
                    proc.wait(20)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait(10)

    return 0 if result["success"] else 1

if __name__ == "__main__":
    raise SystemExit(main())
