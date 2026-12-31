"""Before timed traffic, prove the actual 8 worker processes loaded the intended arm."""
import ast
import hashlib
import json
import re


def identity(log, arm):
    """Require the private launcher's image/run receipt, not a G18 lookalike."""
    starts = re.findall(r"^role=prefill arm=(\S+) probeep=(\S+) image=(\S+) run=(\S+) ", log, re.M)
    if arm not in ("A", "D") or starts != [(arm, str(int(arm == "D")), "f6ade2cf", "q4f6"+arm.lower())]:
        raise ValueError("wrong image, arm, ProbeEP switch or run identifier")


def runtime(log, role="prefill"):
    """Check the server's resolved settings, independently of the launch argv."""
    if role not in ("prefill", "decode"):
        raise ValueError("unexpected server role")
    lines = [line.partition("server_args=")[2] for line in log.splitlines()
             if "server_args=" in line]
    if len(lines) != 1:
        raise ValueError(f"{role}: expected one server_args record, found {len(lines)}")
    try:
        tree = ast.parse(lines[0], mode="eval").body
        args = ast.literal_eval(tree)
    except (ValueError, SyntaxError) as exc:
        raise ValueError(f"{role}: invalid server_args") from exc
    if not isinstance(tree, ast.Dict) or len(args) != len(tree.keys):
        raise ValueError(f"{role}: inconsistent server_args")
    prefill = role == "prefill"
    base = "/data/10.121.37.13/yf-moe/lab" if prefill else "/mnt"
    expected = dict(model_path=base+"/qwen4-replay-20261218/q4exp-view",
                    served_model_name="Qwen4-35B-A3B", device="musa", dtype="bfloat16",
                    disaggregation_mode=role, disaggregation_transfer_backend="mooncake",
                    port=25586 if prefill else 25588, tp_size=8, ep_size=8,
                    disable_overlap_schedule=True, disable_radix_cache=True,
                    disable_shared_experts_fusion=True, random_seed=42,
                    moe_a2a_backend="deepep", moe_runner_backend="triton",
                    deepep_mode="normal" if prefill else "auto", enable_eplb=prefill,
                    ep_num_redundant_experts=24 if prefill else 0,
                    ep_dispatch_algorithm="dynamic" if prefill else None,
                    eplb_algorithm="deepseek_vec" if prefill else "auto")
    if prefill:
        expected.update(eplb_rebalance_num_iterations=330, expert_distribution_recorder_mode="stat",
                        expert_distribution_recorder_buffer_size=330, max_prefill_tokens=65536)
    for key, value in expected.items():
        if key not in args or type(args[key]) is not type(value) or args[key] != value:
            raise ValueError(f"{role}: unexpected runtime setting {key}")
    return {key: args[key] for key in expected}


def _qsa_guard(x, rank, sample):
    # Global valid tokens, not each TP worker's padded rows entering MoE.
    rows = (14373, 23536)[sample - 1]
    calls = x.get("qsa_full")
    if not isinstance(calls, list) or len(calls) != 10:
        raise ValueError(f"rank {rank} check {sample}: expected ten full-prefill QSA returns")
    for layer, call in zip(range(3, 40, 4), calls):
        if (not isinstance(call, dict) or call.get("layer") != layer
                or call.get("device") != "musa" or call.get("prefix_free") is not True
                or call.get("fp8_compute") is not False or call.get("dtype") != "torch.bfloat16"
                or call.get("kv_dtype") != "torch.bfloat16" or call.get("rows") != rows
                or call.get("q_shape") != [rows, 2, 256] or call.get("topk_shape") != [rows, 2051]):
            raise ValueError(f"rank {rank} check {sample} layer {layer}: unexpected QSA return: {call}")


def guards(folder, arm):
    """Validate both pre-rebalance requests separately from the timed clocks."""
    steps = {}
    for rank in range(8):
        lines = (folder / f"ffn-guard-rank{rank}.jsonl").read_bytes().splitlines()
        if len(lines) != 2:
            raise ValueError(f"rank {rank}: missing FFN guard")
        for i, line in enumerate(lines, 1):
            x = json.loads(line)
            if (x["run"] != "q4f6" + arm.lower() or x["rank"] != rank or x["world"] != 8
                    or x.get("epoch") != 0 or x["arm"] != "ffn_guard" or x["sample"] != i
                    or "invalid" in x or "ffn_invalid" in x or len(x["ffn"]) != 40
                    or steps.setdefault(i, x["step"]) != x["step"]):
                raise ValueError(f"rank {rank}: invalid pre-rebalance guard")
            _qsa_guard(x, rank, i)
            for layer, row in enumerate(x["ffn"]):
                if (not row or "invalid" in row or row["runner"] != "triton"
                        or not row["runner_returned"] or not row["dispatch_routes"]
                        or not row["block_size_m"] or len(row["block_size_m"]) != len(row["chunk_rows"])
                        or any(type(v) is not int or v <= 0 for v in row["block_size_m"])):
                    raise ValueError(f"rank {rank} layer {layer}: FFN guard failed: {row}")
    if steps[2] <= steps[1]:
        raise ValueError("unordered guard steps")


def check(log, arm, layout, pin="", price_sha=""):
    identity(log, arm)
    if arm not in ("A", "D") or "Q4_RVU_INIT" in log or "Q4_RVU " in log:
        raise ValueError("wrong arm or historical RVU loaded")
    digest = hashlib.sha256(layout.read_bytes()).hexdigest()
    ranks = list(range(8))
    # Each worker writes its receipt and newline separately. A complete record
    # can consequently touch another worker's token or timestamp, but a long
    # byte count or digest with the right prefix must not pass.
    end = r"(?=\s|Q4_[A-Z0-9_]+ |\[|$)"
    frozen = re.findall(r"Q4_FROZEN arm=([AD]) epoch=1 rank=(\d+) file_sha256=([0-9a-f]{64}) "
                        r"maps_sha256=([0-9a-f]{64}) p2l_sha256=([0-9a-f]{64})" + end, log)
    if (sorted(int(r) for _, r, *_ in frozen) != ranks
            or any(x != arm or file != digest for x, _, file, *_ in frozen)
            or len({(m,p) for _,_,_,m,p in frozen}) != 1):
        raise ValueError("missing or inconsistent post-rebalance worker layout")
    physical = frozen[0][-1]
    layouts = re.findall(r"Q4_LAYOUT arm=([AD]) epoch=([01]) rank=(\d+) shape=40x280 sha256=([0-9a-f]{64})" + end, log)
    initial = [sha for _, epoch, _, sha in layouts if epoch == "0"]
    if (len(layouts) != log.count("Q4_LAYOUT arm=") or len(set(initial)) != 1
            or sorted(layouts) != [(arm, str(epoch), str(r), sha)
                                   for epoch, sha in enumerate((initial[0], physical)) for r in ranks]):
        raise ValueError("worker did not install expected physical map")
    bound = re.findall(r"Q4_PR1_BOUND (\d+) cpu_search_abi=1 ([0-9a-f]{64}) 6291456" + end, log)
    meters = re.findall(r"Q4_PR1_METER (\d+) ([0-9a-f]{64}) 32" + end, log)
    if (len(meters) != log.count("Q4_PR1_METER") or len(bound) != log.count("Q4_PR1_BOUND")
            or len(frozen) != log.count("Q4_FROZEN")):
        raise ValueError("damaged or extra worker receipt")
    if arm == "A":
        if pin or price_sha or "Q4_PR1_" in log:
            raise ValueError("baseline must have no ProbeEP policy")
    elif (digest != pin or not re.fullmatch("[0-9a-f]{64}", price_sha)
          or sorted(bound) != [(str(r), price_sha) for r in ranks]
          or sorted(int(r) for r, _ in meters) != ranks or len({h for _,h in meters}) != 1):
        raise ValueError("D must replay pinned A and enable PR1 with one verified price table")
    return dict(arm=arm, runtime=runtime(log), file_sha256=digest, maps_sha256=frozen[0][-2],
                physical_sha256=physical, bound_ranks=len(bound), price_sha256=price_sha,
                calibration_sha256=meters[0][1] if meters else "")
