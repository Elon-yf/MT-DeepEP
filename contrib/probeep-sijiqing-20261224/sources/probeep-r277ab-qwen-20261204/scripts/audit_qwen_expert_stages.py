"""Check L0 dispatch/FFN/Combine evidence against a float32 FFN oracle."""

import argparse
import json
from pathlib import Path
import zlib

import torch

from audit_qwen_gate_stages import difference, read_tensor


def analyze(prepared, job, report, original_job, original_prepared=None):
    torch.set_num_threads(2)
    workload = json.loads(prepared.read_bytes())
    assert workload["expert_stages"] and workload["gate_stages"]
    sampled = []
    first = {}
    requests = workload["requests"]
    indices = workload.get("stage_indices", range(len(requests)))
    origins = ({r.get("original_index", r["index"]): r["index"]
                for r in json.loads(original_prepared.read_bytes())["requests"]}
               if original_prepared is not None else {i: i for i in indices})
    for i in indices:
        request = requests[i]
        idx = request["index"]
        original_idx = request.get("original_index", idx)
        for rank, position in enumerate((0, (len(request["input_ids"]) + 1) // 2)):
            name = f"gate-stages-{idx:02d}-rank{rank}.json.zlib"
            sample = json.loads(zlib.decompress((job / name).read_bytes()))
            previous = origins[original_idx] if original_prepared is not None else idx
            old_name = f"gate-stages-{previous:02d}-rank{rank}.json.zlib"
            baseline = json.loads(zlib.decompress((original_job / old_name).read_bytes()))
            assert (idx, rank, position) == (sample["index"], sample["rank"], sample["position"])
            record = sample["expert_0"]
            bf16 = record["bf16"]
            if not rank:
                first[idx] = sample
            peers = record["peers"]
            routes = [route for peer in peers for route in peer.get("routes", [])]
            if len(routes) != 8:
                raise ValueError(f"unexpected sampled expert count: {(idx, rank, len(routes))}")
            row = dict(index=idx, rank=rank, position=position,
                       original_index=original_idx, dispatch_slots=record["slots"],
                       source_transfers=record["source_transfers"],
                       receive_exact=all(x["receive_matches"] for x in peers),
                       packed_exact=all(x["input_exact"] for x in routes),
                       gemm_max_relative_l2=max(x["gemm_error"] for x in routes),
                       reduce_max_relative_l2=max(x.get("reduce_error", 0) for x in peers),
                       combine_relative_l2=record["combine_error"],
                       physical_ffn_relative_l2=record["physical_ffn_error"],
                       home_ffn_relative_l2=record["home_ffn_error"],
                       physical_vs_home_relative_l2=record["physical_vs_home_error"],
                       reconstruction_relative_l2=record["actual_add_error"],
                       oracle_to_live_entry_relative_l2=record["oracle_add_error"],
                       same_gate_input_0=sample["bf16"]["gate_input_0"] == baseline["bf16"]["gate_input_0"],
                       same_online_entry_1=sample["bf16"]["entry_1"] == baseline["bf16"]["entry_1"],
                       same_online_gate_1=set(sample["logical_1"]) == set(baseline["logical_1"]),
                       ffn_norm=read_tensor(bf16["actual_ffn_0"], 2048).float().norm().item(),
                       reference_ffn_norm=read_tensor(bf16["home_ffn_0"], 2048).float().norm().item())
            sampled.append(row)
    prefix_pairs = []
    for left, a in first.items():
        for right, b in first.items():
            if left >= right or requests[left]["input_ids"][0] != requests[right]["input_ids"][0]:
                continue
            ea, eb = a["expert_0"]["bf16"], b["expert_0"]["bf16"]
            compare = lambda x, y: difference(read_tensor(x, 2048), read_tensor(y, 2048))
            prefix_pairs.append(dict(original_indices=[requests[i].get("original_index", i) for i in (left, right)],
                                     gate_input_0=compare(a["bf16"]["gate_input_0"], b["bf16"]["gate_input_0"]),
                                     residual_0=compare(ea["residual_0"], eb["residual_0"]),
                                     actual_ffn_0=compare(ea["actual_ffn_0"], eb["actual_ffn_0"]),
                                     oracle_ffn_0=compare(ea["home_ffn_0"], eb["home_ffn_0"]),
                                     actual_entry_1=compare(a["bf16"]["entry_1"], b["bf16"]["entry_1"]),
                                     oracle_entry_1=compare(ea["oracle_entry_1"], eb["oracle_entry_1"])))
    if not prefix_pairs:
        raise ValueError("no matched prefix pairs")
    result = dict(sampled_rows=sampled, matched_prefix=prefix_pairs)
    with report.open("x") as out:
        json.dump(result, out, indent=2)
        out.write("\n")
    print(json.dumps(result))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("prepared", "job", "report", "original_job"):
        cli.add_argument(name, type=Path)
    cli.add_argument("--original-prepared", type=Path)
    analyze(**vars(cli.parse_args()))
