# ProbeEP on MUSA

ProbeEP is an opt-in integration for SGLang normal prefill. It uses this repository's normal dispatch and combine with block-FP8 DeepGEMM. A current-layer routing histogram and a calibrated cost model decide whether to serve an expert at home, reuse a ready replica, or copy an immutable weight into a replica slot. The route can reference a new slot only after the copy is ready. Decode remains on the configured SGLang backend. Importing `deep_ep` does not enable ProbeEP.

## Build and launch

Start with a working MUSA SGLang installation, including Torch-MUSA, TorchADA, MATE/DeepGEMM, and the MUSA SGLang kernels. Install MT-DeepEP **from this checkout** using the [repository build instructions](../../README_CN.md). The normal runner adapter targets the MiMo-V2.5 MUSA SGLang implementation used for calibration. It verifies the installed runner before replacing its contiguous GEMM and post-permute methods. A runner mismatch is an unsupported SGLang revision: port and test those two hooks before use. This integration is not a plugin for arbitrary upstream SGLang versions.

Build the separate planner and shared-memory MIN library on each prefill node. Use the same Python interpreter as SGLang and the appropriate compiler, SDK and architecture for S5000. The default planner specializes for EP8, TopK8, 256 experts, 16 replica slots and up to 4096 tokens per rank. It does not replace `deep_ep_cpp`.

```bash
cd integrations/probeep
make -C native PYTHON=python3
PYTHONPATH="$PWD" python3 -c 'import torch_musa, probeep_sglang_mimo_cpp as p; print(p.get_planner_config())'
PYTHONPATH="$PWD" python3 tests/check_planner.py
```

For example, on one eight-GPU prefill node with a compatible MiMo checkpoint:

```bash
python3 launch.py --probeep --model-path "$MODEL_PATH" --trust-remote-code \
  --device musa --quantization fp8 --dtype bfloat16 --page-size 64 \
  --tp-size 8 --ep-size 8 --dp-size 2 --enable-dp-attention --moe-dense-tp-size 1 \
  --moe-a2a-backend deepep --deepep-mode normal --deepep-config "$PWD/profiles/deepep.json" \
  --moe-runner-backend deep_gemm --disable-shared-experts-fusion \
  --attention-backend fa3 --prefill-attention-backend fa3 \
  --chunked-prefill-size -1 --context-length 4096 --disable-overlap-schedule \
  --disaggregation-mode prefill --disaggregation-transfer-backend mooncake
```

Set the network interface, rendezvous, router and separate low-latency decode service according to your deployment. Use `--baseline` in place of `--probeep` to run with identical model arguments and no ProbeEP forward hook. The default uses model routes. For **synthetic correctness and performance tests only**, put `--test-skew 0` (balanced) or `--test-skew 100` (concentrated) immediately after the mode in **both** arms. This overrides expert selection and is inappropriate for evaluating model quality. The launcher does not start a benchmark control listener.

The EP8 default uses `profiles/s5000-ep8.json` with a four-use admission horizon. The FP8 bank exposes only home rows to the checkpoint loader. When its postprocessor changes the storage, bank preparation uses the ordinary post-load allocation. Unsupported inputs must not be forced through direct-prefix allocation.

For production, leave `--test-skew` unset. A `fake` dispatcher selected by the final SGLang configuration (including YAML) is rejected without that explicit test option. The planner capacity applies to the post-padding **batch rows per rank**, not to the length of an individual request. If a batch exceeds the compiled capacity on any EP rank, the group runs that layer on the native home experts without changing its logical routing.

### Experimental persistent EP8 placement

For a **test prefill worker** using the single-node configuration above, set
`PROBEEP_EP8_RESIDENT_SPLIT=1 PROBEEP_NORMAL_ADMISSION_HORIZON=64` on all
eight ranks before launch. This selects a different policy, not a new default.
The horizon is measured in eligible batches in a size bucket, not requests or
seconds. It controls copy amortization and reassessment, not a guarantee that a
hotspot will last that long. Leave both overrides unset to restore the default
policy on restart; use `--baseline` for the unhooked reference.

This path requires the registered 256-expert, Top8 normal FP8 model with
immutable weights and the default `PROBEEP_FUSED_NORMAL_ROUTES=1`.
Set `PROBEEP_MUSA_REPLICA_SLOTS` to 6, 8, 12 or 16 (default) on all ranks
before loading. Smaller banks leave more memory for KV cache but cap the
number of experts a destination can host per layer. This option changes
the physical stride of the resident map, not the compiled counts planner.
The policy samples original routes and actual padded work, confirms
proposed moves on a second observation, then
stages rank pairs across batches. The committed map supplies one
candidate destination per expert for the current Top8 IDs. The native
owner-group guard can still retain a token at home. For both new and
resident maps, count a sampled token once per receiving rank, even when it
uses several experts on that rank. Reject moves that would raise the sampled
receive peak. This bounds neither traffic on later batches nor elapsed time.
An exact resident hit pays no new copy cost, but the entire map must still
pass the receive and compute checks. After staging, padded counts cannot
recover the exact unsplit workload. The policy discounts at most one tile
per possible split expert when estimating the original peak. After the full
observation, only proposed layers need confirmation and newly staged layers
need a post-copy check. A failed confirmation waits until the next audit
instead of keeping all layers in sampling mode. Short batches
below the profile crossover use the original FFN after the root vote, with
receive-buffer protection.
Do not combine with synthetic skew, cross-server moves or another prefetcher.

The experimental six-slot bank reserves 25% less replica storage than eight
slots, not 25% less total model memory. A source can use two receivers for
different experts. Each receiver serves just one source and cannot itself
send replicas. When a token needs experts from the same source on different
receivers, that entire group stays at home. The planner prices the reduction
in the maximum padded rank load against all copies, including both receivers.
Wider banks retain the original one-to-one matching. Validate six slots on
the target device before rollout. Storage savings alone do not establish TTFT.

For MAX_LEN DP-attention prefill, the policy prices the original global
token count per EP rank, while the planner capacity check still uses padded
rows. An originally idle DP group can receive a fabricated request during
padding. If its original token count and batch size were both zero and its
original mode was IDLE, the group sends no local expert routes for that
request. For a shorter active group, only the padding beyond the original
token count on each verified contiguous attention-TP shard is masked.
Every rank still runs dispatch, remote expert work and combine. The eight
ranks must agree on the original length of every DP group before masking.
Missing or inconsistent layout evidence keeps the original routes. Real
tokens retain their TopK. The writer requires EP rank order to match the
entire eight-rank world, not a subgroup.

In the single-node EP8 experiment, a private Gloo group and a single MUSA
writer stream prepare replicas. A first observation may stage **one** unused
layer, never evicting a resident map. A second observation is still needed
to admit a new route. A miss can consume bandwidth and slots; it must not
redirect tokens. An already resident map may be reused across buckets if
the full map passes the new batch's cost check. A confirmed replacement
withdraws the layer from every bucket and waits for previous readers on the
writer thread. While a write is pending, that layer runs native. Only an
all-rank ready vote at a later batch boundary permits routing; writer failures
stop the experiment. This does not support online weight updates.

The same private queue gathers and prices the last complete sample after
all ranks agree on its validity. While learning is in flight, the foreground
uses only previously admitted routes and leaves the sample buffers untouched.
A batch disagreement invalidates an outstanding result. Group creation is a
one-time foreground cost; pricing and the sample's device fence are not.

Each receiver imports one contiguous span per source and weight or scale
component. Only explicitly requested experts in that span may be copied. All ranks
must use the same IPC protocol. When a layer exhausts a rank's transfer
budget, other layers can use spare endpoints in the same round. Pending
layers keep their priority. Each round is limited to four layers and 16
expert transfers per endpoint.

`SGLANG_EP8_ROUTE_SAMPLE` reports the median across observed layers of
peak-to-mean expert counts (sampled logical IDs) and rank loads (padded
receive counts). These describe only sampled forwards.
Check `SGLANG_EP8_RESIDENT_FILL` for speculative vs confirmed submissions,
`SGLANG_EP8_RESIDENT_COMMIT` for copies and `writer_us` (rank-zero host
transaction time, not foreground latency or routing admission), and `SGLANG_EP8_RESIDENT_STEP`
for sampling and active layers. Report startup and staging separately from
steady state. An active layer count alone is not a speedup or correctness
test. Compare identical requests with fixed decode, including output quality,
TTFT tails and time to recover the staging cost before rollout.

## Multi-node prefill

For two eight-GPU nodes, build the planner with `NUM_NODES=2 DEEPEP_RANKS_PER_SERVER=8 make -C native` on each node. Set `DEEPEP_RANKS_PER_SERVER=8 PROBEEP_CROSS_SERVER_MIGRATION=1` on **all** prefill ranks. Launch with `--nnodes 2`, the correct `--node-rank` and `--dist-init-addr`, and TP/EP sizes matching the resulting world of 16. This selects the Python placement plan, derived destinations, direct peer transfer and the world-16 profile. `PROBEEP_NORMAL_ADMISSION_PROFILE` and `PROBEEP_NORMAL_HOT_GATE_TABLE` can override the calibration files. A run should establish rank agreement, actual weight bytes, ready publication, and consumption of the new placement. Merely starting both nodes is not a migration test.

## Validation

```bash
make -C native ../host_vote.so
PYTHONPATH="$PWD" OMP_NUM_THREADS=1 python3 -m pytest -q probeep_runtime tests/test_launch_config.py
PYTHONPATH="$PWD" python3 tests/check_host_min.py
```

The CPU suite covers admission, rejection, reuse, bank aliases, and a loopback Gloo test which publishes payloads and checks resulting expert contributions. It does not exercise MUSA kernels or a physical inter-node link. For MUSA peer IPC, run `torchrun --standalone --nproc-per-node=2 tests/test_peer_weights.py` from the repository root. A serving acceptance run must also exercise real requests, validate first tokens and observe committed replica use.

For a business replay, keep the decode process, sampling settings, input IDs and request schedule fixed. Compare a stock DeepEP prefill service against `--probeep`, both using the model's own router. `--baseline` is an adapter comparison, not a pristine stock service. Verify home execution, the first transfer and subsequent consumption of the resident replica separately; a successful HTTP response or zero copied bytes alone does not prove reuse.

For the two-node FP8 publication check, launch `tests/check_publish_bank.py` with `torchrun` on eight ranks per node from this directory. Pass `--publish-bank-env --candidate-root "$PWD" --output <new-output-prefix>` to check the copied weights and scales. Use `--publish-drain-env` instead to check that publication completes before the next collective while unrelated device work remains queued. This fixture supplies the placement plan; it does not measure admission or serving latency.

`normal_runner.py.in` contains two adapted SGLang runner functions for installation in the original module namespace; see [the SGLang license](LICENSE-SGLang). The runtime build requires no serialized model weights, deployment archives or precompiled ProbeEP objects from this repository.
