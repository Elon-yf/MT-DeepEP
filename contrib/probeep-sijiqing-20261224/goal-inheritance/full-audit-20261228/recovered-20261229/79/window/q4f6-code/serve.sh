#!/usr/bin/env bash
# Private f6ade2cf Prefill only. The existing Decode and router stay separate.
set -euo pipefail
fail() { echo "q4f6: $*" >&2; exit 2; }
[[ ${1:-} == prefill && $# -le 2 ]] || fail "usage: bash serve.sh prefill [start|check]"
action=${2:-start}
[[ $action == start || $action == check ]] || fail "unknown action"
root=/data/10.121.37.13/yf-moe/lab/qwen4-replay-20261218/f6window
model=/data/10.121.37.13/yf-moe/lab/qwen4-replay-20261218/q4exp-view
code=$(dirname -- "$(realpath -- "$0")")
test -s "$model/config.json"
test -s "$model/tokenizer_config.json"
export OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export HF_HOME=/tmp/yf-q4-prefill/hf HF_MODULES_CACHE=/tmp/yf-q4-prefill/modules
export MCCL_SOCKET_IFNAME=bond0 GLOO_SOCKET_IFNAME=bond0 MCCL_MAX_NCHANNELS=16
export TVM_FFI_MUSA_ARCH_LIST=31 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export SGLANG_MUSA_PIN_MEMORY=1 SGLANG_SET_CPU_AFFINITY=1
export SGLANG_MUSA_DEEPEP_PREFILL_ONLY=1 SGLANG_HEALTH_CHECK_TIMEOUT=40
export SGLANG_MUSA_DISABLE_QSA=0 SGLANG_FORCE_DSV41_CONFIG=0
export SGLANG_MUSA_QSA_MIXED_PREFILL=0 SGLANG_MUSA_QSA_ALL_VISIBLE_TILELANG=1
export SGLANG_MUSA_QSA_PREFILL_FP8_COMPUTE=0
export SGLANG_MUSA_QSA_PREFILL_SORT_INDICES=0
ib=$(grep -lE '200 Gb|400 Gb' /sys/class/infiniband/*/ports/*/rate | cut -d/ -f5 | sort -Vu | paste -sd, -)
[[ -n $ib ]] || fail "no 200/400 Gb IB device"

# deepseek_temporal is absent from this image's EplbAlgorithm enum. Keep the
# per-step tensor in its native non-hierarchical deepseek_vec implementation.
args=(--model-path "$model" --served-model-name Qwen4-35B-A3B --trust-remote-code --device musa
  --tp-size 8 --ep-size 8 --dtype bfloat16
  --disable-overlap-schedule --disable-radix-cache --disable-shared-experts-fusion --moe-runner-backend triton
  --mem-fraction-static 0.80 --chunked-prefill-size 65536 --context-length 65536 --max-total-tokens 2359296
  --max-running-requests 64 --watchdog-timeout 3600 --random-seed 42
  --moe-a2a-backend deepep --deepep-mode normal --deepep-dispatcher-output-dtype bf16
  --host 0.0.0.0 --port 25586 --disaggregation-mode prefill --disaggregation-transfer-backend mooncake
  --disaggregation-bootstrap-port 9198 --disaggregation-ib-device "$ib"
  --enable-eplb --ep-num-redundant-experts 24 --ep-dispatch-algorithm dynamic
  --eplb-algorithm deepseek_vec --eplb-rebalance-num-iterations 330
  --expert-distribution-recorder-buffer-size 330 --expert-distribution-recorder-mode stat
  --max-prefill-tokens 65536)

if [[ $action == check ]]; then
  # Check the unmodified image parser and local model without enabling a run.
  export MUSA_VISIBLE_DEVICES=''
  exec python -B -c 'import argparse, sys
from sglang.srt.server_args import ServerArgs
from sglang.srt.eplb.eplb_algorithms import compute_algorithm
from sglang.srt.utils.hf_transformers.common import AutoConfig
from sglang.srt.layers.attention.qsa.config import get_active_qsa_profile
from transformers import AutoTokenizer
parser = argparse.ArgumentParser(allow_abbrev=False)
ServerArgs.add_cli_args(parser)
a = parser.parse_args(sys.argv[1:])
assert compute_algorithm(a.eplb_algorithm, None, 1).name == "deepseek_vec"
cfg = AutoConfig.from_pretrained(a.model_path, trust_remote_code=True, local_files_only=True)
t = cfg.text_config
assert (t.hidden_size, t.num_experts, t.num_experts_per_tok, t.num_hidden_layers, t.hc_lowrank) == (2048, 256, 8, 40, 256)
assert get_active_qsa_profile(cfg).variant == "compressed"
tok = AutoTokenizer.from_pretrained(a.model_path, trust_remote_code=True, local_files_only=True)
assert tok.apply_chat_template([dict(role="user", content="123")], tokenize=True, enable_thinking=False, add_generation_prompt=True)
print(a.model_path, a.eplb_algorithm, "cli-check-ok")' "${args[@]}"
fi

case "${Q4_ARM:-}:${Q4_PROBEEP:-}" in
  A:0) run=q4f6a ;;
  D:1) run=q4f6d ;;
  *) fail "require Q4_ARM:Q4_PROBEEP = A:0 or D:1" ;;
esac
[[ ${SGLANG_EPLB_MANUAL_ONCE:-} == 1 ]] || fail "need one-shot EPLB"
[[ ${Q4CLOCK_RUN:-} == "$run" && ${Q4CLOCK_DIR:-} == "$root/$run-data" &&
   ${Q4CLOCK_ARM_FILE:-} == "$Q4CLOCK_DIR/arm" &&
   ${Q4CLOCK_LIMIT:-} == 4 && ${Q4CLOCK_MIN_ROWS:-} == 1024 ]] || fail "unexpected clock settings"
[[ ${Q4_LAYOUT_FILE:-} == "$root/q4f6a-data/layout.npz" ]] || fail "wrong A layout path"
if [[ $Q4_ARM == D ]]; then
  [[ ${Q4_PRICES:-} == "$Q4CLOCK_DIR/prices.json" &&
     ${Q4_LAYOUT_SHA256:-} =~ ^[0-9a-f]{64}$ && ${Q4_PRICES_SHA256:-} =~ ^[0-9a-f]{64}$ ]] ||
    fail "D requires a pinned A layout and price table"
  printf '%s  %s\n' "$Q4_LAYOUT_SHA256" "$Q4_LAYOUT_FILE" "$Q4_PRICES_SHA256" "$Q4_PRICES" |
    sha256sum --check --strict -
else
  [[ -z ${Q4_LAYOUT_SHA256:-} && -z ${Q4_PRICES:-} && -z ${Q4_PRICES_SHA256:-} &&
     ! -e $Q4_LAYOUT_FILE ]] || fail "A requires a new layout and no D inputs"
fi
test -s "$code/sitecustomize.py"
test -s "$code/gain_patch.py"
export Q4_IMAGE_PORT=f6ade2cf YF_Q4_PREFILL_EPLB=1
export PYTHONPATH="$code${PYTHONPATH:+:$PYTHONPATH}"
export MUSA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
echo "role=prefill arm=$Q4_ARM probeep=$Q4_PROBEEP image=$Q4_IMAGE_PORT run=$run model=$model ib=$ib"
exec python -u -m sglang.launch_server "${args[@]}"
