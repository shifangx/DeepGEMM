#!/usr/bin/env bash
set -euo pipefail

if [[ $# != 2 || -e $2 || -L $2 ]]; then
    printf 'Usage: %s MODEL_CONFIG_DIRECTORY NEW_OUTPUT_DIRECTORY\n' "$0" >&2
    exit 2
fi

scripts=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
model=$(cd -- "$1" && pwd)
test -f "$model/config.json"
python_bin=${PYTHON_BIN:-python3}
nsys_bin=${NSYS_BIN:-nsys}
"$nsys_bin" --version
"$python_bin" - <<'PY'
import torch
from deep_gemm.mega.bf16_latent import sm90_bf16_mega_moe_latent
from vllm.model_executor.models.iquest_moe_m2_v10 import M2MoE

if torch.cuda.device_count() != 8:
    raise SystemExit("Expose exactly eight GPUs with CUDA_VISIBLE_DEVICES.")
if any(torch.cuda.get_device_capability(i) != (9, 0) for i in range(8)):
    raise SystemExit("Hopper SM90 GPUs are required.")
PY

export OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
export VLLM_BATCH_INVARIANT=0 VLLM_ISA_TP_SHARD=1 VLLM_ISA_IC1_BATCH_ATTN=1 VLLM_TP_INDEXER=1
export VLLM_ENABLE_V1_MULTIPROCESSING=0
export IQUEST_PROFILE_DEEPGEMM_COMMIT=c4fff681773702083839d6573b8d0b6a4532aa5d
export FULL_NSYS_TRACE=${FULL_NSYS_TRACE:-0}

capture=(--capture-range=cudaProfilerApi --capture-range-end=stop)
if [[ $FULL_NSYS_TRACE == 1 ]]; then
    capture=(--capture-range=none)
fi
mkdir -p -- "$2"
out=$(cd -- "$2" && pwd)
"$nsys_bin" profile --trace=cuda,nvtx --sample=none --cpuctxsw=none \
    "${capture[@]}" --cuda-memory-usage=false --force-overwrite=false --output="$out/sp" \
    "$python_bin" -m torch.distributed.run --standalone --nproc-per-node=8 \
    "$scripts/profile_8k_sp_ep8.py" "$model" "$out/sp" sp --tp 8 --deepgemm \
    > "$out/sp.log" 2>&1
"$nsys_bin" export --type=sqlite --output="$out/sp.sqlite" "$out/sp.nsys-rep"
