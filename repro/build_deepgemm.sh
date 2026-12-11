#!/usr/bin/env bash
set -euo pipefail

if [[ $# != 1 || -e $1 || -L $1 ]]; then
    printf 'Usage: %s NEW_BUILD_DIRECTORY\n' "$0" >&2
    exit 2
fi

scripts=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
commit=c4fff681773702083839d6573b8d0b6a4532aa5d
python_bin=${PYTHON_BIN:-python3}
"$python_bin" -c 'import torch, setuptools, wheel'
if [[ -n ${CUDA_HOME:-} ]]; then
    export PATH="$CUDA_HOME/bin:$PATH"
fi
nvcc --version
mkdir -p -- "$1"
work=$(cd -- "$1" && pwd)
git clone --no-checkout https://github.com/shifangx/DeepGEMM.git "$work/source"
git -C "$work/source" checkout --detach "$commit"
git -C "$work/source" submodule update --init --recursive
git -C "$work/source" apply "$scripts/deepgemm-cuda129-include.patch"
(
    cd -- "$work/source"
    DG_FORCE_BUILD=1 "$python_bin" setup.py bdist_wheel --dist-dir "$work/wheels"
)
"$python_bin" -m pip install --no-deps "$work"/wheels/deep_gemm-*.whl
"$python_bin" -c 'from deep_gemm.mega.bf16_latent import sm90_bf16_mega_moe_latent'
