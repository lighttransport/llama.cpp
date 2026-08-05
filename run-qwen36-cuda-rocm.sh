#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

model_path="${QWEN36_MODEL:-/mnt/disk1/models/qwen36/27b/Qwen3.6-27B-Fable-Fus-711-UnHeretic-NM-DAU-NEO-MAX-NEO-Q5_K_M.gguf}"
build_dir="${QWEN36_BUILD_DIR:-${script_dir}/build-codex-hetero-dev2}"
server_bin="${build_dir}/bin/llama-server"

if [[ ! -r "${model_path}" ]]; then
    printf 'model not readable: %s\n' "${model_path}" >&2
    exit 1
fi

if [[ ! -x "${server_bin}" ]]; then
    printf 'llama-server not executable: %s\n' "${server_bin}" >&2
    exit 1
fi

# The HIP backend is linked into the combined build and needs the ROCm runtime
# libraries even when the selected devices are CUDA plus ROCm.
export LD_LIBRARY_PATH="/opt/rocm/core-7.14/lib:/opt/rocm/core-7.14/lib64${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"

# 128K is a standard, tested safe default; 162816 is the largest tested value
# with the default serving batch sizes on this pair of GPUs.
exec "${server_bin}" \
    --model "${model_path}" \
    --host "${QWEN36_HOST:-127.0.0.1}" \
    --port "${QWEN36_PORT:-8080}" \
    --device "${QWEN36_DEVICES:-CUDA0,ROCm0}" \
    --gpu-layers "${QWEN36_GPU_LAYERS:-99}" \
    --tensor-split "${QWEN36_TENSOR_SPLIT:-0.5,0.5}" \
    --ctx-size "${QWEN36_CTX_SIZE:-131072}" \
    --parallel "${QWEN36_PARALLEL:-1}" \
    --batch-size "${QWEN36_BATCH_SIZE:-512}" \
    --ubatch-size "${QWEN36_UBATCH_SIZE:-128}" \
    --flash-attn "${QWEN36_FLASH_ATTN:-on}" \
    --reasoning "${QWEN36_REASONING:-off}" \
    --no-webui \
    "$@"
