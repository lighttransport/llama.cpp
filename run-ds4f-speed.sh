#!/bin/bash

set -u

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)

export DS4F_MODEL_QUANT="${DS4F_MODEL_QUANT:-full-mxfp4}"
export DS4F_DEVICE="${DS4F_DEVICE:-ROCm0}"
export DS4F_SPLIT_MODE="${DS4F_SPLIT_MODE:-none}"
export DS4F_CONTEXT_PROFILE="${DS4F_CONTEXT_PROFILE:-4k-speed}"
export DS4F_SERVER_BIN="${DS4F_SERVER_BIN:-$SCRIPT_DIR/build-codex-hetero-dev2/bin/llama-server}"
export DS4F_FIT_PARAMS_BIN="${DS4F_FIT_PARAMS_BIN:-$SCRIPT_DIR/build-codex-hetero-dev2/bin/llama-fit-params}"
export DS4F_ROCM_ROOT="${DS4F_ROCM_ROOT:-/opt/rocm/core-7.14}"
export DS4F_N_CPU_MOE="${DS4F_N_CPU_MOE:-48}"
export DS4F_FIT_TARGET="${DS4F_FIT_TARGET:-1024}"
export DS4F_THREADS="${DS4F_THREADS:-12}"
export DS4F_THREADS_BATCH="${DS4F_THREADS_BATCH:-$DS4F_THREADS}"
export DS4F_BATCH_SIZE="${DS4F_BATCH_SIZE:-512}"
export DS4F_UBATCH_SIZE="${DS4F_UBATCH_SIZE:-128}"

exec "$SCRIPT_DIR/run-ds4f.sh" "$@"
