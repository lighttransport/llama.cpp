#!/bin/bash

set -u
#
#MODEL="/mnt/disk01/models/gemma4/31b-qat/gemma-4-31B_q4_0-it.gguf"
#MODEL="/mnt/disk01/models/gemma4/12b/gemma-4-12B-it-qat-UD-Q4_K_XL.gguf"
MODEL_QUANT="${DS4F_MODEL_QUANT:-q3}"
MODEL_FAMILY="ds4f"
MODEL_ALIAS_DEFAULT="ds4f-$MODEL_QUANT"
if [[ -n "${DS4F_MODEL:-}" ]]; then
    MODEL="$DS4F_MODEL"
else
    case "$MODEL_QUANT" in
        q2)
            MODEL="/mnt/disk1/models/ds4f/DeepSeek-V4-Flash-UD-IQ2_M-00001-of-00003.gguf"
            ;;
        q3)
            MODEL="/mnt/disk1/models/ds4f/DeepSeek-V4-Flash-UD-IQ3_XXS-00001-of-00004.gguf"
            ;;
        full-mxfp4)
            MODEL="/mnt/disk2/models/ds4f-0731-gguf/ds4f-256x8.4B-0731-MXFP4_MOE-00001-of-00018.gguf"
            MODEL_ALIAS_DEFAULT="ds4f-full-mxfp4"
            ;;
        q3-k-m)
            MODEL="/mnt/disk2/models/ds4f-0731-q3-k-m/ds4f-256x8.4B-0731-Q3_K_M-00001-of-00018.gguf"
            MODEL_ALIAS_DEFAULT="ds4f-q3-k-m"
            ;;
        laguna-iq3)
            MODEL="/mnt/disk1/models/laguna-s21/Laguna-S-2.1-UD-IQ3_S.gguf"
            MODEL_FAMILY="laguna"
            MODEL_ALIAS_DEFAULT="laguna-iq3"
            ;;
        laguna-q5)
            MODEL="/mnt/disk1/models/laguna-s21/Laguna-S-2.1-UD-Q5_K_S-00001-of-00003.gguf"
            MODEL_FAMILY="laguna"
            MODEL_ALIAS_DEFAULT="laguna-q5"
            ;;
        *)
            echo "Unknown DS4F_MODEL_QUANT '$MODEL_QUANT'; use q2, q3, full-mxfp4, q3-k-m, laguna-iq3, or laguna-q5" >&2
            exit 1
            ;;
    esac
fi
if [[ "$MODEL_QUANT" == laguna-* ]]; then
    MODEL_FAMILY="laguna"
    MODEL_ALIAS_DEFAULT="$MODEL_QUANT"
fi
#MMMODEL="/mnt/disk01/models/gemma4/12b/mmproj-BF16.gguf"
#MODEL="/mnt/disk01/models/qwen36/27b/Qwen3.6-27B-UD-IQ2_M.gguf"

# Server parameters
HOST="${DS4F_HOST:-127.0.0.1}"
PORT="${DS4F_PORT:-8080}"
DEVICE="${DS4F_DEVICE:-CUDA0}"
MODEL_ALIAS="${DS4F_MODEL_ALIAS:-$MODEL_ALIAS_DEFAULT}"
CONTEXT_PROFILE="${DS4F_CONTEXT_PROFILE:-32k-agent}"
if [[ -n "${DS4F_SPLIT_MODE:-}" ]]; then
    SPLIT_MODE="$DS4F_SPLIT_MODE"
elif [[ "$DEVICE" == *,* ]]; then
    SPLIT_MODE="layer"
else
    SPLIT_MODE="none"
fi
TENSOR_SPLIT="${DS4F_TENSOR_SPLIT:-}"
N_CPU_MOE="${DS4F_N_CPU_MOE:-}"
SWA_FULL=0
AGENT_TEMPLATE=0
case "$CONTEXT_PROFILE" in
    16k-agent)
        CONTEXT_SIZE=16384
        N_GPU_LAYERS=26
        FIT_TARGET=7168
        AGENT_TEMPLATE=1
        ;;
    32k-agent)
        CONTEXT_SIZE=32768
        N_GPU_LAYERS=28
        FIT_TARGET=7168
        AGENT_TEMPLATE=1
        ;;
    64k-agent)
        CONTEXT_SIZE=65536
        N_GPU_LAYERS=16
        FIT_TARGET=5120
        AGENT_TEMPLATE=1
        ;;
    128k-agent)
        CONTEXT_SIZE=131072
        N_GPU_LAYERS=16
        FIT_TARGET=5120
        AGENT_TEMPLATE=1
        ;;
    192k-agent)
        CONTEXT_SIZE=196608
        N_GPU_LAYERS=16
        FIT_TARGET=5120
        AGENT_TEMPLATE=1
        ;;
    256k)
        CONTEXT_SIZE=262144
        N_GPU_LAYERS=16
        FIT_TARGET=5120
        ;;
    409k)
        CONTEXT_SIZE=409600
        N_GPU_LAYERS="all"
        FIT_TARGET=4608
        ;;
    1m)
        CONTEXT_SIZE=1048576
        N_GPU_LAYERS="all"
        FIT_TARGET=4608
        ;;
    4k-speed)
        CONTEXT_SIZE=4096
        N_GPU_LAYERS="all"
        FIT_TARGET=1024
        ;;
    *)
        echo "Unknown DS4F_CONTEXT_PROFILE '$CONTEXT_PROFILE'; use 4k-speed, 16k-agent, 32k-agent, 64k-agent, 128k-agent, 192k-agent, 256k, 409k, or 1m" >&2
        exit 1
        ;;
esac
if [[ -n "${DS4F_CONTEXT_SIZE:-}" ]]; then
    [[ "$DS4F_CONTEXT_SIZE" =~ ^[1-9][0-9]*$ ]] || {
        echo "Invalid DS4F_CONTEXT_SIZE '$DS4F_CONTEXT_SIZE'; use a positive integer" >&2
        exit 1
    }
    CONTEXT_SIZE="$DS4F_CONTEXT_SIZE"
fi
if [[ -n "${DS4F_FIT_TARGET:-}" ]]; then
    [[ "$DS4F_FIT_TARGET" =~ ^[1-9][0-9]*$ ]] || {
        echo "Invalid DS4F_FIT_TARGET '$DS4F_FIT_TARGET'; use a positive integer" >&2
        exit 1
    }
    FIT_TARGET="$DS4F_FIT_TARGET"
fi
if [[ "$MODEL_FAMILY" == laguna ]]; then
    AGENT_TEMPLATE=0
fi
if [[ -n "${DS4F_GPU_LAYERS:-}" ]]; then
    [[ "$DS4F_GPU_LAYERS" =~ ^[0-9]+$|^all$ ]] || {
        echo "Invalid DS4F_GPU_LAYERS '$DS4F_GPU_LAYERS'; use a non-negative integer or all" >&2
        exit 1
    }
    N_GPU_LAYERS="$DS4F_GPU_LAYERS"
fi
SWA_ARGS=()
(( SWA_FULL == 0 )) || SWA_ARGS+=(--swa-full)
THREADS="${DS4F_THREADS:-12}"
THREADS_BATCH="${DS4F_THREADS_BATCH:-$THREADS}"
BATCH_SIZE="${DS4F_BATCH_SIZE:-512}"
UBATCH_SIZE="${DS4F_UBATCH_SIZE:-128}"
CTX_CHECKPOINTS=16
CHECKPOINT_MIN_STEP=512
HOST_RESERVE_MIB=16384
MAX_SWAP_USED_MIB=8192
CACHE_TYPE_K="q8_0"
CACHE_TYPE_V="q8_0"
if [[ -n "${DS4F_CACHE_TYPE_K:-}" ]]; then
    CACHE_TYPE_K="$DS4F_CACHE_TYPE_K"
fi
if [[ -n "${DS4F_CACHE_TYPE_V:-}" ]]; then
    CACHE_TYPE_V="$DS4F_CACHE_TYPE_V"
fi
NO_KV_OFFLOAD="${DS4F_NO_KV_OFFLOAD:-0}"
KV_ARGS=()
if [[ "$NO_KV_OFFLOAD" == 1 ]]; then
    KV_ARGS+=(--no-kv-offload)
fi
PROMPT_CACHE_RAM_MIB="${DS4F_PROMPT_CACHE_RAM_MIB:-8192}"
CACHE_REUSE_TOKENS=0
CACHE_IDLE_ARGS=(--cache-idle-slots)
LOAD_MODE="none"
SERVER_BIN="${DS4F_SERVER_BIN:-./build-cuda-sm120-znver1/bin/llama-server}"
FIT_PARAMS_BIN="${DS4F_FIT_PARAMS_BIN:-./build-cuda-sm120-znver1/bin/llama-fit-params}"
NVIDIA_SMI_BIN="${DS4F_NVIDIA_SMI_BIN:-nvidia-smi}"
AMD_SMI_BIN="${DS4F_AMD_SMI_BIN:-rocm-smi}"
ROCM_ROOT="${DS4F_ROCM_ROOT:-/opt/rocm/core-7.14}"
RUNTIME_WATCHDOG="${DS4F_RUNTIME_WATCHDOG:-1}"
WATCHDOG_POLL_SECONDS="${DS4F_RUNTIME_POLL_SECONDS:-5}"
WATCHDOG_LOW_POLLS="${DS4F_RUNTIME_LOW_POLLS:-3}"
WATCHDOG_GRACE_SECONDS="${DS4F_RUNTIME_GRACE_SECONDS:-15}"
WATCHDOG_STARTUP_GRACE_SECONDS="${DS4F_RUNTIME_STARTUP_GRACE_SECONDS:-300}"
SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
SLOT_CONTEXT_TAG="$CONTEXT_PROFILE"
if [[ -n "${DS4F_CONTEXT_SIZE:-}" ]]; then
    SLOT_CONTEXT_TAG="${CONTEXT_PROFILE}-${CONTEXT_SIZE}"
fi
SLOT_SAVE_PATH="${DS4F_SLOT_SAVE_PATH:-$SCRIPT_DIR/.cache/${MODEL_ALIAS}-${SLOT_CONTEXT_TAG}-slots}"
CHAT_TEMPLATE_ARGS=()
if (( AGENT_TEMPLATE == 1 )); then
    CHAT_TEMPLATE_ARGS+=(--chat-template-file "$SCRIPT_DIR/ds4f-agent-template.jinja")
fi
SPLIT_ARGS=(--split-mode "$SPLIT_MODE")
if [[ -n "$TENSOR_SPLIT" ]]; then
    SPLIT_ARGS+=(--tensor-split "$TENSOR_SPLIT")
fi
if [[ -n "$N_CPU_MOE" ]]; then
    MOE_ARGS=(--n-cpu-moe "$N_CPU_MOE")
else
    MOE_ARGS=(--cpu-moe)
fi

preflight_fail() {
    echo "Preflight failed: $*" >&2
    exit 1
}

gpu_free_mib() {
    local device="$1"
    local index
    if [[ "$device" =~ ^CUDA([0-9]+)$ ]]; then
        index="${BASH_REMATCH[1]}"
        "$NVIDIA_SMI_BIN" -i "$index" --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | awk 'NR == 1 { print int($1) }'
    elif [[ "$device" =~ ^ROCm([0-9]+)$ ]]; then
        index="${BASH_REMATCH[1]}"
        "$AMD_SMI_BIN" -d "$index" --showmeminfo vram --csv 2>/dev/null | awk -F',' 'NR == 2 && NF >= 3 { print int(($2 - $3)/1048576) }'
    else
        return 1
    fi
}

for arg in "$@"; do
    case "$arg" in
        -m|--model|--model=*|-hf|-hfr|--hf-repo|--hf-repo=*|-hff|--hf-file|--hf-file=*|\
        -c|-c=*|--ctx-size|--ctx-size=*|-b|-b=*|--batch-size|--batch-size=*|-ub|-ub=*|--ubatch-size|--ubatch-size=*|-np|-np=*|--parallel|--parallel=*|\
        -ctk|-ctk=*|--cache-type-k|--cache-type-k=*|-ctv|-ctv=*|--cache-type-v|--cache-type-v=*|-ngl|-ngl=*|--gpu-layers|--n-gpu-layers|--gpu-layers=*|--n-gpu-layers=*|\
        -dev|-dev=*|--device|--device=*|-cmoe|--cpu-moe|-ncmoe|-ncmoe=*|--n-cpu-moe|--n-cpu-moe=*|-sm|-sm=*|--split-mode|--split-mode=*|\
        -ts|-ts=*|--tensor-split|--tensor-split=*|-mg|-mg=*|--main-gpu|--main-gpu=*|\
        -kvo|--kv-offload|-nkvo|--no-kv-offload|-lm|-lm=*|--load-mode|--load-mode=*|--mmap|--no-mmap|--mlock|-dio|--direct-io|-ndio|--no-direct-io|\
        -fa|-fa=*|--flash-attn|--flash-attn=*|--swa-full|-ctxcp|-ctxcp=*|--ctx-checkpoints|--ctx-checkpoints=*|--swa-checkpoints|--swa-checkpoints=*|-cms|-cms=*|--checkpoint-min-step|--checkpoint-min-step=*|\
        --chat-template|--chat-template=*|--chat-template-file|--chat-template-file=*|\
        --cache-ram|--cache-ram=*|--cache-idle-slots|--no-cache-idle-slots|--cache-prompt|--no-cache-prompt|--cache-reuse|--cache-reuse=*|--slot-save-path|--slot-save-path=*|\
        -fit|--fit|-fitt|-fitt=*|--fit-target|--fit-target=*|-fitc|-fitc=*|--fit-ctx|--fit-ctx=*|-ot|-ot=*|--override-tensor|--override-tensor=*|\
        --op-offload|--no-op-offload|--no-host|--lora|--lora=*|--lora-scaled|--lora-scaled=*|--control-vector|--control-vector=*|--mmproj|--mmproj=*|--spec-*|--model-draft|--model-draft=*)
            preflight_fail "memory-affecting override '$arg' is not allowed; edit the launcher variables so it can be included in the estimate"
            ;;
    esac
done

case "$SPLIT_MODE" in
    none|layer|row|tensor) ;;
    *) preflight_fail "invalid DS4F_SPLIT_MODE '$SPLIT_MODE'; use none, layer, row, or tensor" ;;
esac
if [[ -n "$TENSOR_SPLIT" && ! "$TENSOR_SPLIT" =~ ^[0-9]+([.][0-9]+)?(,[0-9]+([.][0-9]+)?)*$ ]]; then
    preflight_fail "invalid DS4F_TENSOR_SPLIT '$TENSOR_SPLIT'"
fi
if [[ -n "$N_CPU_MOE" && ! "$N_CPU_MOE" =~ ^[0-9]+$ ]]; then
    preflight_fail "invalid DS4F_N_CPU_MOE '$N_CPU_MOE'"
fi
for runtime_value in THREADS THREADS_BATCH BATCH_SIZE UBATCH_SIZE; do
    runtime_setting="${!runtime_value}"
    [[ "$runtime_setting" =~ ^[1-9][0-9]*$ ]] || preflight_fail "${runtime_value} must be a positive integer"
done
[[ "$NO_KV_OFFLOAD" == 0 || "$NO_KV_OFFLOAD" == 1 ]] || preflight_fail "DS4F_NO_KV_OFFLOAD must be 0 or 1"

if [[ -d "$ROCM_ROOT/lib" ]]; then
    export LD_LIBRARY_PATH="$ROCM_ROOT/lib:$ROCM_ROOT/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi

[[ -r "$MODEL" ]] || preflight_fail "model is not readable: $MODEL"
[[ -x "$SERVER_BIN" ]] || preflight_fail "server binary is not executable: $SERVER_BIN"
[[ -x "$FIT_PARAMS_BIN" ]] || preflight_fail "memory estimator is not executable: $FIT_PARAMS_BIN"
[[ "$RUNTIME_WATCHDOG" == 0 || "$RUNTIME_WATCHDOG" == 1 ]] || preflight_fail "DS4F_RUNTIME_WATCHDOG must be 0 or 1"
[[ "$WATCHDOG_POLL_SECONDS" =~ ^[1-9][0-9]*$ ]] || preflight_fail "DS4F_RUNTIME_POLL_SECONDS must be a positive integer"
[[ "$WATCHDOG_LOW_POLLS" =~ ^[1-9][0-9]*$ ]] || preflight_fail "DS4F_RUNTIME_LOW_POLLS must be a positive integer"
[[ "$WATCHDOG_GRACE_SECONDS" =~ ^[1-9][0-9]*$ ]] || preflight_fail "DS4F_RUNTIME_GRACE_SECONDS must be a positive integer"
[[ "$WATCHDOG_STARTUP_GRACE_SECONDS" =~ ^[0-9]+$ ]] || preflight_fail "DS4F_RUNTIME_STARTUP_GRACE_SECONDS must be a non-negative integer"
[[ "$PROMPT_CACHE_RAM_MIB" =~ ^[1-9][0-9]*$ ]] || preflight_fail "DS4F_PROMPT_CACHE_RAM_MIB must be a positive integer"
mkdir -p -- "$SLOT_SAVE_PATH" || preflight_fail "cannot create slot cache directory: $SLOT_SAVE_PATH"
[[ -w "$SLOT_SAVE_PATH" ]] || preflight_fail "slot cache directory is not writable: $SLOT_SAVE_PATH"

MEMORY_PLAN=$("$FIT_PARAMS_BIN" \
    -m "$MODEL" \
    --device "$DEVICE" \
    -ngl "$N_GPU_LAYERS" \
    "${MOE_ARGS[@]}" \
    "${SPLIT_ARGS[@]}" \
    --load-mode "$LOAD_MODE" \
    --fit off \
    "${KV_ARGS[@]}" \
    --flash-attn on \
    "${SWA_ARGS[@]}" \
    -ctk "$CACHE_TYPE_K" \
    -ctv "$CACHE_TYPE_V" \
    -b "$BATCH_SIZE" \
    -ub "$UBATCH_SIZE" \
    -np 1 \
    -c "$CONTEXT_SIZE" \
    -t "$THREADS" \
    -tb "$THREADS_BATCH" \
    -fitp on 2>&1) || {
    echo "$MEMORY_PLAN" >&2
    preflight_fail "unable to estimate memory"
}

HOST_REQUIRED_MIB=$(awk '$1 == "Host" && NF >= 4 { print int($2 + $3 + $4); exit }' <<< "$MEMORY_PLAN")
[[ "$HOST_REQUIRED_MIB" =~ ^[0-9]+$ ]] || preflight_fail "host memory estimate is missing"

MEM_AVAILABLE_MIB=$(awk '$1 == "MemAvailable:" { print int($2/1024); exit }' /proc/meminfo)
SWAP_TOTAL_MIB=$(awk '$1 == "SwapTotal:" { print int($2/1024); exit }' /proc/meminfo)
SWAP_FREE_MIB=$(awk '$1 == "SwapFree:" { print int($2/1024); exit }' /proc/meminfo)
SWAP_USED_MIB=$((SWAP_TOTAL_MIB - SWAP_FREE_MIB))
HOST_SECURE_MIB=$((HOST_REQUIRED_MIB + PROMPT_CACHE_RAM_MIB + HOST_RESERVE_MIB))

(( SWAP_USED_MIB <= MAX_SWAP_USED_MIB )) || preflight_fail "swap use is ${SWAP_USED_MIB} MiB; limit is ${MAX_SWAP_USED_MIB} MiB"
(( MEM_AVAILABLE_MIB >= HOST_SECURE_MIB )) || preflight_fail "available RAM is ${MEM_AVAILABLE_MIB} MiB; need ${HOST_REQUIRED_MIB} MiB + ${PROMPT_CACHE_RAM_MIB} MiB prompt cache + ${HOST_RESERVE_MIB} MiB reserve"

IFS=',' read -r -a DEVICE_LIST <<< "$DEVICE"
GPU_SUMMARY=()
for GPU_DEVICE in "${DEVICE_LIST[@]}"; do
    GPU_REQUIRED_MIB=$(awk -v device="$GPU_DEVICE" '$1 == device && NF >= 4 { print int($2 + $3 + $4); exit }' <<< "$MEMORY_PLAN")
    [[ "$GPU_REQUIRED_MIB" =~ ^[0-9]+$ ]] || preflight_fail "GPU memory estimate is missing for $GPU_DEVICE"

    GPU_FREE_MIB=$(gpu_free_mib "$GPU_DEVICE") || preflight_fail "cannot query VRAM for unsupported device '$GPU_DEVICE'"
    [[ "$GPU_FREE_MIB" =~ ^[0-9]+$ ]] || preflight_fail "cannot query free VRAM for $GPU_DEVICE"
    GPU_SECURE_MIB=$((GPU_REQUIRED_MIB + FIT_TARGET))
    (( GPU_FREE_MIB >= GPU_SECURE_MIB )) || preflight_fail "free VRAM on $GPU_DEVICE is ${GPU_FREE_MIB} MiB; need ${GPU_REQUIRED_MIB} MiB + ${FIT_TARGET} MiB reserve"
    GPU_SUMMARY+=("$GPU_DEVICE ${GPU_FREE_MIB}/${GPU_SECURE_MIB} MiB")
done
GPU_SUMMARY_TEXT="${GPU_SUMMARY[*]}"

echo "Preflight passed: RAM ${MEM_AVAILABLE_MIB}/${HOST_SECURE_MIB} MiB, VRAM ${GPU_SUMMARY_TEXT}, swap used ${SWAP_USED_MIB}/${MAX_SWAP_USED_MIB} MiB"


echo "Starting llama-server with ${DEVICE} (${SPLIT_MODE} split)..."
echo "Context profile: $CONTEXT_PROFILE ($CONTEXT_SIZE tokens)"
echo "KV placement: $([[ $NO_KV_OFFLOAD == 1 ]] && echo host-RAM || echo GPU/offload) ($CACHE_TYPE_K/$CACHE_TYPE_V)"
if [[ -n "$N_CPU_MOE" ]]; then
    echo "MoE placement: first ${N_CPU_MOE} MoE layers on CPU"
else
    echo "MoE placement: all MoE weights on CPU"
fi
echo "Agent cache: $([[ $AGENT_TEMPLATE == 1 ]] && echo chronological-developer || echo standard-template), checkpoints=$CTX_CHECKPOINTS/$CHECKPOINT_MIN_STEP"
echo "Persistent slot cache: $SLOT_SAVE_PATH"
echo "Server will be available at: http://$HOST:$PORT"
echo "API docs: http://$HOST:$PORT/docs"
echo ""

#    --rope-scaling yarn \
#    --rope-scale 4 \

#    --chat-template-kwargs "{\"enable_thinking\": false}" \
#    --mmproj "$MMMODEL" \

runtime_watchdog() {
    local low_polls=0
    local warned=0
    if (( WATCHDOG_STARTUP_GRACE_SECONDS > 0 )); then
        echo "Runtime VRAM watchdog waiting ${WATCHDOG_STARTUP_GRACE_SECONDS}s for model startup" >&2
        sleep "$WATCHDOG_STARTUP_GRACE_SECONDS"
    fi
    while kill -0 "$SERVER_PID" 2>/dev/null; do
        local failing_devices=""
        local telemetry_failed=0
        for gpu_device in "${DEVICE_LIST[@]}"; do
            local free_mib
            free_mib=$(gpu_free_mib "$gpu_device") || free_mib=""
            if [[ ! "$free_mib" =~ ^[0-9]+$ ]]; then
                telemetry_failed=1
                failing_devices+="$gpu_device(unknown) "
            elif (( free_mib < FIT_TARGET )); then
                failing_devices+="$gpu_device=${free_mib}MiB "
            fi
        done
        if (( telemetry_failed == 0 )) && [[ -z "$failing_devices" ]]; then
            low_polls=0
            warned=0
        else
            (( low_polls += 1 ))
            if (( warned == 0 )); then
                echo "Runtime VRAM warning: ${failing_devices:-telemetry failure}; reserve is ${FIT_TARGET} MiB" >&2
                warned=1
            fi
            if (( low_polls >= WATCHDOG_LOW_POLLS )); then
                echo "Runtime VRAM guard stopping llama-server after ${low_polls} low readings" >&2
                kill -TERM "$SERVER_PID" 2>/dev/null || true
                local deadline=$((SECONDS + WATCHDOG_GRACE_SECONDS))
                while kill -0 "$SERVER_PID" 2>/dev/null && (( SECONDS < deadline )); do
                    sleep 1
                done
                if kill -0 "$SERVER_PID" 2>/dev/null; then
                    echo "Runtime VRAM guard forcing llama-server termination" >&2
                    kill -KILL "$SERVER_PID" 2>/dev/null || true
                fi
                return 0
            fi
        fi
        sleep "$WATCHDOG_POLL_SECONDS"
    done
}

stop_watchdog() {
    if [[ -n "${WATCHDOG_PID:-}" ]] && kill -0 "$WATCHDOG_PID" 2>/dev/null; then
        kill "$WATCHDOG_PID" 2>/dev/null || true
        wait "$WATCHDOG_PID" 2>/dev/null || true
    fi
}

cleanup() {
    local status=$?
    trap - EXIT
    stop_watchdog
    if [[ -n "${SERVER_PID:-}" ]] && kill -0 "$SERVER_PID" 2>/dev/null; then
        kill -TERM "$SERVER_PID" 2>/dev/null || true
        local deadline=$((SECONDS + WATCHDOG_GRACE_SECONDS))
        while kill -0 "$SERVER_PID" 2>/dev/null && (( SECONDS < deadline )); do
            sleep 1
        done
        if kill -0 "$SERVER_PID" 2>/dev/null; then
            kill -KILL "$SERVER_PID" 2>/dev/null || true
        fi
        wait "$SERVER_PID" 2>/dev/null || true
    fi
    exit "$status"
}

trap 'kill -TERM "${SERVER_PID:-}" 2>/dev/null || true' INT TERM
trap cleanup EXIT

"$SERVER_BIN" \
    -m "$MODEL" \
    --alias "$MODEL_ALIAS" \
    --device "$DEVICE" \
    -ngl "$N_GPU_LAYERS" \
    "${MOE_ARGS[@]}" \
    "${SPLIT_ARGS[@]}" \
    --load-mode "$LOAD_MODE" \
    --fit on \
    --fit-target "$FIT_TARGET" \
    --fit-ctx "$CONTEXT_SIZE" \
    "${KV_ARGS[@]}" \
    --flash-attn on \
    "${SWA_ARGS[@]}" \
    "${CHAT_TEMPLATE_ARGS[@]}" \
    -ctk "$CACHE_TYPE_K" \
    -ctv "$CACHE_TYPE_V" \
    -b "$BATCH_SIZE" \
    -ub "$UBATCH_SIZE" \
    -ctxcp "$CTX_CHECKPOINTS" \
    -cms "$CHECKPOINT_MIN_STEP" \
    --cache-prompt \
    --cache-ram "$PROMPT_CACHE_RAM_MIB" \
    --cache-reuse "$CACHE_REUSE_TOKENS" \
    "${CACHE_IDLE_ARGS[@]}" \
    --slot-save-path "$SLOT_SAVE_PATH" \
    -np 1 \
    -c "$CONTEXT_SIZE" \
    -t "$THREADS" \
    -tb "$THREADS_BATCH" \
    --host "$HOST" \
    --port "$PORT" \
    --temp 0.6 \
    --top-p 0.95 \
    --top-k 20 \
    --min-p 0.00 \
    --presence_penalty 0.0 \
    --repeat_penalty 1.0 \
    "$@" &
SERVER_PID=$!
WATCHDOG_PID=""
if (( RUNTIME_WATCHDOG == 1 )); then
    runtime_watchdog &
    WATCHDOG_PID=$!
fi

wait "$SERVER_PID"
SERVER_STATUS=$?
stop_watchdog
exit "$SERVER_STATUS"
