#!/bin/bash

set -euo pipefail

ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
TMP=$(mktemp -d "${TMPDIR:-/tmp}/ds4f-launcher-test.XXXXXX")
trap 'rm -rf -- "$TMP"' EXIT

mkdir -p "$TMP/slots"
: > "$TMP/model.gguf"

cat > "$TMP/fit-params" <<'EOF'
#!/bin/bash
printf '%s\n' 'Host 1 1 1' 'CUDA0 1 1 1'
EOF

cat > "$TMP/server" <<'EOF'
#!/bin/bash
if [[ -n "${DS4F_TEST_SERVER_ARGS:-}" ]]; then
    printf '%s\n' "$@" > "$DS4F_TEST_SERVER_ARGS"
fi
trap 'exit 0' INT TERM
while :; do
    sleep 1
done
EOF

cat > "$TMP/nvidia-smi" <<'EOF'
#!/bin/bash
state=${DS4F_TEST_SMI_STATE:?}
if [[ ! -e "$state" ]]; then
    : > "$state"
    printf '%s\n' 20000
else
    printf '%s\n' 7000
fi
EOF

chmod +x "$TMP/fit-params" "$TMP/server" "$TMP/nvidia-smi"

DS4F_MODEL="$TMP/model.gguf" \
DS4F_SERVER_BIN="$TMP/server" \
DS4F_FIT_PARAMS_BIN="$TMP/fit-params" \
DS4F_NVIDIA_SMI_BIN="$TMP/nvidia-smi" \
DS4F_TEST_SMI_STATE="$TMP/smi-state" \
DS4F_TEST_SERVER_ARGS="$TMP/server-args" \
DS4F_SLOT_SAVE_PATH="$TMP/slots" \
DS4F_CONTEXT_PROFILE=16k-agent \
DS4F_RUNTIME_POLL_SECONDS=1 \
DS4F_RUNTIME_LOW_POLLS=2 \
DS4F_RUNTIME_GRACE_SECONDS=1 \
DS4F_RUNTIME_STARTUP_GRACE_SECONDS=0 \
"$ROOT/run-ds4f.sh" > "$TMP/launcher.log" 2>&1

grep -Fq 'Runtime VRAM warning' "$TMP/launcher.log"
grep -Fq 'Runtime VRAM guard stopping llama-server' "$TMP/launcher.log"
grep -Fxq -- '--cache-ram' "$TMP/server-args"
grep -Fxq -- '8192' "$TMP/server-args"
grep -Fxq -- '--cache-idle-slots' "$TMP/server-args"

cat > "$TMP/fit-rocm" <<'EOF'
#!/bin/bash
printf '%s\n' 'Host 1 1 1' 'ROCm0 1 1 1'
EOF

cat > "$TMP/rocm-smi" <<'EOF'
#!/bin/bash
printf '%s\n' 'device,total,used' '0,20971520000,0'
EOF

cat > "$TMP/recording-server" <<'EOF'
#!/bin/bash
printf '%s\n' "$@" > "${DS4F_TEST_SPEED_ARGS:?}"
exit 0
EOF

chmod +x "$TMP/fit-rocm" "$TMP/rocm-smi" "$TMP/recording-server"

DS4F_MODEL="$TMP/model.gguf" \
DS4F_MODEL_QUANT=full-mxfp4 \
DS4F_DEVICE=ROCm0 \
DS4F_SERVER_BIN="$TMP/recording-server" \
DS4F_FIT_PARAMS_BIN="$TMP/fit-rocm" \
DS4F_AMD_SMI_BIN="$TMP/rocm-smi" \
DS4F_TEST_SPEED_ARGS="$TMP/speed-args" \
DS4F_SLOT_SAVE_PATH="$TMP/speed-slots" \
DS4F_CONTEXT_PROFILE=4k-speed \
DS4F_N_CPU_MOE=42 \
DS4F_THREADS=16 \
DS4F_THREADS_BATCH=24 \
DS4F_BATCH_SIZE=256 \
DS4F_UBATCH_SIZE=64 \
DS4F_RUNTIME_WATCHDOG=0 \
DS4F_RUNTIME_STARTUP_GRACE_SECONDS=0 \
"$ROOT/run-ds4f-speed.sh" > "$TMP/speed.log" 2>&1

grep -Fq 'Context profile: 4k-speed (4096 tokens)' "$TMP/speed.log"
grep -Fq 'Starting llama-server with ROCm0 (none split)' "$TMP/speed.log"
grep -Fxq -- 'ROCm0' "$TMP/speed-args"
grep -Fxq -- '--n-cpu-moe' "$TMP/speed-args"
grep -Fxq -- '42' "$TMP/speed-args"
grep -Fxq -- '-t' "$TMP/speed-args"
grep -Fxq -- '16' "$TMP/speed-args"
grep -Fxq -- '-tb' "$TMP/speed-args"
grep -Fxq -- '24' "$TMP/speed-args"
grep -Fxq -- '-b' "$TMP/speed-args"
grep -Fxq -- '256' "$TMP/speed-args"
grep -Fxq -- '-ub' "$TMP/speed-args"
grep -Fxq -- '64' "$TMP/speed-args"

cat > "$TMP/codex" <<'EOF'
#!/bin/bash
printf '%s\n' "$@" > "${DS4F_TEST_CODEX_ARGS:?}"
EOF
chmod +x "$TMP/codex"

DS4F_TEST_CODEX_ARGS="$TMP/codex-args" \
CODEX_BIN="$TMP/codex" \
DS4F_CODEX_SKIP_PREFLIGHT=1 \
DS4F_CODEX_CONTEXT_WINDOW=16384 \
DS4F_CODEX_COMPACT_LIMIT=12288 \
DS4F_CODEX_WORKDIR="$TMP" \
"$ROOT/run-codex-ds4f.sh" exec --ephemeral "wrapper test"

grep -Fq 'model_context_window=16384' "$TMP/codex-args"
grep -Fq 'model_auto_compact_token_limit=12288' "$TMP/codex-args"
grep -Fq 'model_auto_compact_token_limit_scope="total"' "$TMP/codex-args"
if DS4F_CODEX_SKIP_PREFLIGHT=1 DS4F_CODEX_PREFLIGHT_TIMEOUT=0 CODEX_BIN="$TMP/codex" "$ROOT/run-codex-ds4f.sh" > "$TMP/codex-invalid.log" 2>&1; then
    echo "Codex accepted an invalid preflight timeout" >&2
    exit 1
fi
grep -Fq 'must be positive integers' "$TMP/codex-invalid.log"
if DS4F_CODEX_SKIP_PREFLIGHT=1 DS4F_CODEX_AUTO_CACHE=2 CODEX_BIN="$TMP/codex" "$ROOT/run-codex-ds4f.sh" > "$TMP/codex-auto-invalid.log" 2>&1; then
    echo "Codex accepted an invalid automatic cache setting" >&2
    exit 1
fi
grep -Fq 'DS4F_CODEX_AUTO_CACHE must be 0 or 1' "$TMP/codex-auto-invalid.log"

cat > "$TMP/cache-helper" <<'EOF'
#!/bin/bash
printf '%s\n' "$1" >> "${DS4F_TEST_CACHE_HELPER_LOG:?}"
EOF
chmod +x "$TMP/cache-helper"
DS4F_TEST_CACHE_HELPER_LOG="$TMP/codex-cache-helper.log" \
DS4F_TEST_CODEX_ARGS="$TMP/codex-auto-args" \
DS4F_CODEX_SKIP_PREFLIGHT=1 \
DS4F_CODEX_AUTO_CACHE=1 \
DS4F_SLOT_CACHE_HELPER="$TMP/cache-helper" \
DS4F_SLOT_CACHE_PATH="$TMP/cache" \
CODEX_BIN="$TMP/codex" \
"$ROOT/run-codex-ds4f.sh" exec --ephemeral "automatic cache wrapper test"
grep -Fxq 'auto-restore' "$TMP/codex-cache-helper.log"
grep -Fxq 'auto-save' "$TMP/codex-cache-helper.log"

cat > "$TMP/claude" <<'EOF'
#!/bin/bash
printf '%s\n' "$@" > "${DS4F_TEST_CLAUDE_ARGS:?}"
printf '%s\n' "${ANTHROPIC_BASE_URL:?}" "${ANTHROPIC_API_KEY:?}" "${CLAUDE_CODE_ATTRIBUTION_HEADER:?}" > "${DS4F_TEST_CLAUDE_ENV:?}"
EOF
chmod +x "$TMP/claude"

DS4F_TEST_CLAUDE_ARGS="$TMP/claude-args" \
DS4F_TEST_CLAUDE_ENV="$TMP/claude-env" \
CLAUDE_BIN="$TMP/claude" \
DS4F_CLAUDE_SKIP_PREFLIGHT=1 \
DS4F_CLAUDE_MODEL=ds4f-q2 \
DS4F_CLAUDE_BASE_URL=http://127.0.0.1:8080 \
"$ROOT/run-claude-ds4f.sh" --permission-mode acceptEdits --print "wrapper test"

grep -Fxq -- 'ds4f-q2' "$TMP/claude-args"
grep -Fxq -- 'http://127.0.0.1:8080' "$TMP/claude-env"
grep -Fxq -- 'local' "$TMP/claude-env"
grep -Fxq -- '0' "$TMP/claude-env"
if DS4F_CLAUDE_SKIP_PREFLIGHT=1 DS4F_CLAUDE_PREFLIGHT_INTERVAL=0 CLAUDE_BIN="$TMP/claude" "$ROOT/run-claude-ds4f.sh" > "$TMP/claude-invalid.log" 2>&1; then
    echo "Claude accepted an invalid preflight interval" >&2
    exit 1
fi
grep -Fq 'must be positive integers' "$TMP/claude-invalid.log"
if DS4F_CLAUDE_SKIP_PREFLIGHT=1 DS4F_CLAUDE_AUTO_CACHE=2 CLAUDE_BIN="$TMP/claude" "$ROOT/run-claude-ds4f.sh" > "$TMP/claude-auto-invalid.log" 2>&1; then
    echo "Claude accepted an invalid automatic cache setting" >&2
    exit 1
fi
grep -Fq 'DS4F_CLAUDE_AUTO_CACHE must be 0 or 1' "$TMP/claude-auto-invalid.log"

DS4F_TEST_CACHE_HELPER_LOG="$TMP/claude-cache-helper.log" \
DS4F_TEST_CLAUDE_ARGS="$TMP/claude-auto-args" \
DS4F_TEST_CLAUDE_ENV="$TMP/claude-auto-env" \
DS4F_CLAUDE_SKIP_PREFLIGHT=1 \
DS4F_CLAUDE_AUTO_CACHE=1 \
DS4F_SLOT_CACHE_HELPER="$TMP/cache-helper" \
DS4F_SLOT_CACHE_PATH="$TMP/cache" \
CLAUDE_BIN="$TMP/claude" \
"$ROOT/run-claude-ds4f.sh" --print "automatic cache wrapper test"
grep -Fxq 'auto-restore' "$TMP/claude-cache-helper.log"
grep -Fxq 'auto-save' "$TMP/claude-cache-helper.log"

mkdir -p "$TMP/cache-bin" "$TMP/cache"
cat > "$TMP/cache-bin/curl" <<'EOF'
#!/bin/bash
set -euo pipefail
cache_dir=${DS4F_TEST_CACHE_DIR:?}
filename=
for arg in "$@"; do
    if [[ "$arg" == *'"filename"'* ]]; then
        filename=$(jq -er '.filename' <<< "$arg")
    fi
done
if [[ "$*" == *'action=save'* ]]; then
    : > "$cache_dir/$filename"
    printf '{"id_slot":0,"filename":"%s","n_saved":1,"n_written":1}\n' "$filename"
elif [[ "$*" == *'action=restore'* ]]; then
    printf '{"id_slot":0,"filename":"%s","n_restored":1,"n_read":1}\n' "$filename"
else
    exit 1
fi
EOF
chmod +x "$TMP/cache-bin/curl"
PATH="$TMP/cache-bin:$PATH" \
DS4F_TEST_CACHE_DIR="$TMP/cache" \
DS4F_SERVER_URL=http://127.0.0.1:8080 \
DS4F_SLOT_CACHE_PATH="$TMP/cache" \
DS4F_SLOT_CACHE_MAX_ENTRIES=1 \
"$ROOT/ds4f-system-cache.sh" auto-save >/dev/null
sleep 1
PATH="$TMP/cache-bin:$PATH" \
DS4F_TEST_CACHE_DIR="$TMP/cache" \
DS4F_SERVER_URL=http://127.0.0.1:8080 \
DS4F_SLOT_CACHE_PATH="$TMP/cache" \
DS4F_SLOT_CACHE_MAX_ENTRIES=1 \
"$ROOT/ds4f-system-cache.sh" auto-save >/dev/null
[[ $(jq '.entries | length' "$TMP/cache/index.json") == 1 ]]
PATH="$TMP/cache-bin:$PATH" \
DS4F_TEST_CACHE_DIR="$TMP/cache" \
DS4F_SERVER_URL=http://127.0.0.1:8080 \
DS4F_SLOT_CACHE_PATH="$TMP/cache" \
"$ROOT/ds4f-system-cache.sh" auto-restore >/dev/null

cat > "$TMP/exiting-server" <<'EOF'
#!/bin/bash
printf '%s\n' "$@" > "${DS4F_TEST_LAGUNA_ARGS:?}"
exit 0
EOF
chmod +x "$TMP/exiting-server"

DS4F_MODEL="$TMP/model.gguf" \
DS4F_MODEL_QUANT=laguna-iq3 \
DS4F_SERVER_BIN="$TMP/exiting-server" \
DS4F_FIT_PARAMS_BIN="$TMP/fit-params" \
DS4F_NVIDIA_SMI_BIN="$TMP/nvidia-smi" \
DS4F_TEST_SMI_STATE="$TMP/laguna-smi-state" \
DS4F_TEST_LAGUNA_ARGS="$TMP/laguna-args" \
DS4F_SLOT_SAVE_PATH="$TMP/laguna-slots" \
DS4F_CONTEXT_PROFILE=32k-agent \
DS4F_RUNTIME_WATCHDOG=0 \
DS4F_RUNTIME_STARTUP_GRACE_SECONDS=0 \
"$ROOT/run-ds4f.sh" > "$TMP/laguna.log" 2>&1

grep -Fq 'Context profile: 32k-agent' "$TMP/laguna.log"
grep -Fq 'Server will be available' "$TMP/laguna.log"
if grep -Fxq -- '--chat-template-file' "$TMP/laguna-args"; then
    echo "Laguna unexpectedly used the DeepSeek agent template" >&2
    exit 1
fi

echo "DS4F launcher and wrapper checks passed"
