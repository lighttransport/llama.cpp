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
