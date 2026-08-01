#!/bin/bash

set -euo pipefail

CODEX_BIN="${CODEX_BIN:-codex}"
MODEL="${DS4F_CODEX_MODEL:-ds4f-q3}"
PROVIDER="${DS4F_CODEX_PROVIDER:-ds4f}"
BASE_URL="${DS4F_CODEX_BASE_URL:-http://127.0.0.1:8080/v1}"
CONTEXT_WINDOW="${DS4F_CODEX_CONTEXT_WINDOW:-32768}"
COMPACT_LIMIT="${DS4F_CODEX_COMPACT_LIMIT:-$((CONTEXT_WINDOW - 8192))}"
RESTORE_CACHE="${DS4F_CODEX_RESTORE_CACHE:-}"
SKIP_PREFLIGHT="${DS4F_CODEX_SKIP_PREFLIGHT:-0}"
CODEX_WORKDIR="${DS4F_CODEX_WORKDIR:-}"
PREFLIGHT_TIMEOUT="${DS4F_CODEX_PREFLIGHT_TIMEOUT:-900}"
PREFLIGHT_INTERVAL="${DS4F_CODEX_PREFLIGHT_INTERVAL:-5}"
SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)

command -v "$CODEX_BIN" >/dev/null 2>&1 || {
    echo "Codex executable not found: $CODEX_BIN" >&2
    exit 1
}
command -v curl >/dev/null 2>&1 || {
    echo "curl is required for the DS4F server preflight" >&2
    exit 1
}
command -v jq >/dev/null 2>&1 || {
    echo "jq is required for the DS4F server preflight" >&2
    exit 1
}
[[ "$CONTEXT_WINDOW" =~ ^[0-9]+$ && "$COMPACT_LIMIT" =~ ^[0-9]+$ ]] || {
    echo "DS4F Codex context values must be positive integers" >&2
    exit 1
}
(( CONTEXT_WINDOW > 8192 && COMPACT_LIMIT > 0 && COMPACT_LIMIT < CONTEXT_WINDOW )) || {
    echo "DS4F_CODEX_COMPACT_LIMIT must be between 1 and DS4F_CODEX_CONTEXT_WINDOW" >&2
    exit 1
}
[[ "$SKIP_PREFLIGHT" == 0 || "$SKIP_PREFLIGHT" == 1 ]] || {
    echo "DS4F_CODEX_SKIP_PREFLIGHT must be 0 or 1" >&2
    exit 1
}
[[ "$PREFLIGHT_TIMEOUT" =~ ^[1-9][0-9]*$ && "$PREFLIGHT_INTERVAL" =~ ^[1-9][0-9]*$ ]] || {
    echo "DS4F_CODEX_PREFLIGHT_TIMEOUT and DS4F_CODEX_PREFLIGHT_INTERVAL must be positive integers" >&2
    exit 1
}

API_ROOT="${BASE_URL%/}"
[[ "$API_ROOT" == */v1 ]] || {
    echo "DS4F_CODEX_BASE_URL must end in /v1: $BASE_URL" >&2
    exit 1
}
SERVER_URL="${API_ROOT%/v1}"

if (( SKIP_PREFLIGHT == 0 )); then
    deadline=$((SECONDS + PREFLIGHT_TIMEOUT))
    ready=0
    while (( SECONDS < deadline )); do
        HEALTH_JSON=$(curl -fsS --connect-timeout 3 --max-time 10 "$SERVER_URL/health" 2>/dev/null || true)
        if jq -e '.status == "ok"' >/dev/null <<< "$HEALTH_JSON"; then
            MODELS_JSON=$(curl -fsS --connect-timeout 3 --max-time 10 "$API_ROOT/models" 2>/dev/null || true)
            if SERVER_CONTEXT=$(jq -er --arg model "$MODEL" '.data[] | select(.id == $model) | .meta.n_ctx' <<< "$MODELS_JSON" 2>/dev/null); then
                [[ "$SERVER_CONTEXT" == "$CONTEXT_WINDOW" ]] || {
                    echo "Codex context $CONTEXT_WINDOW does not match server context $SERVER_CONTEXT" >&2
                    exit 1
                }
                ready=1
                break
            fi
        fi
        sleep "$PREFLIGHT_INTERVAL"
    done
    if (( ready == 0 )); then
        echo "Timed out waiting ${PREFLIGHT_TIMEOUT}s for DS4F model '$MODEL' at $SERVER_URL" >&2
        exit 1
    fi
fi

if [[ -n "$RESTORE_CACHE" ]]; then
    DS4F_SERVER_URL="$SERVER_URL" "$SCRIPT_DIR/ds4f-system-cache.sh" restore "$RESTORE_CACHE"
fi

if [[ -n "$CODEX_WORKDIR" ]]; then
    [[ -d "$CODEX_WORKDIR" ]] || {
        echo "DS4F_CODEX_WORKDIR is not a directory: $CODEX_WORKDIR" >&2
        exit 1
    }
    cd -- "$CODEX_WORKDIR"
fi

exec "$CODEX_BIN" \
    -m "$MODEL" \
    -c "model_provider=\"$PROVIDER\"" \
    -c "model_context_window=$CONTEXT_WINDOW" \
    -c "model_auto_compact_token_limit=$COMPACT_LIMIT" \
    -c 'model_auto_compact_token_limit_scope="total"' \
    -c "model_providers.$PROVIDER.name=\"DS4F llama.cpp\"" \
    -c "model_providers.$PROVIDER.base_url=\"$BASE_URL\"" \
    -c "model_providers.$PROVIDER.wire_api=\"responses\"" \
    -c "model_providers.$PROVIDER.requires_openai_auth=false" \
    -c "model_providers.$PROVIDER.request_max_retries=0" \
    -c "model_providers.$PROVIDER.stream_max_retries=0" \
    -c "model_providers.$PROVIDER.stream_idle_timeout_ms=3600000" \
    -c 'web_search="disabled"' \
    "$@"
