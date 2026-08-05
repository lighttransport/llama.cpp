#!/bin/bash

set -euo pipefail

CODEX_BIN="${CODEX_BIN:-codex}"
MODEL="${DS4F_CODEX_MODEL:-ds4f-q3}"
PROVIDER="${DS4F_CODEX_PROVIDER:-ds4f}"
BASE_URL="${DS4F_CODEX_BASE_URL:-http://127.0.0.1:8080/v1}"
CONTEXT_WINDOW="${DS4F_CODEX_CONTEXT_WINDOW:-32768}"
COMPACT_LIMIT="${DS4F_CODEX_COMPACT_LIMIT:-$((CONTEXT_WINDOW - 8192))}"
RESTORE_CACHE="${DS4F_CODEX_RESTORE_CACHE:-}"
AUTO_CACHE="${DS4F_CODEX_AUTO_CACHE:-0}"
SLOT_CACHE_PATH="${DS4F_SLOT_CACHE_PATH:-}"
SLOT_CACHE_MAX_BYTES="${DS4F_SLOT_CACHE_MAX_BYTES:-8589934592}"
SLOT_CACHE_MAX_ENTRIES="${DS4F_SLOT_CACHE_MAX_ENTRIES:-16}"
SLOT_CACHE_HELPER="${DS4F_SLOT_CACHE_HELPER:-}"
SKIP_PREFLIGHT="${DS4F_CODEX_SKIP_PREFLIGHT:-0}"
CODEX_WORKDIR="${DS4F_CODEX_WORKDIR:-}"
PREFLIGHT_TIMEOUT="${DS4F_CODEX_PREFLIGHT_TIMEOUT:-900}"
PREFLIGHT_INTERVAL="${DS4F_CODEX_PREFLIGHT_INTERVAL:-5}"
SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
if [[ -z "$SLOT_CACHE_PATH" ]]; then
    case "$CONTEXT_WINDOW" in
        16384) CACHE_PROFILE="16k-agent" ;;
        32768) CACHE_PROFILE="32k-agent" ;;
        65536) CACHE_PROFILE="64k-agent" ;;
        131072) CACHE_PROFILE="128k-agent" ;;
        196608) CACHE_PROFILE="192k-agent" ;;
        262144) CACHE_PROFILE="256k" ;;
        409600) CACHE_PROFILE="409k" ;;
        *) CACHE_PROFILE="${CONTEXT_WINDOW}" ;;
    esac
    SLOT_CACHE_PATH="$SCRIPT_DIR/.cache/${MODEL}-${CACHE_PROFILE}-slots"
fi
SLOT_CACHE_HELPER="${SLOT_CACHE_HELPER:-$SCRIPT_DIR/ds4f-system-cache.sh}"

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
[[ "$AUTO_CACHE" == 0 || "$AUTO_CACHE" == 1 ]] || {
    echo "DS4F_CODEX_AUTO_CACHE must be 0 or 1" >&2
    exit 1
}
[[ "$SLOT_CACHE_MAX_BYTES" =~ ^[0-9]+$ && "$SLOT_CACHE_MAX_ENTRIES" =~ ^[0-9]+$ ]] || {
    echo "DS4F_SLOT_CACHE_MAX_BYTES and DS4F_SLOT_CACHE_MAX_ENTRIES must be non-negative integers" >&2
    exit 1
}
if (( AUTO_CACHE )); then
    [[ -x "$SLOT_CACHE_HELPER" ]] || {
        echo "DS4F slot cache helper is not executable: $SLOT_CACHE_HELPER" >&2
        exit 1
    }
fi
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
elif (( AUTO_CACHE )); then
    DS4F_SERVER_URL="$SERVER_URL" \
    DS4F_SLOT_CACHE_PATH="$SLOT_CACHE_PATH" \
    DS4F_SLOT_CACHE_MAX_BYTES="$SLOT_CACHE_MAX_BYTES" \
    DS4F_SLOT_CACHE_MAX_ENTRIES="$SLOT_CACHE_MAX_ENTRIES" \
    "$SLOT_CACHE_HELPER" auto-restore || {
        echo "Warning: automatic Codex cache restore failed; continuing without it" >&2
    }
fi

if [[ -n "$CODEX_WORKDIR" ]]; then
    [[ -d "$CODEX_WORKDIR" ]] || {
        echo "DS4F_CODEX_WORKDIR is not a directory: $CODEX_WORKDIR" >&2
        exit 1
    }
    cd -- "$CODEX_WORKDIR"
fi

set +e
"$CODEX_BIN" \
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
CODEX_STATUS=$?
set -e

if (( AUTO_CACHE )); then
    DS4F_SERVER_URL="$SERVER_URL" \
    DS4F_SLOT_CACHE_PATH="$SLOT_CACHE_PATH" \
    DS4F_SLOT_CACHE_MAX_BYTES="$SLOT_CACHE_MAX_BYTES" \
    DS4F_SLOT_CACHE_MAX_ENTRIES="$SLOT_CACHE_MAX_ENTRIES" \
    "$SLOT_CACHE_HELPER" auto-save || {
        echo "Warning: automatic Codex cache save failed" >&2
    }
fi

exit "$CODEX_STATUS"
