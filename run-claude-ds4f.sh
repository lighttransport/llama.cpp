#!/bin/bash

set -euo pipefail

CLAUDE_BIN="${CLAUDE_BIN:-claude}"
MODEL="${DS4F_CLAUDE_MODEL:-ds4f-q3}"
SERVER_URL="${DS4F_CLAUDE_BASE_URL:-http://127.0.0.1:8080}"
RESTORE_CACHE="${DS4F_CLAUDE_RESTORE_CACHE:-}"
SKIP_PREFLIGHT="${DS4F_CLAUDE_SKIP_PREFLIGHT:-0}"
CLAUDE_WORKDIR="${DS4F_CLAUDE_WORKDIR:-}"
PREFLIGHT_TIMEOUT="${DS4F_CLAUDE_PREFLIGHT_TIMEOUT:-900}"
PREFLIGHT_INTERVAL="${DS4F_CLAUDE_PREFLIGHT_INTERVAL:-5}"
SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)

command -v "$CLAUDE_BIN" >/dev/null 2>&1 || {
    echo "Claude executable not found: $CLAUDE_BIN" >&2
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
[[ "$SKIP_PREFLIGHT" == 0 || "$SKIP_PREFLIGHT" == 1 ]] || {
    echo "DS4F_CLAUDE_SKIP_PREFLIGHT must be 0 or 1" >&2
    exit 1
}
[[ "$PREFLIGHT_TIMEOUT" =~ ^[1-9][0-9]*$ && "$PREFLIGHT_INTERVAL" =~ ^[1-9][0-9]*$ ]] || {
    echo "DS4F_CLAUDE_PREFLIGHT_TIMEOUT and DS4F_CLAUDE_PREFLIGHT_INTERVAL must be positive integers" >&2
    exit 1
}

if (( SKIP_PREFLIGHT == 0 )); then
    deadline=$((SECONDS + PREFLIGHT_TIMEOUT))
    ready=0
    while (( SECONDS < deadline )); do
        HEALTH_JSON=$(curl -fsS --connect-timeout 3 --max-time 10 "$SERVER_URL/health" 2>/dev/null || true)
        if jq -e '.status == "ok"' >/dev/null <<< "$HEALTH_JSON"; then
            MODELS_JSON=$(curl -fsS --connect-timeout 3 --max-time 10 "$SERVER_URL/v1/models" 2>/dev/null || true)
            if jq -e --arg model "$MODEL" '.data[] | select(.id == $model)' >/dev/null <<< "$MODELS_JSON"; then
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

if [[ -n "$CLAUDE_WORKDIR" ]]; then
    [[ -d "$CLAUDE_WORKDIR" ]] || {
        echo "DS4F_CLAUDE_WORKDIR is not a directory: $CLAUDE_WORKDIR" >&2
        exit 1
    }
    cd -- "$CLAUDE_WORKDIR"
fi

export ANTHROPIC_BASE_URL="$SERVER_URL"
export ANTHROPIC_API_KEY="${ANTHROPIC_API_KEY:-local}"
export CLAUDE_CODE_ATTRIBUTION_HEADER="${CLAUDE_CODE_ATTRIBUTION_HEADER:-0}"

exec "$CLAUDE_BIN" --model "$MODEL" "$@"
