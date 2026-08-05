#!/bin/bash

set -euo pipefail

CLAUDE_BIN="${CLAUDE_BIN:-claude}"
MODEL="${DS4F_CLAUDE_MODEL:-ds4f-q3}"
SERVER_URL="${DS4F_CLAUDE_BASE_URL:-http://127.0.0.1:8080}"
RESTORE_CACHE="${DS4F_CLAUDE_RESTORE_CACHE:-}"
AUTO_CACHE="${DS4F_CLAUDE_AUTO_CACHE:-0}"
SLOT_CACHE_PATH="${DS4F_SLOT_CACHE_PATH:-}"
SLOT_CACHE_PROFILE="${DS4F_CLAUDE_CACHE_PROFILE:-32k-agent}"
SLOT_CACHE_MAX_BYTES="${DS4F_SLOT_CACHE_MAX_BYTES:-8589934592}"
SLOT_CACHE_MAX_ENTRIES="${DS4F_SLOT_CACHE_MAX_ENTRIES:-16}"
SLOT_CACHE_HELPER="${DS4F_SLOT_CACHE_HELPER:-}"
SKIP_PREFLIGHT="${DS4F_CLAUDE_SKIP_PREFLIGHT:-0}"
CLAUDE_WORKDIR="${DS4F_CLAUDE_WORKDIR:-}"
PREFLIGHT_TIMEOUT="${DS4F_CLAUDE_PREFLIGHT_TIMEOUT:-900}"
PREFLIGHT_INTERVAL="${DS4F_CLAUDE_PREFLIGHT_INTERVAL:-5}"
SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
SLOT_CACHE_PATH="${SLOT_CACHE_PATH:-$SCRIPT_DIR/.cache/${MODEL}-${SLOT_CACHE_PROFILE}-slots}"
SLOT_CACHE_HELPER="${SLOT_CACHE_HELPER:-$SCRIPT_DIR/ds4f-system-cache.sh}"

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
[[ "$AUTO_CACHE" == 0 || "$AUTO_CACHE" == 1 ]] || {
    echo "DS4F_CLAUDE_AUTO_CACHE must be 0 or 1" >&2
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
elif (( AUTO_CACHE )); then
    DS4F_SERVER_URL="$SERVER_URL" \
    DS4F_SLOT_CACHE_PATH="$SLOT_CACHE_PATH" \
    DS4F_SLOT_CACHE_MAX_BYTES="$SLOT_CACHE_MAX_BYTES" \
    DS4F_SLOT_CACHE_MAX_ENTRIES="$SLOT_CACHE_MAX_ENTRIES" \
    "$SLOT_CACHE_HELPER" auto-restore || {
        echo "Warning: automatic Claude cache restore failed; continuing without it" >&2
    }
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

set +e
"$CLAUDE_BIN" --model "$MODEL" "$@"
CLAUDE_STATUS=$?
set -e

if (( AUTO_CACHE )); then
    DS4F_SERVER_URL="$SERVER_URL" \
    DS4F_SLOT_CACHE_PATH="$SLOT_CACHE_PATH" \
    DS4F_SLOT_CACHE_MAX_BYTES="$SLOT_CACHE_MAX_BYTES" \
    DS4F_SLOT_CACHE_MAX_ENTRIES="$SLOT_CACHE_MAX_ENTRIES" \
    "$SLOT_CACHE_HELPER" auto-save || {
        echo "Warning: automatic Claude cache save failed" >&2
    }
fi

exit "$CLAUDE_STATUS"
