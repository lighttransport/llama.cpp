#!/bin/bash

set -euo pipefail

SERVER_URL="${DS4F_SERVER_URL:-http://127.0.0.1:8080}"
SLOT_ID="${DS4F_SLOT_ID:-0}"
DEFAULT_CACHE_NAME="${DS4F_SLOT_CACHE_NAME:-coding-system.bin}"
CURL=(curl -fsS --connect-timeout 5 --max-time 3600)

usage() {
    echo "Usage: $0 save SYSTEM_PROMPT_FILE [CACHE_NAME]" >&2
    echo "       $0 snapshot [CACHE_NAME]" >&2
    echo "       $0 restore [CACHE_NAME]" >&2
    echo "       $0 erase" >&2
    echo "       $0 status" >&2
    exit 2
}

require_tool() {
    command -v "$1" >/dev/null 2>&1 || {
        echo "Required tool not found: $1" >&2
        exit 1
    }
}

validate_cache_name() {
    local name="$1"
    [[ "$name" != */* && "$name" != "." && "$name" != ".." ]] || {
        echo "CACHE_NAME must be a filename without directory components" >&2
        exit 1
    }
}

require_tool curl
require_tool jq
[[ "$SLOT_ID" =~ ^[0-9]+$ ]] || {
    echo "DS4F_SLOT_ID must be a non-negative integer" >&2
    exit 1
}

action="${1:-}"
case "$action" in
    save)
        prompt_file="${2:-}"
        cache_name="${3:-$DEFAULT_CACHE_NAME}"
        [[ -r "$prompt_file" ]] || {
            echo "System prompt file is not readable: $prompt_file" >&2
            exit 1
        }
        validate_cache_name "$cache_name"

        template_request=$(jq -n --rawfile prompt "$prompt_file" '{messages: [{role: "system", content: $prompt}, {role: "user", content: ""}]}')
        formatted_prompt=$("${CURL[@]}" "$SERVER_URL/apply-template" -H 'Content-Type: application/json' -d "$template_request" | jq -er '.prompt')
        completion_request=$(jq -n --arg prompt "$formatted_prompt" --argjson id_slot "$SLOT_ID" '{prompt: $prompt, n_predict: 0, id_slot: $id_slot, cache_prompt: true}')
        "${CURL[@]}" "$SERVER_URL/completion" -H 'Content-Type: application/json' -d "$completion_request" >/dev/null
        "${CURL[@]}" -X POST "$SERVER_URL/slots/$SLOT_ID?action=save" -H 'Content-Type: application/json' -d "$(jq -n --arg filename "$cache_name" '{filename: $filename}')" | jq .
        ;;
    snapshot)
        cache_name="${2:-$DEFAULT_CACHE_NAME}"
        validate_cache_name "$cache_name"
        "${CURL[@]}" -X POST "$SERVER_URL/slots/$SLOT_ID?action=save" -H 'Content-Type: application/json' -d "$(jq -n --arg filename "$cache_name" '{filename: $filename}')" | jq .
        ;;
    restore)
        cache_name="${2:-$DEFAULT_CACHE_NAME}"
        validate_cache_name "$cache_name"
        "${CURL[@]}" -X POST "$SERVER_URL/slots/$SLOT_ID?action=restore" -H 'Content-Type: application/json' -d "$(jq -n --arg filename "$cache_name" '{filename: $filename}')" | jq .
        ;;
    erase)
        "${CURL[@]}" -X POST "$SERVER_URL/slots/$SLOT_ID?action=erase" | jq .
        ;;
    status)
        "${CURL[@]}" "$SERVER_URL/slots" | jq .
        ;;
    *)
        usage
        ;;
esac
