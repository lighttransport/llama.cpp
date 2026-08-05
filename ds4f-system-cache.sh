#!/bin/bash

set -euo pipefail

SERVER_URL="${DS4F_SERVER_URL:-http://127.0.0.1:8080}"
SLOT_ID="${DS4F_SLOT_ID:-0}"
DEFAULT_CACHE_NAME="${DS4F_SLOT_CACHE_NAME:-coding-system.bin}"
SLOT_CACHE_PATH="${DS4F_SLOT_CACHE_PATH:-}"
CACHE_INDEX_NAME="${DS4F_SLOT_CACHE_INDEX:-index.json}"
CACHE_MAX_BYTES="${DS4F_SLOT_CACHE_MAX_BYTES:-8589934592}"
CACHE_MAX_ENTRIES="${DS4F_SLOT_CACHE_MAX_ENTRIES:-16}"
CACHE_AUTO_TIMEOUT="${DS4F_SLOT_CACHE_AUTO_TIMEOUT:-120}"
CACHE_LOCK_DIR=""
CURL=(curl -fsS --connect-timeout 5 --max-time 3600)
CURL_AUTO=(curl -fsS --connect-timeout 5 --max-time "$CACHE_AUTO_TIMEOUT")

usage() {
    echo "Usage: $0 save SYSTEM_PROMPT_FILE [CACHE_NAME]" >&2
    echo "       $0 snapshot [CACHE_NAME]" >&2
    echo "       $0 restore [CACHE_NAME]" >&2
    echo "       $0 auto-save" >&2
    echo "       $0 auto-restore" >&2
    echo "       $0 auto-status" >&2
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

require_cache_path() {
    [[ -n "$SLOT_CACHE_PATH" ]] || {
        echo "DS4F_SLOT_CACHE_PATH is required for automatic cache management" >&2
        exit 1
    }
    mkdir -p -- "$SLOT_CACHE_PATH"
    [[ -d "$SLOT_CACHE_PATH" && -w "$SLOT_CACHE_PATH" ]] || {
        echo "Cache directory is not writable: $SLOT_CACHE_PATH" >&2
        exit 1
    }
    [[ "$CACHE_MAX_BYTES" =~ ^[0-9]+$ && "$CACHE_MAX_ENTRIES" =~ ^[0-9]+$ && "$CACHE_AUTO_TIMEOUT" =~ ^[1-9][0-9]*$ ]] || {
        echo "DS4F_SLOT_CACHE_MAX_BYTES and DS4F_SLOT_CACHE_MAX_ENTRIES must be non-negative integers; DS4F_SLOT_CACHE_AUTO_TIMEOUT must be positive" >&2
        exit 1
    }
}

release_cache_lock() {
    if [[ -n "$CACHE_LOCK_DIR" ]]; then
        rmdir -- "$CACHE_LOCK_DIR" 2>/dev/null || true
        CACHE_LOCK_DIR=""
    fi
}

acquire_cache_lock() {
    CACHE_LOCK_DIR="$SLOT_CACHE_PATH/.lock"
    local deadline=$((SECONDS + 60))
    while ! mkdir -- "$CACHE_LOCK_DIR" 2>/dev/null; do
        (( SECONDS < deadline )) || {
            echo "Timed out waiting for cache lock: $CACHE_LOCK_DIR" >&2
            exit 1
        }
        sleep 1
    done
    trap release_cache_lock EXIT
}

cache_index_path() {
    printf '%s/%s\n' "$SLOT_CACHE_PATH" "$CACHE_INDEX_NAME"
}

ensure_cache_index() {
    local index
    index=$(cache_index_path)
    if [[ ! -e "$index" ]]; then
        printf '%s\n' '{"version":1,"entries":[]}' > "$index"
    fi
    jq -e '.version == 1 and (.entries | type == "array")' "$index" >/dev/null || {
        echo "Invalid cache index: $index" >&2
        exit 1
    }
}

update_cache_index() {
    local filename="$1"
    local bytes="$2"
    local tokens="$3"
    local now index tmp
    now=$(date +%s)
    index=$(cache_index_path)
    tmp=$(mktemp "$SLOT_CACHE_PATH/.index.XXXXXX")
    jq --arg filename "$filename" --argjson bytes "$bytes" --argjson tokens "$tokens" --argjson now "$now" \
        '.entries = ((.entries | map(select(.filename != $filename))) + [{filename:$filename,bytes:$bytes,tokens:$tokens,last_used:$now}])' \
        "$index" > "$tmp"
    mv -f -- "$tmp" "$index"
}

touch_cache_entry() {
    local filename="$1"
    local index tmp now
    index=$(cache_index_path)
    now=$(date +%s)
    tmp=$(mktemp "$SLOT_CACHE_PATH/.index.XXXXXX")
    jq --arg filename "$filename" --argjson now "$now" \
        '(.entries[] | select(.filename == $filename) | .last_used) = $now' \
        "$index" > "$tmp"
    mv -f -- "$tmp" "$index"
}

remove_cache_entry() {
    local filename="$1"
    validate_cache_name "$filename"
    rm -f -- "$SLOT_CACHE_PATH/$filename"
    local index tmp
    index=$(cache_index_path)
    tmp=$(mktemp "$SLOT_CACHE_PATH/.index.XXXXXX")
    jq --arg filename "$filename" '.entries = [.entries[] | select(.filename != $filename)]' "$index" > "$tmp"
    mv -f -- "$tmp" "$index"
}

prune_cache() {
    local index count bytes victim tmp
    index=$(cache_index_path)
    while :; do
        count=$(jq '.entries | length' "$index")
        bytes=$(jq '[.entries[].bytes] | add // 0' "$index")
        if (( (CACHE_MAX_ENTRIES == 0 || count <= CACHE_MAX_ENTRIES) &&
              (CACHE_MAX_BYTES == 0 || bytes <= CACHE_MAX_BYTES) )); then
            break
        fi
        victim=$(jq -er '.entries | sort_by(.last_used) | .[0].filename' "$index")
        remove_cache_entry "$victim"
    done
    tmp=$(mktemp "$SLOT_CACHE_PATH/.index.XXXXXX")
    jq '.' "$index" > "$tmp"
    mv -f -- "$tmp" "$index"
}

save_slot_file() {
    local cache_name="$1"
    local -a curl_cmd=("${CURL[@]}")
    if [[ "${2:-0}" == 1 ]]; then
        curl_cmd=("${CURL_AUTO[@]}")
    fi
    validate_cache_name "$cache_name"
    "${curl_cmd[@]}" -X POST "$SERVER_URL/slots/$SLOT_ID?action=save" \
        -H 'Content-Type: application/json' \
        -d "$(jq -n --arg filename "$cache_name" '{filename: $filename}')"
}

restore_slot_file() {
    local cache_name="$1"
    local -a curl_cmd=("${CURL[@]}")
    if [[ "${2:-0}" == 1 ]]; then
        curl_cmd=("${CURL_AUTO[@]}")
    fi
    validate_cache_name "$cache_name"
    "${curl_cmd[@]}" -X POST "$SERVER_URL/slots/$SLOT_ID?action=restore" \
        -H 'Content-Type: application/json' \
        -d "$(jq -n --arg filename "$cache_name" '{filename: $filename}')"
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
        save_slot_file "$cache_name" | jq .
        ;;
    snapshot)
        cache_name="${2:-$DEFAULT_CACHE_NAME}"
        validate_cache_name "$cache_name"
        save_slot_file "$cache_name" | jq .
        ;;
    restore)
        cache_name="${2:-$DEFAULT_CACHE_NAME}"
        validate_cache_name "$cache_name"
        restore_slot_file "$cache_name" | jq .
        ;;
    auto-save)
        require_cache_path
        acquire_cache_lock
        ensure_cache_index
        cache_name="agent-$(date +%s)-$$.bin"
        response=$(save_slot_file "$cache_name" 1)
        printf '%s\n' "$response" | jq .
        bytes=$(stat -c '%s' "$SLOT_CACHE_PATH/$cache_name")
        tokens=$(jq -er '.n_saved' <<< "$response")
        if (( tokens == 0 )); then
            rm -f -- "$SLOT_CACHE_PATH/$cache_name"
            echo "No prompt tokens available; automatic cache entry was not retained" >&2
            exit 0
        fi
        update_cache_index "$cache_name" "$bytes" "$tokens"
        prune_cache
        ;;
    auto-restore)
        require_cache_path
        acquire_cache_lock
        ensure_cache_index
        restored=0
        while IFS= read -r cache_name; do
            [[ -n "$cache_name" ]] || continue
            [[ -f "$SLOT_CACHE_PATH/$cache_name" ]] || {
                remove_cache_entry "$cache_name"
                continue
            }
            if response=$(restore_slot_file "$cache_name" 1); then
                printf '%s\n' "$response" | jq .
                touch_cache_entry "$cache_name"
                restored=1
                break
            fi
        done < <(jq -r '.entries | sort_by(.last_used) | reverse[] | .filename' "$(cache_index_path)")
        if (( restored == 0 )); then
            echo "No automatic slot cache entry was restored" >&2
        fi
        ;;
    auto-status)
        require_cache_path
        acquire_cache_lock
        ensure_cache_index
        jq --arg path "$SLOT_CACHE_PATH" --argjson max_bytes "$CACHE_MAX_BYTES" --argjson max_entries "$CACHE_MAX_ENTRIES" --argjson auto_timeout "$CACHE_AUTO_TIMEOUT" \
            '{path:$path,max_bytes:$max_bytes,max_entries:$max_entries,auto_timeout:$auto_timeout,entries:.entries,total_bytes:([.entries[].bytes] | add // 0)}' \
            "$(cache_index_path)"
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
