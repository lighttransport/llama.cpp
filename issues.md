# Qwen3.5 KV Cache Invalidation in llama.cpp with Claude Code

Investigated: 2026-03-24

## Problem

When using Qwen3.5 models via llama.cpp server from Claude Code, the KV cache is invalidated on every request, forcing full prompt re-processing (~24K+ token system prompt). This causes 2-3 minute delays per request.

Log message: `"forcing full prompt re-processing due to lack of cache data (likely due to SWA or hybrid/recurrent memory"`

Reference: https://zenn.dev/syoyo/articles/a4f11cd929f5e7

## Root Causes

### 1. Claude Code Attribution Header (Client-side, fixable NOW)

Claude Code injects a changing `CLAUDE_CODE_ATTRIBUTION_HEADER` into each request. Since llama.cpp matches the token prefix byte-for-byte, any change in the system prompt invalidates the entire KV cache.

**Fix:** Add to `~/.claude/settings.json`:
```json
{
  "env": {
    "CLAUDE_CODE_ATTRIBUTION_HEADER": "0"
  }
}
```

Confirmed working by multiple users in [#20003](https://github.com/ggml-org/llama.cpp/issues/20003).

### 2. Hybrid/Recurrent Model Architecture (llama.cpp limitation, partially addressed)

Qwen3.5 is a hybrid model with recurrent (SSM/DeltaNet) layers. Unlike pure transformer models, recurrent layers maintain a single state updated per token — they cannot do traditional prefix caching. Only periodic state snapshots (checkpoints) allow partial reuse.

Key merged PRs:
- [#20087](https://github.com/ggml-org/llama.cpp/pull/20087) — adds `--checkpoint-every-nb N` flag (creates checkpoints every N batches)
- [#20288](https://github.com/ggml-org/llama.cpp/pull/20288) — makes 2 checkpoints near end of prompt processing

**Important:** `--swa-full` does NOT help hybrid/recurrent models (only SWA-only models). [#20291](https://github.com/ggml-org/llama.cpp/pull/20291) added a warning for this.

**Status: NOT definitively fixed.** The most comprehensive fix attempt ([PR #20428](https://github.com/ggml-org/llama.cpp/pull/20428)) was closed without merging. Open issues [#19794](https://github.com/ggml-org/llama.cpp/issues/19794), [#19977](https://github.com/ggml-org/llama.cpp/issues/19977), [#19908](https://github.com/ggml-org/llama.cpp/issues/19908) confirm users still hit this.

### 3. Multimodal (--mmproj) Path Bug (FIXED)

Loading the vision encoder caused KV truncation to fail. Fixed by [#19849](https://github.com/ggml-org/llama.cpp/pull/19849) and [#19877](https://github.com/ggml-org/llama.cpp/pull/19877) (both merged). Only relevant if you use `--mmproj`.

## Recommended Workarounds (priority order)

1. **Set `CLAUDE_CODE_ATTRIBUTION_HEADER=0`** in `~/.claude/settings.json` — this alone may solve the problem if the attribution header is the primary cause
2. **Use `--checkpoint-every-nb 3`** when launching llama-server — creates frequent checkpoints for hybrid model cache reuse
3. **Use `--ctx-checkpoints N`** to allow more stored checkpoints
4. **Don't use `--mmproj`** unless you need vision capabilities
5. **Don't use `--cache-ram 0`** — it silently disables all cross-request prompt caching
6. **Use latest llama.cpp build** (b8123+) to get all merged fixes

## Relevant GitHub Issues

| Issue | Title | Status |
|-------|-------|--------|
| [#20225](https://github.com/ggml-org/llama.cpp/issues/20225) | Qwen 3.5 Full prompt re-processing on every turn | Closed |
| [#20003](https://github.com/ggml-org/llama.cpp/issues/20003) | Qwen3.5-35B-a3b full prompt re-processing with Claude Code | Closed (workaround) |
| [#19858](https://github.com/ggml-org/llama.cpp/issues/19858) | Qwen3.5 always re-processes the full prompt | Closed |
| [#19794](https://github.com/ggml-org/llama.cpp/issues/19794) | Qwen3-Coder-Next forces full re-processing | **Open** |
| [#19977](https://github.com/ggml-org/llama.cpp/issues/19977) | Qwen3.5-122B loses context cache | **Open** |
| [#18497](https://github.com/ggml-org/llama.cpp/issues/18497) | cache-reuse not effective in qwen3-next | Closed |
| [#20510](https://github.com/ggml-org/llama.cpp/issues/20510) | Improve KV cache prefix management | Closed |

## Comparison: vLLM and SGLang

Investigated whether the same hybrid model prefix caching issue exists in vLLM and SGLang.

### vLLM — Same issue exists, NOT solved

vLLM has the infrastructure for hybrid model prefix caching (the `SupportsMambaPrefixCaching` protocol and Hybrid KV Cache Manager), and several other hybrid models have implemented it (Jamba, Bamba, Mamba, Mamba2, Falcon-H1, Nemotron-H, Zamba2, GraniteMoEHybrid). However, **Qwen3.5 does NOT implement this protocol**, so prefix caching yields near-zero hit rates.

- [#36493](https://github.com/vllm-project/vllm/issues/36493) (Open) — Prefix cache hit rate on Qwen3.5-35B-A3B is ~0%, compared to ~20% on older Qwen3-30B-A3B. Confirmed root cause: Qwen3.5 model class does not implement `SupportsMambaPrefixCaching`.
- [#25874](https://github.com/vllm-project/vllm/issues/25874) (Open) — Feature request to enable Automatic Prefix Caching for Qwen3-Next hybrid attention. High community demand, no official timeline.
- The [Qwen3.5 usage guide](https://docs.vllm.ai/projects/recipes/en/latest/Qwen/Qwen3.5.html) warns: "Prefix caching for Mamba cache 'align' mode is currently experimental."
- With TP=2, the minimum cacheable prefix is 2048 tokens due to block size alignment, further reducing cache hits.
- No workarounds available — passing `--enable-prefix-caching` is essentially non-functional for Qwen3.5's Mamba layers.

### SGLang — Partial solution, actively evolving

SGLang has a more advanced approach via **MambaRadixCache**, a specialized radix tree that stores both KV cache indices and Mamba/SSM state per node. However, it is incomplete.

- **V2 `extra_buffer` scheduler strategy** enables "branching point caching" for Mamba states. This is the closest to working prefix caching for hybrid models. Requires `--mamba-scheduler-strategy extra_buffer --page-size 64`.
- **V1 `no_buffer`** (default) has no branching point caching — similar to llama.cpp behavior.
- **Known limitations:**
  - FlashInfer GDN prefill kernel has **no radix cache support** ([#18590](https://github.com/sgl-project/sglang/issues/18590)), so the optimized prefill path cannot benefit from prefix caching.
  - Speculative decoding (SpecV2) conflicts with radix cache mechanics (PR #12892 on hold).
  - V2 strategy increases Mamba state memory, reducing max concurrency.
  - Page size constrained to align with FLA_CHUNK_SIZE (64).
  - Cache implementations (RadixCache, MambaRadixCache, SWARadixCache) are diverged copies with inconsistent behavior — unification refactor in progress ([#20415](https://github.com/sgl-project/sglang/issues/20415), Stage 1).
- [#20069](https://github.com/sgl-project/sglang/issues/20069) (Open) — Tracking Qwen3.5 bugs, numerous open items.
- [#18590](https://github.com/sgl-project/sglang/issues/18590) (Open) — Tracking Qwen3.5 optimizations, radix cache conflicts noted.
- [#12826](https://github.com/sgl-project/sglang/issues/12826) (Closed/inactive) — HiCache for hybrid LLMs was abandoned.

### Summary Table

| Feature | llama.cpp | vLLM | SGLang |
|---------|-----------|------|--------|
| Qwen3.5 prefix caching | Partial (checkpoints) | Not working (~0% hit rate) | Partial (V2 extra_buffer) |
| Infrastructure exists | Checkpoint system | `SupportsMambaPrefixCaching` protocol | MambaRadixCache |
| Qwen3.5 implements it | Partially (checkpoint-every-nb) | **No** | Partially (V2 only) |
| Status | Open issues, no complete fix | Open issues, no timeline | Active refactor in progress |
| Best workaround | `--checkpoint-every-nb 3` | None | `--mamba-scheduler-strategy extra_buffer` |

## Bottom Line

The hybrid model prefix caching problem is **an industry-wide issue, not specific to llama.cpp**. All three major inference frameworks (llama.cpp, vLLM, SGLang) struggle with it because Qwen3.5's recurrent/GDN layers fundamentally cannot do traditional KV prefix caching.

- **llama.cpp** has partial mitigations via checkpoint system
- **vLLM** has the infrastructure but Qwen3.5 hasn't implemented the required protocol — currently non-functional
- **SGLang** is the most advanced with MambaRadixCache + V2 strategy, but still incomplete and actively being reworked

For Claude Code specifically, the first fix remains: set `CLAUDE_CODE_ATTRIBUTION_HEADER=0` to eliminate the client-side prefix mutation. The hybrid architecture limitation is a deeper problem being worked on across all frameworks.
