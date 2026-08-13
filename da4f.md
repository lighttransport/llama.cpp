# DeepSeek V4 Flash local inference findings

Snapshot: 2026-07-30

This document records measurements and failure modes observed while running the Unsloth `DeepSeek-V4-Flash-UD-IQ2_M` GGUF with llama.cpp. Results are specific to the hardware, build, model files, and launcher described below.

## Hardware and model

- CPU: AMD Ryzen Threadripper 1950X, 16 cores / 32 threads, AVX2
- RAM: 128 GiB
- GPU: NVIDIA GeForce RTX 5060 Ti, 16 GiB VRAM
- Q2 model: `/mnt/disk1/models/ds4f/DeepSeek-V4-Flash-UD-IQ2_M-00001-of-00003.gguf`
- Q2 size: about 84.7 GiB across three shards
- Model context capability: 1M tokens
- Tested working context: 819,200 tokens, one slot
- llama.cpp build: `build-cuda-sm120-znver1`

The launcher is `run-ds4f.sh`. It is currently an untracked local file.

## 2026-08-03 speed retest

The full 0731 MXFP4 model was retained at:

```text
/mnt/disk2/models/ds4f-0731-gguf/
```

A Q3_K_M re-quantization was created at:

```text
/mnt/disk2/models/ds4f-0731-q3-k-m/
```

It contains 18 shards totaling about 127 GiB. The conversion used
`llama-quantize --allow-requantize --keep-split`; its estimated size is
129,045 MiB and 3.81 BPW.

The speed launcher is `run-ds4f-speed.sh`. It defaults to the combined
CUDA/ROCm build, RX 9070 XT only, 4K context, Q8 K/V, Flash Attention, and a
1 GiB VRAM reserve. The best measured configuration was:

```bash
DS4F_MODEL_QUANT=q3-k-m \
DS4F_N_CPU_MOE=40 \
DS4F_THREADS=12 \
./run-ds4f-speed.sh
```

Measured decode throughput with `llama-bench`, 16 prompt tokens and 256
generated tokens:

| Model and placement | Threads | Decode |
| --- | ---: | ---: |
| Full MXFP4, all MoE on CPU | 12 | 7.33 tok/s |
| Q3_K_M, first 40 MoE layers on CPU | 12 | 8.57 tok/s |
| Q3_K_M, first 40 MoE layers on CPU | 16 | 8.33 tok/s |
| Q3_K_M, first 40 MoE layers on CPU | 24 | 8.31 tok/s |
| Existing IQ3_XXS, first 40 MoE layers on CPU | 24 | 7.88 tok/s |

The 10 tok/s target was not reached within the allowed Q3/IQ3 quality budget.
Q3_K_M is the retained speed candidate; IQ3_XXS is slower on this
Threadripper 1950X/9070 XT configuration. Reaching 10 tok/s would require a
more aggressive quantization or a separate speculative-decoding strategy.

## 2026-08-14 Q3_K_M 512/256 confirmation and basic coherence check

A fresh mmap-backed ROCm benchmark of the retained Q3_K_M split GGUF completed
on the RX 9070 XT with the quality-oriented speed profile: 12 CPU threads,
40 CPU MoE layers, all other eligible layers offloaded, Q8 K/V cache, Flash
Attention, and `--no-op-offload`.  `llama-bench` used a single repetition,
512 prompt tokens, and 256 generated tokens:

| Test | Throughput |
| --- | ---: |
| pp512 | 22.50 tok/s |
| tg256 | 8.75 tok/s |

The model occupied approximately 14.4 GiB of the RX 9070 XT's 16 GiB VRAM
while loaded and released it cleanly at exit.  An earlier `--load-mode none`
attempt stalled while cold-reading the 127 GiB split model; the mmap-backed
run is the valid measurement above.

For a basic deterministic coherence check, the model-provided chat template
was used with a request for a Python Fibonacci function with validation and a
docstring (`temperature=0`, `top-k=1`, seed 1).  It produced coherent planning:
it selected an iterative implementation, identified integer/negative input
validation, and considered the conventional `F(0)=0` definition.  The
96-token output cap interrupted its reasoning, so this is only a smoke test,
not a coding benchmark, perplexity result, or quantitative quality claim.
That run reported 14.2 tok/s prompt processing and 9.0 tok/s generation.

## Further optimization opportunities

The following experiments are ordered from the lowest-risk changes to the
largest quality or implementation trade-offs. None has been adopted as the
default profile yet.

### 1. Tune the Q3 runtime envelope

- Benchmark `--batch-size` and `--ubatch-size` pairs such as `256/64`,
  `512/128`, and `1024/256`. Decode was best at 12 CPU threads, but prompt
  throughput may prefer a different batch setting.
- Test `--repack` versus `--no-repack` for the Q3 model. Repacking can help
  selected CPU tensor types but adds startup work and has previously exposed
  instability on CPU-only paths.
- Test `--no-op-offload` only as a controlled comparison. It may reduce
  synchronization for CPU-resident expert work, but normally lowers GPU
  utilization.
- Keep `--fit-target` near 1 GiB for the display-free RX 9070 XT. Lowering it
  further may gain one more expert tensor but leaves too little recovery room
  for allocator overhead.

### 2. Use finer-grained expert placement

`--n-cpu-moe` places experts at layer granularity. The Q3 model has 43 blocks,
and the largest safe layer placement is currently `n_cpu_moe=40`. A targeted
`--override-tensor` experiment could place only selected expert matrices from
the next layer on the GPU, filling otherwise unused VRAM more efficiently.
This must be tested one tensor family at a time; the earlier single-GPU-expert
experiment produced corrupt output and a segfault, so correctness and clean
shutdown are mandatory acceptance gates.

### 3. Improve CPU-side expert throughput

The active MoE weights still spend most of each decode step on the
Threadripper 1950X. Useful low-level experiments are:

- Build the CPU backend with Zen1/native tuning and compare it with the current
  AVX2/Haswell-dispatched build.
- Benchmark explicit CPU affinity masks for 8, 12, and 16 physical cores;
  avoid assuming SMT threads improve memory-bound expert evaluation.
- Compare `--numa distribute` and the default single-NUMA behavior, although
  this machine reports one NUMA node and a large gain is unlikely.
- Measure memory bandwidth and page-fault behavior during decode. Explicit
  hugetlb pages are unlikely to help the file-backed GGUF path; transparent
  hugepages or `mlock` should only be retained if a controlled benchmark shows
  a repeatable gain.

### 4. Selective mixed quantization

The current Q3_K_M conversion requantizes the already-MXFP4 experts and also
reduces many attention and embedding tensors. A quality-oriented mixed model
could preserve attention projections, token embeddings, and the output tensor
at Q4/Q5/Q6 while using Q3 for the largest expert matrices. This would trade
some of the 8.57 tok/s gain for better coding fidelity.

The next quality/speed step is a calibrated IQ3 or IQ2 conversion using
`llama-imatrix` and representative code, text, and long-context samples. IQ3
was slower than Q3 in the current placement, so it should only be revisited
with an improved tensor mix or more GPU-resident expert work. IQ2 is the first
likely quantization to cross 10 tok/s, but it requires explicit acceptance of
larger quality loss.

### 5. Speculative or multi-token decoding

Speculative decoding could raise output tok/s without reducing the main model
precision, provided a compatible small draft model has a high acceptance rate.
The converted 0731 GGUF currently skips DeepSeek-V4 MTP/DSpark tensors, so
native MTP speculation would require extending the conversion and validating
those tensors. A separate draft model is simpler to prototype, but its token
agreement with DeepSeek-V4 must be measured before expecting a gain.

### 6. Multi-GPU and backend comparisons

The RX 9070 XT-only path is currently preferred. CUDA+ROCm layer splitting
gave only a small decode improvement on the full model, while Vulkan hetero
was substantially slower. Re-test hetero placement only after Q3 or IQ2
changes the memory balance; otherwise PCIe synchronization is likely to erase
the benefit.

Every optimization candidate should use the same 4K prompt/256-token decode
benchmark, report prompt and decode tok/s separately, and pass the generated
C++ compile, randomized, large-input, and sanitizer checks before adoption.

## Recommended Q2 execution configuration

The best measured decode path keeps the dense/non-MoE work and KV cache on the GPU while placing MoE expert tensors on the CPU:

```text
--device CUDA0
--gpu-layers all
--cpu-moe
--split-mode none
--flash-attn on
--ctx-size 819200
--parallel 1
--threads 12
--threads-batch 12
--batch-size 512
--ubatch-size 128
--ctx-checkpoints 4
--cache-type-k q8_0
--cache-type-v q8_0
```

The launcher currently uses `--load-mode none`. CPU repacking only covers about 2.125 GiB, consisting of two MXFP4 tensors. Most IQ2/IQ3 expert tensors do not have a useful AVX2 repack path, so the observed hybrid speed is primarily from GPU placement rather than broad CPU prepacking.

The Q2 preflight estimate at 819,200 context was:

- Host allocation: about 80,439 MiB
- Host allocation plus safety reserve: 96,823 MiB
- GPU allocation: about 11,247 MiB
- GPU allocation plus safety reserve: 12,783 MiB
- Host reserve: 16,384 MiB
- VRAM reserve: 1,536 MiB
- Maximum accepted swap use: 8,192 MiB

The launcher rejects memory-affecting command-line overrides because they would invalidate the preflight estimate. It exits before model loading when RAM, VRAM, or swap checks fail.

## Performance measurements

### Core benchmarks

| Configuration | Prefill | Decode | Notes |
| --- | ---: | ---: | --- |
| Hybrid CPU MoE + GPU, short benchmark | 21.36 tok/s at pp512 | 8.05 tok/s at tg64 | Preferred configuration |
| Hybrid with one GPU expert | Not retained | 8.23 tok/s | Output corruption and a later segfault; rejected |
| CPU-only mmap, F16 KV, 819,200 context | Not recorded | 3.63 tok/s | Stable no-repack path |
| CPU-only mmap, BF16 KV, 819,200 context | Not recorded | 3.34 tok/s | Slower than F16 on this CPU |
| CPU-only non-mmap repack | N/A | N/A | Segfaulted |

The small gain from putting one expert on the GPU was not worth the correctness and stability failures.

### Long generation

A raw `/completion` request generated exactly 16,384 tokens:

- Prompt: 84 tokens
- Prefill: 16.11 tok/s
- Decode: 7.835 tok/s
- Decode time: 2,091.02 seconds
- Total time: 2,096.23 seconds
- Saved response: `/tmp/ds4f-cpp-16k-response.json`

This was a valid throughput workload but not a valid code-generation result. The request used raw completion semantics and `ignore_eos=true`, causing fabricated prompt continuation and repetition.

### Code-analysis workload

The 4,160-byte `common/unicode.cpp` source was used for a code-review test:

- Prompt: 1,587 tokens
- Prefill: 18.3566 tok/s
- Output: 1,200 tokens
- Decode: 7.8228 tok/s
- Saved response: `/tmp/ds4f-unicode-analysis.json`

The answer found several genuine UTF-8 validation problems but also made material mistakes. It incorrectly described the F5-F7 handling, confused the encoder's upper bound before correcting itself, and used an incorrect overlong threshold in one place. The result is useful as a review lead, not as an authoritative review.

## Correct chat invocation

Use `/v1/chat/completions`, not `/completion`, for instruct behavior. Let the model stop at EOS.

```json
{
  "messages": [
    {"role": "user", "content": "Write a small C++ program."}
  ],
  "chat_template_kwargs": {
    "thinking": false
  },
  "temperature": 0.6,
  "top_p": 0.95,
  "top_k": 20,
  "max_tokens": 1024
}
```

The embedded GGUF chat template is the current expanded Unsloth DeepSeek-V4 template. It supports:

- Non-thinking: `thinking=false` or `enable_thinking=false`
- Think High: `thinking=true`, `reasoning_effort="high"`
- Think Max: `thinking=true`, `reasoning_effort="max"`

Think Max injects a strong maximum-effort system instruction and is intended for contexts of at least 384K tokens. DeepSeek's recommended sampling parameters are `temperature=1.0` and `top_p=1.0`, but those settings did not overcome the semantic errors of this IQ2 quant in the local code-review tests.

References:

- https://unsloth.ai/docs/models/deepseek-v4
- https://huggingface.co/unsloth/DeepSeek-V4-Flash-GGUF

## Q2 output-quality experiments

The exact task was a Unicode audit of `common/unicode.cpp`. Ground truth includes decoder acceptance of overlong encodings, surrogate encodings, and values above U+10FFFF; encoder acceptance of surrogates but rejection of values above U+10FFFF; and the suffix-completeness-only behavior of `common_utf8_is_complete`.

| Mode | Outcome | Decode |
| --- | --- | ---: |
| Non-thinking, greedy, compact prompt | Best overall result; natural stop at 836 tokens, but still had two material errors | 6.82 tok/s |
| Think High, unlimited | All 2,400 output tokens were reasoning; final answer was empty | 6.93 tok/s |
| Think High, 800-token reasoning budget | Reached a final answer, but repeated arithmetic errors and hit the total cap | 4.33 tok/s under host contention |
| Think Max, 1,600-token reasoning budget | Invalid continuation-byte example, loop-index confusion, hit 3,200-token cap | 4.73 tok/s under host contention |
| Greedy second-pass verifier | Reproduced the original draft and its known errors | 6.27 tok/s |
| Focused encoder-only question | Correctly found the `> U+10FFFF` throw, but calculated the surrogate bytes incorrectly | 1.81 tok/s under heavy contention |

Relevant responses:

- `/tmp/ds4f-q2-unicode-greedy-compact.json`
- `/tmp/ds4f-q2-unicode-think-high.json`
- `/tmp/ds4f-q2-unicode-think-high-budget800.json`
- `/tmp/ds4f-q2-unicode-think-max-budget1600.json`
- `/tmp/ds4f-q2-unicode-greedy-verified.json`
- `/tmp/ds4f-q2-encoder-focused.json`

For exact code analysis, the best Q2 request profile tested was:

```json
{
  "chat_template_kwargs": {
    "thinking": false
  },
  "temperature": 0.0,
  "top_p": 1.0,
  "top_k": 1,
  "repeat_penalty": 1.0
}
```

Use short, focused questions, request a compact answer, and independently verify arithmetic and exact branch conditions. Extended reasoning increased verbosity and did not improve correctness. IQ2_M should not be trusted for exact bit arithmetic or security review without external validation.

The existing `run-ds4f.sh` sampling defaults were not changed because no tested global sampling change consistently improved correctness. Request-level overrides are safer: keep the current general-purpose defaults for ordinary generation and use the greedy compact profile for exact review tasks.

## KV cache findings

At 819,200 context:

- Q8 K/V is the preferred hybrid configuration and fits the 16 GiB GPU with limited headroom.
- CPU-only F16 KV decoded faster than BF16 KV on this machine.
- Q4 KV would provide more VRAM headroom for a larger quant or a context closer to 1M, at a possible quality cost.
- Multiple simultaneous 1M contexts do not fit the current VRAM target without substantially reducing KV precision or changing placement.

## Offline prepack investigation

No offline-prepacked model format was implemented. A robust implementation would require a versioned sidecar or derived model artifact carrying backend, CPU feature, tensor layout, alignment, and source-model identity metadata. Writing transformed tensors directly into the original GGUF would be unsafe and difficult to maintain.

On this AVX2 CPU, the current model exposes too little repackable data to justify a large format change. mmap/no-repack remains the safe portable path. The hybrid GPU configuration is the practical path to approximately 8 decode tok/s.

## Q3 download and validated fit

The selected upgrade is `UD-IQ3_XXS`, approximately 103 GB decimal / 95.9 GiB, split into four shards:

```text
DeepSeek-V4-Flash-UD-IQ3_XXS-00001-of-00004.gguf
DeepSeek-V4-Flash-UD-IQ3_XXS-00002-of-00004.gguf
DeepSeek-V4-Flash-UD-IQ3_XXS-00003-of-00004.gguf
DeepSeek-V4-Flash-UD-IQ3_XXS-00004-of-00004.gguf
```

They are being downloaded into `/mnt/disk1/models/ds4f` from the verified upstream commit `85ce4196ab6e82852e25dfec2b7e2beaae56f5f1`.

The download completed on 2026-07-30. Shards 1-3 completed through aria2. Shard 4 stalled after repeated HTTP 403 responses, so it was downloaded again with curl, verified against its upstream size and SHA-256, and installed under the final shard name.

Verified shard 4 metadata:

```text
size:   4071015712 bytes
sha256: 9eea1aa152d81a689e01a0d3cd25d33b43fa92fe4dc473aa65ba8eaa88234e55
```

The stalled aria2 shard and control file were preserved as `.gguf.aria2-partial` and `.gguf.aria2.stale`. They can be removed later after the full shard set passes loading and inference validation.

Use these checks:

```bash
du -ch /mnt/disk1/models/ds4f/DeepSeek-V4-Flash-UD-IQ3_XXS-*.gguf
find /mnt/disk1/models/ds4f -maxdepth 1 -name 'DeepSeek-V4-Flash-UD-IQ3_XXS-*.aria2'
```

All four GGUF files now exist at their exact upstream logical sizes, and no active `.aria2` control files remain.

The 819,200-context plan was reduced after the desktop X11 session crashed. The validated safer launch uses:

- Context: 409,600 tokens
- Threads: 12
- Q8_0 K/V cache
- All non-MoE layers offloaded to CUDA; MoE tensors remain on the CPU
- 16 GiB host reserve and 4.5 GiB VRAM reserve

`llama-fit-params` estimated 91,655 MiB host allocation and 10,018 MiB GPU allocation. Preflight passed with 123,960 MiB RAM available, 14,796 MiB VRAM free, and 820 MiB swap already in use. The model loaded in 3 minutes 10 seconds. After loading, approximately 30 GiB host RAM and 4.4 GiB VRAM remained available, and the model process had zero swapped pages.

Q3 smoke results:

- Non-thinking: 12.36 prompt tok/s and 7.78 decode tok/s. It incorrectly reported `10` for `std::accumulate({1,2,3,4}, 1)`.
- Thinking: 12.18 prompt tok/s and 6.40 decode tok/s. It correctly reported `11` and explained the initial accumulator value.

Q3 therefore improves the usable reasoning path, but non-thinking mode remains unreliable even on a trivial arithmetic/code-analysis test. Use thinking mode when correctness matters.

## Q3 context profiles and persistent system-prompt cache

A reduced-context profile is available for fast compaction validation:

```bash
DS4F_CONTEXT_PROFILE=16k-agent ./run-ds4f.sh
```

This uses a 16,384-token context, a conservative 26-layer offload, the chronological agent template, and a 7 GiB runtime reserve. Pair it with `DS4F_CODEX_CONTEXT_WINDOW=16384` and `DS4F_CODEX_COMPACT_LIMIT=12288` when testing automatic compaction.

`run-ds4f.sh` now defaults to the 32k agent profile:

```bash
./run-ds4f.sh
```

This sets a 32,768-token context, 28 GPU layers, a 7 GiB VRAM reserve, frequent context checkpoints, and `ds4f-agent-template.jinja`. The estimated allocations are 5,550 MiB CUDA and 93,948 MiB host memory. This is the preferred profile for stable local Codex work on a GPU shared with the desktop.

The launcher defaults to the Q3 `DeepSeek-V4-Flash-UD-IQ3_XXS` shards. Select the available Q2 `DeepSeek-V4-Flash-UD-IQ2_M` shards when host-memory headroom is tight:

```bash
DS4F_MODEL_QUANT=q2 DS4F_CONTEXT_PROFILE=16k-agent ./run-ds4f.sh
```

Q2 keeps the same context/offload policy while reducing the estimated 32k host allocation from about 94 GiB to 83 GiB. Its default model alias is `ds4f-q2`; set `DS4F_CODEX_MODEL=ds4f-q2` when connecting Codex. Claude Code's startup prompt is larger than 16k, so use the 32k profile with reduced offload when validating that harness:

```bash
DS4F_MODEL_QUANT=q2 DS4F_CONTEXT_PROFILE=32k-agent DS4F_GPU_LAYERS=16 ./run-ds4f.sh
```

`DS4F_GPU_LAYERS` is a validated numeric override for reducing VRAM use while retaining the selected context profile.

## Laguna-S 2.1 variants

The launcher also supports the local Laguna-S 2.1 GGUFs:

```bash
DS4F_MODEL_QUANT=laguna-iq3 DS4F_CONTEXT_PROFILE=32k-agent ./run-ds4f.sh
DS4F_MODEL_QUANT=laguna-q5  DS4F_CONTEXT_PROFILE=32k-agent ./run-ds4f.sh
```

The IQ3 model is a single 46 GiB file; Q5 uses three shards. Their stable aliases are `laguna-iq3` and `laguna-q5`. Laguna uses its embedded model chat template, so the launcher does not apply `ds4f-agent-template.jinja` to these variants. The initial IQ3 estimate at 32k and 16 GPU layers is about 45 GiB host and 1.9 GiB CUDA before launcher reserves; validate IQ3 before using the Q5 variant.

The 256k profile remains available:

```bash
DS4F_CONTEXT_PROFILE=256k ./run-ds4f.sh
```

This sets a 262,144-token context, 16 GPU layers, and a 5 GiB VRAM reserve. The conservative offload leaves room for the desktop and the long-context KV cache.

The validated 409k profile remains available as a secondary option:

```bash
DS4F_CONTEXT_PROFILE=409k ./run-ds4f.sh
```

This selects the previous 409,600-token context, full non-MoE GPU offload, and 4.5 GiB VRAM reserve.

A cache-stable coding-agent profile is available:

```bash
DS4F_CONTEXT_PROFILE=64k-agent ./run-ds4f.sh
```

This profile uses a 65,536-token context, 16 GPU layers, frequent context checkpoints, and `ds4f-agent-template.jinja`. The conservative offload preserves VRAM headroom for the long-context KV cache. Use this profile when 32k is too small but 256k is unnecessary.

Intermediate profiles are available for staged compaction validation:

```bash
DS4F_CONTEXT_PROFILE=128k-agent ./run-ds4f.sh
DS4F_CONTEXT_PROFILE=192k-agent ./run-ds4f.sh
```

The 128k-agent and 192k-agent profiles use 16 GPU layers, 5 GiB of free-VRAM reserve, frequent checkpoints, and the chronological agent template. Validate them in order before attempting 256k. Override `DS4F_GPU_LAYERS` downward if the desktop or another GPU client reduces available VRAM.

Prompt caching is enabled with an 8 GiB RAM cap and idle-slot saves. The persistent slot-save directory is isolated by model and context profile under `.cache/` (override it with `DS4F_SLOT_SAVE_PATH`). The RAM preflight includes this 8 GiB cache allowance in addition to the 16 GiB host reserve. `DS4F_PROMPT_CACHE_RAM_MIB` can lower or raise the cache budget when host-memory headroom changes.

The SWA profiles now retain 16 context checkpoints with a 512-token minimum spacing. This is intended to bound re-prefill during uninterrupted 256k and 409k agent sessions. The unsupported non-prefix `--cache-reuse` mode is disabled; ordinary longest-common-prefix caching remains enabled.

The server advertises the short model alias `ds4f-q3` for OpenAI-compatible clients.

The launcher performs a runtime VRAM check by default. It waits five minutes for model startup, then polls every five seconds and treats each profile's `FIT_TARGET` as the free-VRAM reserve. The first low reading is logged as a warning; three consecutive low readings, or three consecutive failed telemetry queries, terminate only the child `llama-server` process with SIGTERM and then SIGKILL after 15 seconds if needed. Set `DS4F_RUNTIME_WATCHDOG=0` only for explicit diagnostics. The launcher also defaults to `127.0.0.1`; use `DS4F_HOST` only when remote access is intentional.

Run the non-GPU launcher and wrapper checks with:

```bash
bash tests/test-ds4f-launcher.sh
```

After the server starts, prefill and save a coding system prompt into slot 0:

```bash
./ds4f-system-cache.sh save path/to/system-prompt.txt
```

Restore it after a later server restart:

```bash
./ds4f-system-cache.sh restore
```

For Codex, the most accurate bootstrap cache is a snapshot of the real slot after its first request:

```bash
./ds4f-system-cache.sh snapshot codex-bootstrap.bin
```

Restore that snapshot before starting a later Codex session. Prompt matching discards the old request-specific suffix while retaining the common Codex instruction prefix.

On profiles using the embedded template, a late Responses `developer` item is rewritten to `system` by llama.cpp and moved into the initial system block. This breaks the common prefix even though Codex only appended input items. The private agent template contains llama.cpp's existing developer-role opt-out marker and lets DeepSeek-V4 render the message chronologically. Disk slot restore still does not serialize the server's in-memory rollback checkpoints, so validate changed-suffix reuse separately from exact-prompt restore.

Use `status` to inspect the slot or `erase` to clear it. An alternate cache filename can be passed after the prompt file for `save` or as the second argument for `snapshot` and `restore`. Reuse requires the client request to use the same system-prompt text and chat template. With the single-slot server, subsequent requests automatically target slot 0 unless a different slot is requested.

Validated Codex 0.146 bootstrap on the 256k profile:

- Initial request: 10,334 input tokens, 15.99 prefill tok/s, 48 output tokens, 5.66 decode tok/s, 654.7 seconds total.
- Persistent snapshot: 10,381 tokens, 53,312,164 bytes, saved in 76 ms as `codex-bootstrap.bin`.
- Identical cached request: 10,330 of 10,334 input tokens reused, 4 tokens evaluated in 469 ms, 75 tokens decoded at 6.11 tok/s, 12.75 seconds total.
- Instrumented cached TTFT: first Responses SSE event at 538.6 ms and first generated `*.delta` event at 539.1 ms. This run evaluated 4 uncached tokens in 471 ms.
- Both requests returned the requested `DS4F_CODEX_READY` response.

Codex 0.146 tool-call validation:

- Codex sent nine ordinary Responses `function` tools, five optional `namespace` tools, and `web_search`.
- llama.cpp exposed the ordinary function tools to DS4F. DS4F emitted a valid `exec_command` call for `pwd`, and Codex executed it successfully in the read-only sandbox.
- Across the tool-result request, the 20,751-byte instructions, ordered tool definitions, and original three input items were identical. Codex appended the function call, its output, and a developer item. llama.cpp's developer-to-system workaround moved that final item to the front of the rendered prompt; the private agent template prevents that rewrite.

Use the local wrapper with the agent profile:

```bash
./run-codex-ds4f.sh
./run-codex-ds4f.sh exec --ephemeral "Inspect one file and summarize it."
```

The wrapper selects the Responses API, disables unsupported web search, sets the 32k context and a 24,576-token compaction limit, and leaves shell/edit function tools enabled. To connect it to the 256k profile instead:

```bash
DS4F_CODEX_CONTEXT_WINDOW=262144 DS4F_CODEX_COMPACT_LIMIT=229376 ./run-codex-ds4f.sh
```

Validated Codex 0.146 behavior on the 32k profile:

- Model load completed in 2 minutes 28 seconds.
- Actual loaded VRAM use was 5,974 MiB before inference and 6,884 MiB during the coding test, leaving 8,972 MiB free.
- The 256k `codex-bootstrap.bin` restored successfully because its 10,381-token prompt fits within 32k.
- A first changed request evaluated 8,176 prompt tokens at 16.00 tok/s and decoded 462 tokens at 5.35 tok/s.
- An identical cached retry evaluated 4 tokens in 533 ms and decoded 252 tokens at 5.33 tok/s.
- A changed correction request reused 99 percent of the prompt, evaluated a 152-token suffix, and decoded at 5.35 tok/s.
- The first generated C++ overflow check was incorrect. A focused correction produced a valid pre-multiplication bound check that compiled with `-Wall -Wextra -Werror -pedantic` and passed boundary tests. Generated code still requires independent review and tests.
- A read-only tool loop issued valid shell calls for `pwd`, file discovery, and file inspection, then reported the requested wrapper settings correctly. The first two post-tool requests evaluated 348 and 171 prompt tokens. Returning the entire wrapper through `cat` added 1,314 prompt tokens, so agent tasks should prefer bounded `sed` or `rg` output for large files.

Controlled 32k write/edit/compile/test validation:

- Codex worked in an isolated `/tmp/ds4f-agent-edit-20260731` directory and did not change the llama.cpp worktree.
- The task created a C++17 hexadecimal `uint32_t` parser, an interface header, and an assertion-based test program.
- The initial implementation compiled with `-Wall -Wextra -Werror -pedantic -fsanitize=address,undefined` and passed its functional tests.
- Independent review found a missed design flaw: the `noexcept` parser allocated a temporary `std::string`, so allocation failure could terminate the process. The agent's own tests did not detect this.
- A focused correction request replaced the implementation with a single-pass allocation-free parser and the pre-operation guard `result > (UINT32_MAX - digit) / 16`.
- The agent expanded leading-zero, maximum-value, malformed-input, and overflow tests. The corrected program compiled cleanly and passed under ASan/UBSan with leak detection disabled.
- LeakSanitizer cannot run under the Codex sandbox's ptrace environment. The agent first tried ineffective `LSAN_OPTIONS` settings, observed the second failure, then correctly reran with `ASAN_OPTIONS=detect_leaks=0`.
- Independent verification rebuilt the corrected sources, reran the agent suite, and passed a separate 100,000-value oracle sweep plus boundary and overflow cases.
- Starting the correction as a second ephemeral Codex session caused another full bootstrap prefill despite high token similarity. Resume one Codex session for reviewer/fixer iterations instead of launching separate ephemeral sessions.

This validation passed as an agent execution test but also demonstrated that successful compilation, sanitizers, and generated tests do not replace independent code review.

Persistent reviewer/fixer session validation:

- A non-ephemeral Codex session implemented and tested a C++17 percent decoder in `/tmp/ds4f-agent-resume-20260731`.
- The initial turn evaluated 8,925 prompt tokens in about 560 seconds. The agent generated a contradictory embedded-NUL assertion, observed the runtime failure, repaired the test, removed a duplicate test invocation, and finished with 19 passing tests.
- Independent review requested an overflow-safe remaining-length check, a file-scope hex conversion helper, unused-include cleanup, and exhaustive byte coverage.
- `codex exec resume` reused the same session ID. The server retained the complete prior prefix and evaluated only 510 new prompt tokens in 33 seconds instead of repeating the full bootstrap.
- The resumed agent applied the requested implementation changes and expanded the suite to 25 tests, including all percent escapes from `%00` through `%FF`. The strict ASan/UBSan build and all tests passed.
- An independent rebuild of the corrected files also passed all 25 tests.
- Resume preserved conversation history but used the wrapper process's current directory instead of the first turn's original working directory. `run-codex-ds4f.sh` now accepts `DS4F_CODEX_WORKDIR` so a resumed session can explicitly restore its intended root.
- The agent obeyed the explicit temporary-path restriction, and the llama.cpp worktree status was unchanged by both agent turns.
- The long session grew server VRAM use from about 6.9 GiB to 10.5 GiB as live context and checkpoints accumulated, leaving about 5.3 GiB free. Erasing the 21,272-token slot did not return those CUDA allocations to the driver.
- A clean server shutdown released the model allocations and restored 12.1 GiB free VRAM. Restart the server after long agent sessions when the live allocation falls below the desired desktop reserve; slot erase alone is insufficient.

Use this pattern for a resumed local session:

```bash
DS4F_CODEX_WORKDIR=/tmp/ds4f-agent-resume-20260731 \
./run-codex-ds4f.sh exec resume SESSION_ID "Review feedback and next task."
```

For iterative coding, a persistent resumed session is the preferred DS4F workflow. It retains conversation semantics and recurrent checkpoints while avoiding repeated multi-minute bootstrap prefills.

### Connect Codex to the local llama-server

Start the server and wait for `model loaded` and `listening on http://127.0.0.1:8080`:

```bash
./run-ds4f.sh
```

In another terminal, verify the local endpoint:

```bash
curl -fsS http://127.0.0.1:8080/health
curl -fsS http://127.0.0.1:8080/v1/models
```

The health response should report `{"status":"ok"}`, and the model list should contain `ds4f-q3`.

Restore the saved Codex bootstrap before the first Codex request:

```bash
./ds4f-system-cache.sh restore codex-bootstrap.bin
./ds4f-system-cache.sh status
```

Then run Codex through the wrapper:

```bash
./run-codex-ds4f.sh
./run-codex-ds4f.sh exec --ephemeral "Explain src/llama-context.cpp without editing files."
```

The wrapper checks `/health`, verifies that the requested model alias is loaded, and rejects a Codex context window that differs from the active server context. This prevents silently connecting a 32k Codex client to a server using another profile. Set `DS4F_CODEX_SKIP_PREFLIGHT=1` only when an OpenAI-compatible proxy does not expose llama.cpp's health or model metadata.

To restore a cache immediately before starting a new Codex session:

```bash
DS4F_CODEX_RESTORE_CACHE=codex-32k-bootstrap.bin ./run-codex-ds4f.sh
```

Cache restore is opt-in because restoring slot 0 discards the current in-memory conversation. Do not use it when another client or an existing Codex session is active.

`run-codex-ds4f.sh` supplies these Codex settings:

```text
model = "ds4f-q3"
model_provider = "ds4f"
model_context_window = 32768
model_auto_compact_token_limit = 24576
model_auto_compact_token_limit_scope = "total"

model_providers.ds4f.name = "DS4F llama.cpp"
model_providers.ds4f.base_url = "http://127.0.0.1:8080/v1"
model_providers.ds4f.wire_api = "responses"
model_providers.ds4f.requires_openai_auth = false
model_providers.ds4f.request_max_retries = 0
model_providers.ds4f.stream_max_retries = 0
model_providers.ds4f.stream_idle_timeout_ms = 3600000

web_search = "disabled"
```

The model name must match the `--alias ds4f-q3` argument passed by `run-ds4f.sh`. The base URL includes `/v1`, and `wire_api = "responses"` selects llama.cpp's OpenAI-compatible Responses endpoint. Authentication is disabled because this is a local server without an API key. Retries are disabled so a failed or interrupted long generation is not submitted twice. The one-hour stream idle timeout accommodates the initial multi-minute prompt prefill.

The wrapper accepts environment overrides when Codex needs to target a different server or context profile:

```bash
DS4F_CODEX_BASE_URL=http://127.0.0.1:8080/v1 \
DS4F_CODEX_CONTEXT_WINDOW=32768 \
DS4F_CODEX_COMPACT_LIMIT=24576 \
./run-codex-ds4f.sh exec --ephemeral "Generate a small C++17 example."
```

Keep `DS4F_CODEX_CONTEXT_WINDOW` equal to the context selected by `DS4F_CONTEXT_PROFILE`. Keep the compact limit below the context window; the default reserves 8,192 tokens.

Set `DS4F_CODEX_WORKDIR` when a resumed session must run from a specific repository or temporary workspace:

```bash
DS4F_CODEX_WORKDIR=/path/to/worktree \
./run-codex-ds4f.sh exec resume SESSION_ID "Continue the previous task."
```

Persistent agent cache snapshots are opt-in because they retain conversation state on disk. Set `DS4F_CODEX_AUTO_CACHE=1` or `DS4F_CLAUDE_AUTO_CACHE=1` to restore the newest saved slot before the agent starts and save the completed slot when it exits:

```bash
DS4F_CODEX_AUTO_CACHE=1 \
DS4F_SLOT_CACHE_MAX_BYTES=8589934592 \
DS4F_SLOT_CACHE_MAX_ENTRIES=16 \
./run-codex-ds4f.sh
```

The default cache directory is the server's per-model/context slot directory, for example `.cache/laguna-iq3-32k-agent-slots`. Set `DS4F_SLOT_CACHE_PATH` when the server uses a custom `--slot-save-path`; set `DS4F_CLAUDE_CACHE_PROFILE` for Claude when using a profile other than `32k-agent`. Automatic snapshots are named, indexed, and evicted by least-recent use under both limits. The restored state still goes through llama.cpp's longest-common-prefix matcher, so a changed system prompt or tool schema is safely re-prefilled instead of being treated as an exact hit.

Automatic saving occurs once after the agent process exits, not during every token decode. This keeps large 128K/256K KV writes bounded and avoids adding disk I/O to the generation path. Inspect the persistent index with:

```bash
DS4F_SLOT_CACHE_PATH=.cache/laguna-iq3-32k-agent-slots \
./ds4f-system-cache.sh auto-status
```

The `/models` and `/v1/models` responses now include stable `slug` and `display_name` fields alongside the model identifier, so Codex can load local model metadata without its missing-field fallback. The server still skips unsupported Responses `namespace` tools. Ordinary function tools used for shell commands and file operations remain available.

For the fastest cached startup, keep the system instructions, tool definitions, model alias, and chat template unchanged. Disk slot files contain the prompt state but not the server's in-memory recurrent rollback checkpoints. An identical bootstrap request can reuse the restored state immediately, but an arbitrary changed first request after restart still requires a full recurrent prefill. After that first request creates live checkpoints, follow-up requests can reuse the common prefix. In the validated 32k run, an in-memory follow-up reused 99 percent of the prompt and evaluated only the changed suffix.

The launcher listens on `127.0.0.1` with broad CORS and no API key. Set `DS4F_HOST=0.0.0.0` only for an intentionally isolated network and never expose port 8080 to an untrusted network.

The Codex and Claude wrappers retry the health/model preflight for up to 900 seconds by default. This covers slow multi-shard Q5 startup without weakening the server's VRAM watchdog. Set `DS4F_CODEX_PREFLIGHT_TIMEOUT` or `DS4F_CLAUDE_PREFLIGHT_TIMEOUT` (and the matching `*_PREFLIGHT_INTERVAL`) for a different handoff window.

Current compatibility limitations:

- Optional app and multi-agent integrations use the Responses `namespace` type and are skipped by the current llama.cpp adapter. Core shell-based agent operation uses ordinary `function` tools and works.
- The controlled 32k write/edit/compile/test loop and persistent reviewer/fixer resume loop are validated. Automatic compaction remains pending; use the 16k profile to avoid a multi-hour 240k-token run.
- The 64k chronological-developer agent profile has been memory-sized but still needs an end-to-end Codex timing run after restart.
- The 256k profile still needs a bounded end-to-end tool/edit/compile/test run under the runtime watchdog.

## Claude Code validation

Claude Code can exercise the Anthropic-compatible route against the same local server. The wrapper performs the health/model preflight, sets the stable attribution-header environment, and can restore a saved slot before launching Claude:

```bash
DS4F_CLAUDE_MODEL=ds4f-q3 \
DS4F_CLAUDE_RESTORE_CACHE=claude-bootstrap.bin \
./run-claude-ds4f.sh --permission-mode acceptEdits \
  --print "Make a small C++ edit, compile it with strict warnings, and run its tests."
```

Run this only in an isolated workspace. Record the first and repeated request timings, verify the edit/compile/test result independently, and keep the attribution header disabled so it does not mutate the cached prompt prefix. Codex uses the same slot save/restore helper through `run-codex-ds4f.sh`.

At 819,200 context, `UD-IQ3_S` is too close to the safe host-memory limit, and `UD-Q3_K_M/XL` is not a safe target on 128 GiB RAM plus 16 GiB VRAM.

## Known stability and operational notes

- Raw completion plus `ignore_eos=true` caused runaway repetitive output.
- Moving one expert to the GPU caused corrupt output and a later segfault.
- CPU-only non-mmap repacking segfaulted.
- CPU-only mmap/no-repack worked.
- The current launcher binds `127.0.0.1:8080`, permits broad CORS, and has no API key. Do not override this for an untrusted network.
- The validated Q3 server is configured by `run-ds4f.sh` and listens on port 8080.
