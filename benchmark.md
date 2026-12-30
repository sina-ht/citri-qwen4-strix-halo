# Citri benchmarks on Strix Halo

Hardware: `AMD Radeon 8060S Graphics` (RADV `STRIX_HALO`, PCI `0000:c5:00.0`), 74 GiB device-local heap.
Target: `Qwen4-35B-A3B-Uncensored-Q8_0-00001-of-00002.gguf`
(second shard `-00002-of-00002.gguf` holds the shared PLE table), stock Q8_0 (`general.file_type == 7`).
DFlash2 drafter: `Qwen4-35B-A3B-DFlash2-Q8_0.gguf`.
All runs below are sequential, greedy (`temperature 0`, `top-k 1`, `presence-penalty 0`), with LangFix and
`--gpu 0`. Prompt-eval/decode rates are tokens/s from the engine's timing logs.

## CLI benchmarks

Prompts are plain text rendered with the reasoning-off chat template, so token counts are formatted prompt tokens:
medium = 181 tokens, long = 631 tokens, synthetic 3931 = 3931 tokens, synthetic 4231 = 4231 tokens.

| Prompt | Mode | Batch | Prompt eval | Generation / decode | Notes |
| --- | --- | ---: | ---: | ---: | --- |
| medium 181 | ordinary | 256 | 589.8 t/s (repeat; first run 554.5) | 52.26 t/s (first 52.08) | output identical to Citron |
| medium 181 | DFlash2 fixed width8 | 512 | 564.7 t/s | 84.03 t/s | 17 rounds, 48/108 accepted, 3.706 emitted/round; identical to Citron |
| long 631 | ordinary | 256 | 877.3 t/s | 51.80 t/s | identical to Citron |
| long 631 | DFlash2 adaptive width8 | 512 | 771.3 t/s | 94.79 t/s | adaptive 4 shorter/1 longer, 17 rounds, 47/96 accepted, 3.706 emitted/round; identical to Citron |
| synthetic 3931 | ordinary | 256 | 1174.8 t/s | 50.98 t/s | identical to Citron ordinary batch256 |
| synthetic 3931 | DFlash2 adaptive width8 | 512 | 1123.3 t/s | 78.60 t/s | adaptive 0 shorter/1 longer, 18 rounds, 45/110 accepted, 3.500 emitted/round; 64-token text identical to Citron spec512 |
| synthetic 4231 | ordinary | 768 | 1195.4 t/s | 50.47 t/s | identical to Citron ordinary batch768 |
| synthetic 4231 | DFlash2 adaptive width8 | 512 | 1114.1 t/s | 80.65 t/s | adaptive 1 shorter/1 longer, 18 rounds, 46/105 accepted, 3.500 emitted/round; 64-token text identical to Citron spec512 |

The 4231 speculative adaptive window varies between runs because its cost estimates learn from measured round
times: an earlier migrated run chose longer proposals (46/110 accepted, 63.0 t/s) and an earlier Citron run
gave 84.57 t/s with 46/90 accepted. Outputs and accepted prefixes were unchanged. The 3931 speculative run
matched Citron's batch512 output; ordinary batch256 matched Citron batch256. The known very-long-prompt parity
divergence at ~4231 tokens appears beyond the first 64 generated tokens and remains unresolved.

## Server benchmarks

Server prompt-cache graphs use batch512 for verifier prefill and the framework decode-last-token boundary.
Requests are chat completions with the reasoning-off template, `max_tokens: 64`, `cache_prompt: false`,
greedy sampling, and LangFix/progress-report enabled. Single-run observations:

| Prompt | Engine | prompt_n | prompt_ms | prompt_per_second | predicted_n | predicted_ms | predicted_per_second |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| medium | Citri `Qwen4/StrixHalo` | 181 | 369.36 | 490.04 | 64 | 677.70 | 92.96 |
| medium | Citron | 181 | 346.53 | 522.32 | 64 | 728.33 | 86.50 |
| long | Citri `Qwen4/StrixHalo` | 631 | 848.15 | 743.98 | 64 | 603.75 | 104.35 |
| long | Citron | 631 | 843.04 | 748.48 | 64 | 647.66 | 97.27 |

Server outputs matched Citron byte-for-byte for both prompts. Progress-report stderr lines matched Citron's
llama-server-style format, e.g.:

```text
prompt processing, n_tokens =    128, progress = 0.71, t =   0.16 s / 820.51 tokens per second
...
prompt processing, n_tokens =    181, progress = 1.00, t =   0.37 s / 490.51 tokens per second
n_gen =     64, tg =  92.97 t/s, tg_3s =  94.44 t/s
```

SSE `return_progress` remains independent of the stderr progress-report option.

## Parity and migration notes

The engine was migrated from Citron's Qwen4 Strix Halo implementation to the Citri framework engine conventions:

- Engine name `Qwen4/StrixHalo`, gem `citri-qwen4-strix-halo`, extension path
  `ext/citri/engine/qwen4/strixhalo`, entrypoint `lib/citri/engine/qwen4/strixhalo.rb`.
- Framework `PromptCache` boundary is `ids.size-1` and decode steps the last prompt token. CLI ordinary
  `Generation` retains Citron's fused last-prompt-token optimization; server parity was verified above.
- Framework dynamic penalty handling is retained: penalty input rows carry `HISTORY+2` words and op42 reads
  presence/repetition penalties from offsets 64/65. Citron's penalty-input optimization is not ported.
- Framework compute modes encode arbitrary prompt widths in the subtype (`CITRI_SUBTYPES = 8193`), with new
  `CITRI_FULL_LAST`, `Mode.full_last`, `Mode.head_prompt`, and `Compute.rebegin_extra`.
- Framework images/GPU encoding, KVRegion slots, GPU sessions, VRAMCounter, PCI address, and transfer-file
  support are retained.
- `Graph#record_last_prompt_head` and `Graph#run` link the head lane by `lane * input_width` (8192 for Qwen4
  four-stream trunk rows), fixing the old `lane * @emb` bug that emitted only EOG.
- Stock Qwen4 batch heuristic: tokens <64 or requantized files batch32; 64 <= tokens <4096 verifier512 /
  ordinary256; tokens >=4096 verifier512 / ordinary768; IQ2_XXS/IQ4_XS special cases and looped128 retained.
- DFlash2 adaptive default: on for tokens <64 or >256, off for 64–256; explicit override retained.
- KVRegion allocates one sparse region per verifier graph, so each Vulkan allocation stays under RADV Strix
  Halo's `maxMemoryAllocationSize` (~4 GiB). Session planning subtracts mapped-arena staging peak and caps
  slots by that allocation limit.
- Progress-report `complete` chains the previous `timings.on_progress` handler so SSE `return_progress` and
  stderr progress lines coexist.
- Shader fixes during migration: `qwen4_delta_commit.spv` was rebuilt with `-DCOMMIT` after removing stray
  makefile recipe lines that overwrote it with the plain prompt shader; `qwen4_delta_wave.comp` uses Citron's
  current CHUNK=4 layout. Decode shaders retain the framework penalty-input op42 handling.

Remaining blockers: Qwen4 very-long-prompt parity divergence (~4231 tokens) across batch widths and Vulkan/HIP
references is unresolved without quantization/backend changes; HIP backend integration is infeasible without a
full backend/kernel rewrite; MTP is Qwen35-only. Rejected Qwen4 candidates from Citron's notes remain rejected:
workspace threshold 512, verify-width8 kernel variants, fixed medium batch128/256, confidence cutoff 0.2/0.3/0.5,
DFlash2 width4, `tile_prompt256`, and ordinary tokens>=4096 batch256 (parity win but prefill/server regression).

## Reproduce the results

Build as described in the [README](README.md#building-manually), then run commands from the repository root.
The medium/long prompts are the plain text below; the synthetic prompts repeat the associative-property sentence
260 or 280 times after the base sentence.

```sh
model=Qwen4-35B-A3B-Uncensored-Q8_0-00001-of-00002.gguf
draft=Qwen4-35B-A3B-DFlash2-Q8_0.gguf
ruby -e 'base="Explain briefly what matrix multiplication is. "; repeat="The associative property means that the order of grouping does not change the result. "; print (base + repeat*10).strip' > build/medium.txt
ruby -e 'base="Explain briefly what matrix multiplication is. "; repeat="The associative property means that the order of grouping does not change the result. "; print (base + repeat*40).strip' > build/long.txt
ruby -e 'base="Explain briefly what matrix multiplication is. "; repeat="The associative property means that the order of grouping does not change the result. "; print (base + repeat*260).strip' > build/3931.txt
ruby -e 'base="Explain briefly what matrix multiplication is. "; repeat="The associative property means that the order of grouping does not change the result. "; print (base + repeat*280).strip' > build/4231.txt
```

The measured prompts used the same constructions (10/40 repeats for medium/long and 260/280 repeats for the
synthetic long prompts).

Ordinary medium/long:

```sh
bin/citri-engine --model "$model" --context-size 4096 --max-output-tokens 64 \
  --reasoning off --temperature 0 --top-k 1 --presence-penalty 0 --langfix --gpu 0 < build/medium.txt
bin/citri-engine --model "$model" --context-size 4096 --max-output-tokens 64 \
  --reasoning off --temperature 0 --top-k 1 --presence-penalty 0 --langfix --gpu 0 < build/long.txt
```

DFlash2 medium/long:

```sh
bin/citri-engine --model "$model" --draft "$draft" --context-size 4096 --max-output-tokens 64 \
  --reasoning off --temperature 0 --top-k 1 --presence-penalty 0 --langfix --gpu 0 < build/medium.txt
bin/citri-engine --model "$model" --draft "$draft" --context-size 4096 --max-output-tokens 64 \
  --reasoning off --temperature 0 --top-k 1 --presence-penalty 0 --langfix --gpu 0 < build/long.txt
```

Synthetic long prompts use context 8192:

```sh
bin/citri-engine --model "$model" --context-size 8192 --max-output-tokens 64 \
  --reasoning off --temperature 0 --top-k 1 --presence-penalty 0 --langfix --gpu 0 < build/3931.txt
bin/citri-engine --model "$model" --draft "$draft" --context-size 8192 --max-output-tokens 64 \
  --reasoning off --temperature 0 --top-k 1 --presence-penalty 0 --langfix --gpu 0 < build/3931.txt
bin/citri-engine --model "$model" --context-size 8192 --max-output-tokens 64 \
  --reasoning off --temperature 0 --top-k 1 --presence-penalty 0 --langfix --gpu 0 < build/4231.txt
bin/citri-engine --model "$model" --draft "$draft" --context-size 8192 --max-output-tokens 64 \
  --reasoning off --temperature 0 --top-k 1 --presence-penalty 0 --langfix --gpu 0 < build/4231.txt
```

Server reproduction (start the server, then POST chat completions):

```sh
citri -I lib -e Qwen4/StrixHalo --listen 127.0.0.1:8080 \
  --model "$model" --draft "$draft" --enable-langfix --enable-progress-report --gpu 0 \
  --context-size 4096 --reasoning off --temperature 0 --top-k 1 --seed 1 --presence-penalty 0
```

POST `/v1/chat/completions` with `messages: [{role:'user', content: prompt}]`,
`chat_template_kwargs: {enable_thinking: false}`, `temperature: 0`, `top_k: 1`, `seed: 1`,
`presence_penalty: 0`, `max_tokens: 64`, `stream: false`, `cache_prompt: false`.
