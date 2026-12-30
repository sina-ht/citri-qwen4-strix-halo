**This is a Qwen4 engine running on Citri framework, optimized for Strix Halo, heavily borrowed code from [RX 7900 XTX engine](https://github.com/kazuho/citri-qwen4-rx7900xtx). See [Citri](https://github.com/kazuho/citri) for the framework.**

**Citron has become [Citri](https://github.com/kazuho/citri): a runtime, and engines that each run one model on one kind of hardware, distributed as RubyGems. This repository is the Citri engine for Qwen4 on Strix Halo (`Qwen4/StrixHalo`).**

**Engines for other hardware, including macOS, are listed on the [Citri wiki](https://github.com/kazuho/citri/wiki).**

# Citri for Qwen4 on Strix Halo

This engine targets Qwen4-35B-A3B on a single Strix Halo integrated RDNA 3.5 GPU (`AMD Radeon 8060S Graphics`, RADV `STRIX_HALO`, or the 8050S/8040S/890M variants). It defaults to a **256K-token context** (262,144 tokens shared by the prompt and response). The stock Qwen4-35B-A3B-Uncensored Q8_0 file has about 34 GiB of trunk weights and fits Strix Halo's 74 GiB device-local heap.

The table below shows measured throughput in tokens/s on the local stock Q8_0 model and Q8_0 DFlash2 drafter. Prompts are the medium (181-token) and long (631-token) matrix-multiplication prompts in `benchmark.md`; ordinary and speculative runs use greedy decoding, LangFix, and the automatic Strix Halo prefill batch.

| Workload | Prefill (ordinary) | Decode (ordinary) | Prefill (DFlash2) | Decode (DFlash2) |
| --- | ---: | ---: | ---: | ---: |
| Medium, 181 tokens | 589.8 | 52.26 | 564.7 | 84.03 |
| Long, 631 tokens | 877.3 | 51.80 | 771.3 | 94.79 |

[Benchmarks](benchmark.md#cli-benchmarks) · [Server benchmarks](benchmark.md#server-benchmarks) · [Parity and migration notes](benchmark.md#parity-and-migration-notes) · [Reproduction](benchmark.md#reproduce-the-results)

This repository is the `Qwen4/StrixHalo` engine of Citri. The `citri` command, its OpenAI-compatible server and the chat UI come from the [citri core repository](https://github.com/kazuho/citri).

## Install Using Gem

Installing the gem builds the engine. It needs Ruby 3.2 or later with its development headers, Git and Git LFS, CMake, GNU Make, C and C++ compilers with OpenMP, Vulkan headers and loader, `glslc` from shaderc 2025.2 or later, SPIR-V Tools and `unzip`.

```sh
gem install citri-qwen4-strix-halo
citri --engine Qwen4/StrixHalo --listen
```

The gem brings in the `citri` gem and fetches the llama.cpp and LangFix commits it pins. `citri` then serves the OpenAI-compatible endpoint at `http://127.0.0.1:8080/v1` and the chat UI at `http://127.0.0.1:8080/`.

The first start downloads the following into the Hugging Face cache. Later starts reuse them, also offline.

| Download | From |
| --- | --- |
| Qwen4-35B-A3B-Uncensored Q8_0 model, two shards (~57 GB total) | [AtomicChat](https://huggingface.co/AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF) |
| DFlash2 drafter (BF16, 0.8 GB), gufo-org's conversion of [RadixArk's](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) | [gufo-org](https://huggingface.co/gufo-org/Qwen4-35B-A3B-DFlash2-GGUF) |
| Vision projector (BF16, 0.9 GB) | [AtomicChat](https://huggingface.co/AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF) |

The preset model is `atomic:q8_0`; `unsloth:q8_0` selects Unsloth's Qwen4-35B-A3B Q8_0 shards. A local GGUF path runs the first shard and the engine finds the second shard (`-00002-of-00002.gguf`) in the same directory.

On Strix Halo, the server keeps as many sessions as fit beside the image encoder by default, subject to Vulkan's per-allocation limit (about 4 GiB on RADV Strix Halo). The KV region is allocated one sparse region per verifier group, so multi-session caches and full-context KV caches fit within that limit. Use `--gpu-sessions N` to limit resident sessions; other sessions move to main memory or the spill file.

The main options are:

- `-m MODEL`: the model to run. `atomic:q8_0` is the default, and `unsloth:q8_0` is the other preset. A path runs a local GGUF: pass its first shard, and the engine finds the second in the same directory.
- `--listen [HOST:]PORT`: listen on another address. Without `--listen`, `citri` answers one prompt from stdin; the answer goes to stdout and the reasoning to stderr.
- `--context-size N`: the longest session, in tokens (default 262,144, or less to fit in GPU memory).
- `--parallel N`: answer up to N requests at a time, in turns of about a second (default 1).
- `--gpu-sessions N`: keep N sessions in GPU memory (default: as many as fit beside the image encoder).
- `--cache-size MIB`: main memory for the other sessions (default 4,096).
- `--draft FILE`, `--mmproj FILE`: use a local drafter or vision projector.
- `--disable-draft`, `--disable-vision`: run without speculative decoding or image input.
- `--enable-langfix`: apply LangFix v4 to answer tokens.
- `--enable-progress-report`: emit llama-server-style prompt-processing and decoding progress lines to stderr.
- `--reasoning off|low|high|xhigh`: the reasoning effort (default `high`). Sampling follows the [defaults recommended by Unsloth](https://unsloth.ai/docs/jp/moderu/qwen4), including temperature 1.0 with reasoning on and 0.7 with reasoning off.
- RoPE scaling options: `--rope-scaling none|linear|yarn`, `--rope-scale`, `--rope-freq-base`, `--rope-freq-scale`, `--yarn-orig-ctx`, `--yarn-ext-factor`, `--yarn-attn-factor`, `--yarn-beta-slow`, `--yarn-beta-fast`.

`citri --engine Qwen4/StrixHalo --help` lists all options. Framework boolean flags use `--enable-*`/`--disable-*`; the old Citron bare flags `--langfix` and `--progress-report` map to `--enable-langfix` and `--enable-progress-report` for the server.

## Building Manually

Build from a checkout with the tools above and Rake, using the `citri` gem for the command and the chat UI:

```sh
gem install citri
git clone https://github.com/sina-ht/citri-qwen4-strix-halo.git
cd citri-qwen4-strix-halo
git submodule update --init
rake
citri -I lib --engine Qwen4/StrixHalo --listen
```

`-I lib` adds this checkout to the launcher's load path. `rake test` runs the tests; with Minitest 6, first run `gem install minitest minitest-mock`. `bin/citri-engine` runs one generation in this engine directly and reports its timings, for benchmarks and profiling; it accepts the same model and sampling options, and `--raw-prompt` completes stdin verbatim. `rake gem` builds the gem from the checkout.

## Features

### DFlash2 Drafter

The engine loads gufo-org's BF16 drafter as `llama-quantize --tensor-type 'selector_.*=bf16' … q8_0` would convert it, with its matrices in Q8_0 and its selector tables in BF16, so no conversion step is needed. A local drafter can be in either format (Q8_0 or BF16). DFlash2 adaptive verification defaults to on for short prompts (<64 tokens) and long prompts (>256 tokens), and off for prompts in 64–256 tokens; `--[no-]dflash2-adaptive` overrides it.

### Images

Chat messages can include images as `image_url` parts with base64 data URLs. Citri encodes each image on the GPU with llama.cpp's mtmd, which takes about 1.3 GiB while it runs. When that much is not free and GPU memory holds one session, its K/V moves to main memory for the time.

### Fixing Language Mixtures

Use `--enable-langfix` to reduce unintended language switching in the answer. Citri skips the correction inside `<think>…</think>`. [Qwen4 LangFix](https://github.com/yi-sudo/qwen4-langfix)

### Raising the Reasoning Temperature

[@raspy135 reported](https://x.com/raspy135/status/2129447779777015836) that a higher temperature during reasoning improved Qwen4's scores on GPQA Diamond and AIME 2024. Try `--reasoning-temperature 0.9 --temperature 0.6`.

### Progress Reporting

`--enable-progress-report` emits llama-server-style prompt-processing lines to stderr and periodic/final decoding lines (`n_gen = ..., tg = ..., tg_3s = ...`). SSE `return_progress` continues to emit prompt progress events independently.

### Three-pass Adapter

Download Jason Titus's [three-pass adapter](https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B/resolve/1574631bdf25566d969a65292cc41234da4228c8/mlx/default_t3/loop_adapter_mlx.safetensors) and pass its path with `--looped /path/to/loop_adapter_mlx.safetensors`. DFlash2 works with the three-pass target as well.

## Frequently Asked Questions

### Any plan to support other models or video cards?

No. But you can fork the repository and have an AI agent adjust the code. Forks are listed on the [Citri wiki](https://github.com/kazuho/citri/wiki).

Citri takes a minimalist approach. It is easy for the agents to vibe code support for new models or GLSL shaders optimized for each deployment.
