# ZeroStack

**The intelligence already in your laptop.** An open, local-first harness that sizes a model to your machine, runs it on a loopback-only server, and lets it work over your own files with tools you permit. No account, no telemetry, no cloud fallback.

Every claim in this repository is either **measured** (by a test or a CI run you can inspect) or **labeled as an estimate**. Nothing is certified.

Site and in-browser sizing calculator: `docs/index.html` (published at https://svyable.github.io/zerostack/ once GitHub Pages is enabled for `/docs`).

## What works today (developer preview)

| Piece | Command | What it does |
| --- | --- | --- |
| Hardware | `zerostack hardware` | Memory, CPU features (AVX2/AVX-512/AMX, NEON/SVE/i8mm), GPUs and an inference budget, read from OS interfaces. No subprocess, no network. |
| Plan | `zerostack plan` | Which generic model tiers (1B to 70B) and quantizations fit this budget at a given context. Estimate. |
| Fit | `zerostack fit --model m.gguf` | Reads the file's own GGUF metadata (no weights loaded) and estimates weights, KV cache and margin at your context. Estimate. |
| Run | `zerostack run`, `python -m zerostack.session` | One prompt through llama-cli, or a managed, authenticated, loopback-only llama-server session. |
| Search | `zerostack index`, `zerostack search` | BM25 retrieval over a folder you choose. Hidden files, binaries and symlinks are skipped. |
| Ask | `zerostack ask` | A permissioned tool-use loop: the model picks `search`, `read`, `calculate` or `answer`, one schema-constrained JSON decision per step, and returns cited sources. |
| Measure | `python -m zerostack.benchmark` | Repeated llama-bench prefill and decode throughput with artifact hashes. |
| Card | `zerostack card` | A Markdown "laptop card" that keeps measured results and estimates in separate sections. |
| Choose | `python -m zerostack.select_model` | Picks a model from measured evidence: quality floor first, then sustained speed, within memory. |

## Get running

Python 3.10+ and no Python dependencies. ZeroStack downloads nothing. Bring a trusted [llama.cpp](https://github.com/ggml-org/llama.cpp/releases) build (the CI pins revision `115deee8`) and a GGUF model whose provenance, checksum and license you have verified.

```sh
git clone https://github.com/Svyable/zerostack && cd zerostack
python -m zerostack hardware                    # what this machine is
python -m zerostack plan --context 8192         # what it could run
python -m zerostack fit --model model.gguf      # will this exact file fit?
python -m zerostack ask --backend /path/to/llama-server --model model.gguf \
    --root ~/notes "When is my Lisbon flight?"
```

On Windows use `py -3` in place of `python` and point `--backend` at `llama-server.exe`. Quote paths with spaces.

`ask` prints JSON with the answer, the steps taken and the citations. A citation is kept only if the model was actually shown that source during the run; invented ones are dropped and `all_citations_grounded` turns false. That checks grounding, not correctness: `answer_quality_verified` is always false.

## Streaming and measured optimization

Use `python -m zerostack.session --backend SERVER --model MODEL --prompt-file PROMPT --stream` for incremental text, or `--profile` for JSON response latency and throughput. These timings exclude model startup and distinguish first visible text from backend decoding. Interrupted streams fail rather than reporting success.

Use `python -m zerostack.tune` for bounded thread and GPU-layer sweeps, and `python -m zerostack.compare_models` for paired development evaluation. See [tuning](docs/TUNING.md), [compact model comparison](docs/COMPACT_MODEL_EXPERIMENT.md) and [frontier research](docs/FRONTIER_INTELLIGENCE.md). Benchmark recommendations are not automatic production settings; quality and memory need separate verification.

## How `ask` stays contained

- The model never supplies a file path. `search` returns numbered sources (`S1`, `S2`, ...) from the folder you named, and `read` only expands a source the model has already seen.
- `calculate` evaluates literals and `+ - * / // % **` through a restricted syntax tree, with bounds on size and exponents. No `eval`, no names, no calls.
- Nothing the model writes is executed. No tool starts a process, writes a file or opens a network connection.
- Tool output goes back to the model labeled as untrusted data. Decisions are constrained by a JSON schema through llama-server's grammar sampling and validated again in Python.
- Enable fewer tools with `--tools calculate` or `--tools search,read`. File tools need `--root` or `--index`.

## Measured, estimated, not claimed

| What | Status |
| --- | --- |
| Harness tests on Linux, Windows and macOS, x64 and ARM64 | Measured in CI (`Portable wrapper tests`) |
| Real token generation on Linux CPU inside a network namespace with only loopback | Measured in CI (`Real model qualification`) |
| Agent loop producing schema-valid tool decisions against a real model | Measured in CI (`Real model qualification`) |
| Prefill and decode throughput of the CI runner | Measured in CI; the laptop card is in the run summary and artifacts |
| Browser calculator equals the Python estimator | Measured in CI (`site` job) |
| Which tiers fit a memory budget | Estimated |
| Answer quality of any model | Not claimed. CI uses a 135M smoke model. |
| Network sandboxing or security certification | Not claimed |

The sizing estimate is weights (average bits per weight for the quantization) plus a KV cache (from the model's declared attention shape, or a typical grouped-query shape for generic tiers) plus a margin of max(512 MiB, 5% of weights). The budget reserves max(4 GiB, 25%) of total memory for the OS and your apps. Measured peak memory from a real run always outranks it.

## Privacy boundary

ZeroStack uses a direct loopback-only HTTP client for local inference. It has no telemetry, account system or automatic downloader. It requests offline mode from the trusted external runtime and uses explicit local model and prompt paths. It strips inherited llama.cpp option variables and proxy settings, does not pass prompt contents on the command line, and writes no transcripts. A saved retrieval index (`zerostack index --out`) contains copies of your text, so store it where the source files would be acceptable.

This is **not** a network sandbox: the operating system and selected backend must be trusted; use OS-level network restrictions for air-gapped deployments. The llama-cli adapter (`zerostack run`) is for trusted prompts only, because upstream CLI slash commands can read files; prefer the structured session and `ask`. Backend diagnostics can contain sensitive data. Model output is untrusted. See the [security policy](SECURITY.md).

## Platform goals

Current Windows 11 and Linux on x86-64 and ARM64, and current macOS on Apple Silicon, with CPU fallback and optional accelerated execution. Intel Mac and older operating systems are best-effort. See the [roadmap](docs/ROADMAP.md), [performance policy](docs/PERFORMANCE.md), [model selection](docs/MODEL_SELECTION.md), [quality gate](docs/QUALITY.md) and [qualification](docs/QUALIFICATION.md).

## Development

```sh
python -m unittest discover -s tests -v
node --test tests/site.test.mjs     # browser calculator parity with Python
```

## Provenance

Inspired by [alesha-pro/llm.asm](https://github.com/alesha-pro/llm.asm), an MIT-licensed x86-64 assembly inference experiment. No upstream assembly source has been incorporated. The external llama.cpp runtime is independently MIT-licensed. Any future incorporation must preserve third-party notices and track exact revisions. Model licenses are separate.

ZeroStack's Apache-2.0 license governs our code. We plan to monetize supported integrations and enterprise deployment rather than restricting basic local inference.
