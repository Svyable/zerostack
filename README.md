# ZeroStack

**A bastion of local intelligence.** Intelligence without mandatory infrastructure.

ZeroStack is an early-stage, Apache-2.0 local-first AI project by Svyable. The first milestone is a portable command-line interface for local inference, not a new inference kernel or finished desktop application.

## Quick start (developer preview)

Requires Python 3.10+ and a trusted, locally installed [llama.cpp](https://github.com/ggml-org/llama.cpp/releases) CLI build supporting `--offline` and `--single-turn`. Obtain a compatible GGUF model separately; verify its provenance, checksum and license. No model, runtime binary or Python dependency is downloaded by ZeroStack.

From this repository, run:

```sh
python -m zerostack doctor
python -m zerostack run --backend "/path/to/llama-cli" --model "/path/to/model.gguf" --prompt-file prompt.txt
```

On Windows, use `py -3` in place of `python` if needed and provide the path to `llama-cli.exe`. Create prompt.txt with your question first. Paths containing spaces must be quoted. If the executable is already on PATH, omit --backend. The doctor command reports the host and executable discovery; it does not certify model or hardware compatibility.

The runner defaults to CPU-only, 2,048 context tokens, 256 generated tokens, and a 300-second timeout. Use `--gpu-layers 99` to opt into GPU offload on a compatible backend build. No automatic fallback to a remote API. Output is the backend's console output, not a structured API response.

## Structured local inference (developer preview)

Use a trusted local llama-server build from the pinned qualification revision for prompts that must be treated strictly as data. The older llama-cli adapter is for trusted prompts only: upstream CLI slash commands can read files or enumerate paths. Prefer the structured session.

```sh
python -m zerostack.session --backend "/path/to/llama-server" --model "/path/to/model.gguf" --prompt-file prompt.txt
python -m zerostack.session --backend "/path/to/llama-server" --model "/path/to/model.gguf" --evaluate
```

The session starts an authenticated loopback-only server, loads the model once for a batch, validates structured completion token counts and stops the owned process on exit. No shell, remote endpoint selection, proxy routing, web UI, or tool execution is provided. The API key is ephemeral and passed via the child environment. The session trusts the selected local binary and its dependencies; it is not protection against malicious local processes, nor a network sandbox. The per-socket timeout is not a strict whole-request deadline. Model output is untrusted. Quality evaluation uses public development fixtures, not held-out evidence. Server logs are suppressed by default; no transcript is written.

For responsive generation, add `--stream` to the prompt-file command. Text appears incrementally, and completed-response metrics are printed as JSON to stderr. Use `--profile` instead for a single JSON result containing the answer and timings. Interrupted or malformed streams return a nonzero status, even if partial text was displayed.

Timing starts after the resident server is ready; first-visible-text latency is not model startup time or necessarily first-token latency (reasoning-only chunks are not displayed). End-to-end generated tokens/sec includes prefill and transport; backend decode tokens/sec is separate and may be unavailable. Counts include any reasoning tokens reported by the backend. Socket timeouts and elapsed checks bound ordinary requests but are not a hard wall-clock deadline against an adversarial server. The trusted local backend may continue generation briefly after a client disconnect; cancellation latency has not been qualified.

## Privacy boundary

ZeroStack has no network client, telemetry, account system or automatic downloader. It requests offline mode from the trusted external runtime and uses explicit local model and prompt paths. It strips inherited llama.cpp option variables, does not pass prompt contents on the command line, and does not write transcripts. This is **not** a network sandbox: the operating system and selected backend must be trusted; use OS-level network restrictions for air-gapped deployments. Backend diagnostics can contain sensitive data. Files on remotely mounted storage are not necessarily private.

## Platform goals

Current Windows 11 and Linux on x86-64/ARM64, and current macOS on Apple Silicon; CPU fallback and optional accelerated execution. Intel Mac and older operating systems are best-effort, not release targets. The CI matrix exercises the wrapper on three operating systems, not real-model inference or every CPU/GPU combination. See [roadmap](docs/ROADMAP.md) and [security policy](SECURITY.md).

## Performance

See [modern hardware and quality-first performance policy](docs/PERFORMANCE.md) for repeatable throughput benchmarking and model-quality release gates.

## Development

```sh
python -m unittest discover -s tests -v
```

## Provenance

Inspired by [alesha-pro/llm.asm](https://github.com/alesha-pro/llm.asm), an MIT-licensed x86-64 assembly inference experiment. No upstream assembly source has been incorporated in this initial implementation. The external llama.cpp runtime is independently MIT-licensed. Any future incorporation must preserve third-party notices and track exact revisions. Model licenses are separate.

ZeroStack's existing Apache-2.0 license governs our code. We plan to monetize supported integrations and enterprise deployment rather than restricting basic local inference.
