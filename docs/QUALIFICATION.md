# Runtime qualification

Wrapper tests are not evidence of actual model generation. This procedure is opt-in and does not download or redistribute any model.

## Smoke test

Obtain a trusted llama.cpp build with the flags documented in [upstream CLI documentation](https://github.com/ggml-org/llama.cpp/tree/master/tools/cli) and a legally usable GGUF model. Record the upstream commit or release, artifact source, model revision, license, quantization and trusted published SHA-256 hashes. Verify any shared libraries in the distribution separately; hashing the executable alone does not establish supply-chain trust.

From the ZeroStack repository root:

```text
python tools/qualify.py --backend PATH --backend-sha256 SHA256 --model PATH --model-sha256 SHA256
```

Replace placeholders with actual paths and trusted digests. The script refuses mismatches, runs a fixed synthetic prompt through ZeroStack, and prints a JSON report. A successful process exit and nonempty stdout are only smoke evidence: stdout may contain banners rather than generated tokens. The script intentionally leaves generation and network isolation unverified.

## Required evidence before claiming platform support

For each target OS and CPU architecture, record:
- ZeroStack commit, backend revision and artifact digest, model revision and digest, OS version, CPU, RAM and accelerator.
- Wrapper and smoke results. Independently verify generated tokens from backend diagnostics or a structured API, and inspect output on a synthetic task.
- Repeat the inference in an OS-enforced network-denied environment with local files already staged; record enforcement method and observed result. Offline flags alone are not proof.
- Verify cold start, malformed model rejection, missing runtime, timeout, and paths with spaces/non-ASCII names.
- Record performance (prefill and decode separately, memory, startup) against the same upstream binary/model/settings; no superiority claim without comparable evidence.

No customer data in qualification. Do not commit model weights, private file paths, credentials or raw prompts. A smoke report does not confer security certification or establish model quality.

## Release gate

Windows x86-64, Linux x86-64 and macOS Apple Silicon are initial native targets; ARM64 Windows/Linux and Intel macOS require their own evidence. Do not publish a universal-support claim or signed production installer until the corresponding platform has passed its own qualification.
