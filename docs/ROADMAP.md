# ZeroStack roadmap

The goal is a bastion of local intelligence, not a promise of universal compatibility today.

## 0.1 — portable foundation
- [x] Explicit local files, CPU-first single-turn adapter and diagnostic command.
- [x] Unit tests and Windows/Linux/macOS CI configuration.
- [ ] Pin a known-good upstream runtime revision and verify a small, licensed model on real hardware.
- [ ] Test network denial during inference; document measured limitations.

## 0.2 — installable runtime
- [ ] Native packages for Windows x64/ARM64, macOS Intel/Apple Silicon and Linux x64/ARM64, with minimum CPU/OS requirements.
- [ ] Signed releases, checksums, SBOM and reproducible builds; offline installer and local model manifest with license and SHA-256.
- [ ] Persistent inference engine, bounded resource use and explicit CPU/GPU selection; no silent remote fallback.
- [ ] Benchmark latency, tokens/sec, peak memory, energy and task accuracy against upstream llama.cpp on identical model/quantization/hardware.

## 0.3 — private intelligence workspace
- [ ] Desktop UI, portable local memory and user-controlled document indexing, data export and deletion.
- [ ] Loopback-only API with authentication and request limits. Explicit permission for tools and no execution of model-generated commands by default.
- [ ] Offline task evaluation and model recommendation based on measured hardware limits.

## 0.4 — independent optimization
- [ ] Evaluate llm.asm kernels on supported x86-64 targets; preserve MIT notices and pinned provenance if incorporated.
- [ ] Add ARM64 and portable scalar fallbacks; numerical parity tests and reproducible performance comparisons before adoption.
- [ ] Experiment with bare-metal separately; never claim it is inherently secure.

## Commercialization
Keep offline single-user inference useful without payment or account. Validate paid integration pilots, managed offline deployments, support, hardware qualification and OEM services. Do not charge royalties for Apache-licensed upstream code itself. Do not publish unsupported claims of superior speed, universal hardware support or certified security.
