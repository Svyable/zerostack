# Paired compact-model experiment (F01)

Run the same public development tasks against locally staged candidate artifacts. First compare [Bonsai 8B Q1_0](https://huggingface.co/prism-ml/Bonsai-8B-gguf/blob/main/Bonsai-8B.gguf) and [Qwen3.5-9B Q4_K_M](https://huggingface.co/bartowski/Qwen_Qwen3.5-9B-GGUF). The publisher lists the Bonsai artifact at 1.16 GB and the cited Qwen conversion at 6.17 GB; these are file sizes, not peak memory or measured intelligence. Consider [Gemma 4 E4B](https://huggingface.co/google/gemma-4-E4B-it) as another candidate after sourcing a compatible conversion. Verify licenses and compatible backend builds before execution; do not assume the same kernels support all formats.

Create a local JSON array with one object for each candidate (2–8), using the following fields:

- id: unique candidate label
- backend, model: explicit local executable and single GGUF file paths (relative paths resolve against the working directory)
- backend_sha256, model_sha256: trusted lowercase SHA-256 digests
- backend_revision, model_revision, license: operator-declared immutable upstream revisions and model license
- gpu_layers: optional integer, default 0

Run from the repository root:

    python -m zerostack.compare_models --manifest candidates.json --context 4096 --tokens 128 --repeats 3 > comparison.json

All artifacts are hashed before any inference. Stage them using trusted sources; no downloader is included. Use an OS-enforced network-denied environment with loopback available. Trust the runtime and its shared libraries; do not execute arbitrary third-party binaries merely because their digest matches. Prevent changes to artifacts during the run. The tool uses the existing local Session, not a hosted API. No answer text or paths are emitted in the report; IDs and provenance strings should not include private data.

The experiment alternates candidate order across three fresh sessions per candidate by default. Each session runs all ten public development prompts, records per-case correctness, completion count, finish reason and request wall time, and measures startup separately. A process/protocol failure aborts the comparison; do not interpret a partial run as successful. Exit 0 means the comparison completed, not that any model passed. A quality failure is retained, including failed abstention. Timings include prefill and request overhead and are NOT decode throughput or first-token latency. Different model tokenizers and templates are not interchangeable. Default temperature and seed match the current Session; this is a deterministic-policy baseline, not tuned publisher settings.

Record host CPU/GPU, driver, RAM/VRAM, power mode, runtime build flags, context and actual peak memory separately. Repeat on comparable hardware and use the same explicit device budget. Compare with llama-bench for prefill/decode and independent held-out tasks before entering the selector's release evidence. The report explicitly leaves memory, independent provenance, network isolation, held-out intelligence and release qualification unverified. No model performance results are claimed here.
