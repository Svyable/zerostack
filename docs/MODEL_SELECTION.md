# Local model selection

ZeroStack should deliver the highest demonstrated intelligence within a user's available memory and sustained latency budget. A large model that cannot fit is not accessible; a fast model that fails the quality gate is not a good substitute.

Run:

```text
python -m zerostack.select_model --evidence evidence.json --budget-gib 12 --device-profile device-1 --suite test-v1 --context 4096
```

The budget is available inference memory, not total system RAM. Device profiles must encode the actual processor/accelerator, memory pool, OS, runtime build and power profile. Distinct CPU/GPU memory pools are not interchangeable; use separate qualification where needed.

The JSON file is an array of objects. Each row requires:
- unique id, model_sha256, runtime_sha256, configuration_sha256, license and license_reviewed
- quality: the same three digests, suite, accuracy (0–1), complete and critical_pass
- performance: the same three digests, device_profile, context_tokens, peak_memory_bytes, repetitions, median_decode_tps and minimum_decode_tps

See tests/test_select_model.py for synthetic examples, not measured results. Use the same configuration digest across performance and quality, covering quantization, prompt template, sampling, context, and accelerator settings. Compare only like-for-like results from a declared suite. Evidence is supplied by the operator; this policy does not verify signatures, run benchmarks, independently establish licensing or attest provenance. No eligible result means no recommendation, never silent cloud fallback. Quality ranks first, then minimum and median decode rates. The default 90% floor is a proposed product policy, not a frontier benchmark.

## Upstream research queue (2026-11-29)

These are candidates, not bundled, certified or tested models. Verify exact artifact revision, license, GGUF conversion, backend support, memory, speed and held-out quality before adding any to a release catalog.

- [Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B): compact baseline for constrained machines.
- [gpt-oss-20b](https://huggingface.co/openai/gpt-oss-20b): sparse reasoning candidate for moderate memory.
- [Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B): stronger-capability dense candidate for larger memory budgets.
- [Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) and [upstream GGUF](https://huggingface.co/ggml-org/Qwen3.8-Flash-Next-GGUF): evaluate only on hardware that fits actual artifacts.
- [GLM-5.3-Flash](https://huggingface.co/zai-org/GLM-5.3-Flash): higher-memory research candidate.

## Runtime research

- [llama.cpp speculative decoding](https://github.com/ggml-org/llama.cpp/blob/master/docs/speculative.md): compare draft, MTP and no-draft baselines where supported; report acceptance rates, latency and quality.
- [MLX LM](https://github.com/ml-explore/mlx-lm): optional Apple Silicon specialist; compare against Metal GGUF on the same model and task, accounting for quantization differences.
- [llama.cpp build options](https://github.com/ggml-org/llama.cpp/blob/master/docs/build.md): test CUDA, Vulkan, ROCm and Metal individually, with no mandatory accelerator.
- Persistent model sessions, cache reuse, and streaming output should precede custom kernel rewrites.

No upstream code or model weights are included by this change. Do not claim SOTA based on publisher benchmarks. Preserve upstream licensing and attribution; keep local-only operation and low-cost access as product constraints.
