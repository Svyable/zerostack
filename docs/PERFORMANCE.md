# Modern hardware and performance policy

ZeroStack targets current Windows 11 (x64 and ARM64), current Linux (x64 and ARM64), and macOS 26 on Apple Silicon. Intel Mac and older Windows/macOS versions are best-effort, not release gates. CI targets current hosted images; these are functional tests, not representative high-end hardware measurements. CPU-only remains a fallback for supported machines; optimized Metal, CUDA, Vulkan and ROCm builds must be qualified individually.

## Throughput

Use a trusted local llama-bench executable from the same pinned upstream revision as the runtime. From the root:

```text
python -m zerostack.benchmark --bench PATH --model PATH --threads 8 --gpu-layers 0 --context-depth 4096 --repeats 5
```

Choose threads and GPU layers appropriate to the device. Run at context depths 0, 4096 and 16384 where model and memory permit. Repeat at identical settings on the same hardware. Record power mode, RAM/VRAM, OS, driver, build configuration, thermal state and model license/revision separately. Keep raw JSON evidence. The harness reports actual benchmark samples, median and minimum throughput, variability, and model/executable SHA-256. Hashes identify artifacts; verify them against trusted sources separately. Run under OS-enforced network denial where required.

llama-bench measures prefill and decode separately, excluding tokenization/sampling. Report end-to-end time to first token, wall-clock completion, peak RAM/VRAM and sustained output separately using a real interactive workload. Never label synthetic decode speed as application throughput.

## Intelligence before speed

A 135M smoke-test model is not a production assistant. Evaluate model candidates in memory-appropriate tiers (roughly 3–8B, 12–32B, larger or sparse expert models on capable hardware). Parameter count and quantization do not guarantee quality.

Use a versioned held-out evaluation suite for instruction following, grounded retrieval, arithmetic/reasoning, structured output, coding with executable tests and abstention on insufficient evidence. Use the same prompts, context, decoding policy, scoring rules, and task mix across candidates; include per-domain results, failed cases, and latency. Preserve model licenses and exact revisions. Do not run untrusted generated code outside a restricted environment.

An initial release quality floor is at least 90% on the declared deterministic product acceptance suite, with no critical safety/privacy regressions. This is a proposed engineering gate, not a claim of frontier-level intelligence. Independent broader evaluations and real customer workflows are necessary before using claims like S-tier. Once candidates clear the same quality gate, rank by sustained decode and end-to-end completion speed within the same hardware and memory budget. Do not trade away the quality floor to win tokens/sec.

## Optimization sequence

1. Establish identical-model baseline and end-to-end accuracy.
2. Sweep threads, GPU offload, context, batch and KV-cache configuration; choose stable settings per device.
3. Evaluate quantization, prompt caching and speculative decoding against the quality floor.
4. Add optimized kernels only after numerical/quality parity and reproducible speed improvements.
5. Publish results by hardware, model, quantization and context length, not a universal tokens/sec headline.

No performance results are claimed by this document.
