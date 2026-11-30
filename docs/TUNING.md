# Measured hardware tuning

Run the same trusted local llama-bench build and GGUF model on the target hardware:

```text
python -m zerostack.tune --bench PATH --model PATH --threads 1,2,4,8 --gpu-layers 0 --repeats 5 --context-depth 4096
```

Use GPU layers only after verifying accelerator support and available memory; explicit offload sweeps can exhaust RAM/VRAM. This is an opt-in, bounded benchmark, not automatic hardware detection or a background task. Default CPU-only, maximum 24 combinations, 180 seconds per test and 600 seconds total subprocess budget (artifact hashing is outside that budget). Failure or incomplete coverage prevents a recommendation. At least three measurements are required. Reject candidates exceeding 15% coefficient of variation on either prefill or decode by default; the winner maximizes the minimum observed decode rate, then median decode rate, then median prefill rate. Minimum observed throughput is not a confidence interval. Sequential order, thermals, OS scheduling, cache effects and benchmark warmup can bias results; repeat in reverse order under controlled conditions.

The output is JSON with artifact hashes, settings and raw measurements. The CI smoke sweep uses a deliberately relaxed variability threshold to test plumbing, not certify stable performance.

To try a recommended configuration explicitly, use `python -m zerostack.session --backend SERVER --model MODEL --threads N --gpu-layers L --prompt-file PROMPT --profile` with real values. The session backend must be independently matched to the benchmark build. Compare baseline and tuned settings on the same model and held-out tasks, at the same context and decoding parameters, measuring first visible text, completion time, peak memory, thermals and quality. Do not apply benchmark recommendations automatically or claim application speedups until these checks pass.

The harness does not attest artifacts, determine free memory, verify quality, or optimize model weights. Keep the free local path available.
