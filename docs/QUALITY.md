# Quality development gate

Run `python -m zerostack.quality` to obtain ten public prompts. Run each independently with the same model revision, quantization, template, decoding configuration and context. Save the raw assistant answers in a JSON object keyed by prompt ID, then run `python -m zerostack.quality --outputs answers.json`.

Nine of ten correct answers plus correct abstention are necessary to pass this small development gate. Missing, extra or duplicated cases invalidate the submission. The scorer does not execute generated code or require networking. It does not yet invoke a model automatically or attest that answers came from the model; preserve separate generation provenance.

These fixtures are public and easy by design. Passing is a development regression signal, not an independent held-out test or evidence of S-tier intelligence. Future qualification must use genuinely unseen evaluation tasks, executable coding tests in isolation, retrieval with citations, and domain-level results. Evaluate model quality and measured throughput together; do not rank models that fail the required quality floor.
