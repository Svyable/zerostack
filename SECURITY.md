# Security

This project is a developer preview, not a hardened sandbox or certified secure product. Run only trusted runtime binaries and verified model files under an unprivileged OS account. Model outputs are untrusted data.

The adapter avoids shell execution and requests offline behavior, but does not enforce OS-level network isolation or protect against malicious binaries, drivers, or models. Use firewall/sandbox controls and test actual egress before sensitive or air-gapped deployments. Do not submit confidential prompts in public issues.

For a vulnerability, use GitHub private vulnerability reporting if enabled. Otherwise request a private contact channel via a public issue without disclosing exploit details or sensitive material.
