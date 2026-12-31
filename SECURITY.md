# Security & Privacy

Living Mind is designed to run **100% locally on your own Apple Silicon Mac** with zero telemetry and strict local boundaries.

## Security Guarantees

- **Localhost-Only Servers (`127.0.0.1`):** Both the Neural Lab UI (`run.py`, port `8787`) and the DeepSeek Harness CPU Bridge (`living_mind/dsh_bridge.py`, port `8788`) bind strictly to `127.0.0.1` and are never exposed to your LAN or the public internet.
- **No Secrets in Git:** `.env`, `.env.*`, `*.pem`, `*.key`, local Vault databases (`*.db`), and trained weight adapters (`*.safetensors`) are strictly gitignored. Optional teacher API keys are read only from environment variables or a local `.env` file.
- **Path Traversal & Sensitive-File Guards:** The CPU bridge validates every `lobe_id` against a strict alphanumeric allowlist, enforces `LOBES_DIR` containment before deletion, restricts document ingestion to safe text/doc extensions (`.txt`, `.md`, `.pdf`, `.rst`, `.csv`, `.json`, `.jsonl`), and blocks credential/system directories (`.ssh`, `.aws`, `.gnupg`, `.env*`, `/etc`, `Keychains`).
- **One-Model-at-a-Time GPU Isolation:** `living_mind/gpu_lease.py` uses a crash-safe `fcntl.flock` lock so background sleep-study jobs never collide with an active local inference server.
- **Sandboxed Execution Verifiers:** Generated code and math checks run inside bounded local subprocess timeouts; treat untrusted third-party datasets with normal local developer caution.

## Reporting a Vulnerability

If you spot a security issue, please open a private security advisory on GitHub (`Security -> Advisories -> Report a vulnerability`) rather than posting an exploit in a public issue.
