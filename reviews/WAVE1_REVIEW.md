# Independent Staff Code & ML Review — Wave 1 (`wave1/durability-and-proof-pack`)

## Initial Audit Verdict: `REQUEST_CHANGES` → Final Verdict: `APPROVE` (after fixes)

### Blockers Found & Resolved
1. **Capacity-Curve Evaluation Methodology (`benchmarks/bench_capacity_curve.py`):**
   - *Finding:* Initial W105 implementation trained on prefix `[0, tier)` (e.g., Genesis 10K) and evaluated verbatim continuation exclusively on disjoint tail passages after `max(tiers) + gap` (Revelation), which cannot measure per-adapter storage capacity.
   - *Fix applied:* Added fixed **in-tier anchor probes** (`[0, min(tiers))` to measure dilution as tier grows 10K → 800K) and **in-tier coverage probes** (evenly spaced across `[0, tier)`), while retaining the disjoint tail split as an explicit **negative-control** drift check (`base_negative_control` / `lora_negative_control`).
2. **One-Model-at-a-Time GPU Lease Bypass (`benchmarks/bench_capacity_curve.py`):**
   - *Finding:* `os.environ["LIVING_MIND_DATA"] = str(work_dir)` ran before importing `OneModelGPULease`, causing the lock to bind to a throwaway temp directory instead of the shared `gpu_lease.lock`.
   - *Fix applied:* Resolved `shared_lock_path` and `shared_state_path` from the original `LIVING_MIND_DATA` prior to overriding `LIVING_MIND_DATA` to `work_dir`, and passed them explicitly into `OneModelGPULease(lock_path=..., state_path=...)`.

### Minor Polish Resolved
- **`living_mind/openai_gateway.py`:** Filtered Hub-`disabled` lobes out of `trained_ids` before sibling factual-shard expansion in `_collapse_tool_path_factual_books`.
- **`tests/test_router_and_gateway.py`:** Auto-selected `./data_qwen4` when `LIVING_MIND_DATA` is unset so bare `pytest tests/` passes `14/14`.
- **`results/WAVE1_SUMMARY.md`:** Clarified `4/310 (1.29%)` among questions with `>= 13` tokens (`4/424` overall).

### Verified Clean
- `pytest -q tests/` (bare, no env override): `14 passed`
- `benchmarks/bench_router_precision.py`: `0/24` coding false wakes, `10/10` domain probes `ALL PASS`
- `benchmarks/bench_codebase_arch.py --dry-run`: `30/30 PASS`
- `benchmarks/bench_capacity_curve.py --dry-run`: `ALL PASS`
- `benchmarks/audit_train_test_overlap.py --dry-run`: exit `0`, `0` private files read
- Privacy & security scan: `0` hardcoded personal paths, `0` secrets, `0` `frontier_logs` reads.
