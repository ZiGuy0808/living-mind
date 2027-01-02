DONE (wave4/hybrid-prefix-cache-fix): Fixed Qwen4 hybrid GatedDeltaNet ArraysCache prefix-cache miss in living_mind/openai_gateway.py.
- Added deep-copy cache helpers (_deepcopy_cache/_cache_state_leaves/_eval_cache) so frozen checkpoints never mutate.
- Added static prefix boundary detection (prefers <time-context>/<runtime-context>, falls back to first user marker; >=256 tokens).
- Added static checkpoint table keyed by (sig, tuple(static_prefix_tokens)) with max 2 entries.
- On non-trimmable cache turn with changed time-context/user: reuses frozen static-prefix checkpoint and returns suffix-only tokens (hit_type=static_ckpt), saving full 18K prefix re-prefill.
- Kept exact_ext (lcp == cached_tokens) and trimmed path for trimmable caches.
- Added [LM-KV-CACHE] telemetry (hit_type, cached_tokens, prefix/suffix/total tokens).
- Tests: PYTHONPATH=/tmp/pytest_venv/lib/python3.15/site-packages /opt/homebrew/bin/python3 -m pytest -q tests/test_hybrid_prefix_cache.py -> 5 passed.
