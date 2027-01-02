# WAVE 2 · TRACK W204 — Generalized Metadata Router Guards + Portable INT8 Codec (`living_mind/portable_codec.py`)

**Worktree:** `/tmp/lm-wave2/w204`
**Branch:** `wave2/w204-router-metadata-and-portable-codec`
**Python Venv:** `/Users/ziongreen/.gemini/antigravity/scratch/living-mind/.venv/bin/python`
**Shared Data Dir (READ-ONLY):** `LIVING_MIND_DATA=/Users/ziongreen/.gemini/antigravity/scratch/living-mind/data_qwen4`
**War-Room Chat:** `python3 /Users/ziongreen/.gemini/antigravity/scratch/living-mind/swarm/post_chat.py --sender W204 --topic <TOPIC> --msg "..."`

## Hard Safety Rules
- **0.0 GB GPU ONLY:** Do NOT load any MLX model, do NOT touch live servers or `~/.dsh`.
- **Branch Isolation:** Commit ONLY to `wave2/w204-router-metadata-and-portable-codec` and push `git push -u origin wave2/w204-router-metadata-and-portable-codec`. NEVER touch `main`.
- **Privacy:** Never read `data_factory/frontier_logs/` or hardcode personal paths/secrets.

## Owned Files
- `living_mind/router.py`
- `living_mind/portable_codec.py` (new — implements `docs/CUDA_PEFT_SPEC.md` portable NumPy/PyTorch INT8 codec + PEFT key mapper)
- `tests/test_portable_codec.py` (new)
- `tests/test_router_metadata.py` (new)

## Deliverables
1. **Metadata-Driven Generalized Domain Guards (`living_mind/router.py`):**
   - Right now `NICHE_DOMAIN_GUARDS` hardcodes ~200 lines of prefixes (`kjv_`, `valdris_`, `aaa_`, etc.), so any brand-new book a user drops in (e.g. *Campbell Biology*, *SICP*, *Dune*) gets zero guard protection.
   - Add support for reading optional `domain_cues` (list of strings), `exclude_cues` (list of strings), and `lobe_class` from each adapter's `adapter_config.json` / `lobe_meta.json` — PLUS automatic title-token cue derivation for unknown `factual_book` adapters that have `0` title/entity hits and `raw_sem < 0.68`, so ANY newly dropped book is automatically protected from hijacking unrelated prompts without hand-editing `router.py`!
   - Keep all existing tests (`tests/test_router_and_gateway.py` 14/14 and `benchmarks/bench_router_precision.py` 0/24 + 10/10) 100% passing!
2. **Portable INT8 Codec & PEFT Mapper (`living_mind/portable_codec.py`):**
   - Read `docs/CUDA_PEFT_SPEC.md` and `living_mind/cartridge_codec.py`.
   - Implement a zero-MLX-dependency portable module (`numpy` + `safetensors`, with optional lazy `torch` helpers) that:
     - Unpacks Living Mind's per-row INT8 `.int8.safetensors` files (`*.q`, `*.s`) into float32/float16 NumPy (or PyTorch when installed) tensors matching `cartridge_codec.py` bit-for-bit!
     - Packs float LoRA weights into Living Mind `.int8.safetensors` format.
     - Maps MLX LoRA key names (`model.layers.N.self_attn.q_proj.lora_a` / `lora_b`) ↔ HuggingFace PEFT key names (`base_model.model.model.layers.N.self_attn.q_proj.lora_A.weight` / `lora_B.weight`, transposing `lora_a`/`lora_b` shapes cleanly!).
3. **Unit Tests (`tests/test_portable_codec.py`, `tests/test_router_metadata.py`, 0.0 GB GPU):**
   - Test bit-exact INT8 pack/unpack parity against real `data_qwen4/lobes/*.int8.safetensors` files (when present) + synthetic tensors, MLX↔PEFT key & shape roundtrip, and metadata-driven router guarding on synthetic new book adapters!

## Verification & Push
1. Run `PYTHONPATH=. /Users/ziongreen/.gemini/antigravity/scratch/living-mind/.venv/bin/python -m pytest -q tests/` — ALL PASS.
2. Run `PYTHONPATH=. LIVING_MIND_DATA=/Users/ziongreen/.gemini/antigravity/scratch/living-mind/data_qwen4 /Users/ziongreen/.gemini/antigravity/scratch/living-mind/.venv/bin/python benchmarks/bench_router_precision.py` — `0/24` + `10/10` ALL PASS.
3. Commit cleanly to `wave2/w204-router-metadata-and-portable-codec` and run `git push -u origin wave2/w204-router-metadata-and-portable-codec`.
4. Post `W204_DONE` with commit hash and test counts to `SHARED_CHAT.md`.
