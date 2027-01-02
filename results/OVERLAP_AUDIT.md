# Train/Test Overlap Audit — Living Mind (13-Gram + Normalized-Question)

- **Generated (UTC):** 2027-01-02T00:14:22+00:00
- **Compute:** CPU only (`0.0 GB` GPU); no MLX model loaded.
- **Branch / scope:** local repository snapshot; `data_factory/frontier_logs/` excluded by resolved path and **never read or quoted**.
- **Audited artifacts:** `benchmarks/audit_train_test_overlap.py` → `results/overlap_audit.json`, `results/OVERLAP_AUDIT.md`

## Headline Results

- **Training sources scanned:** 60 text/code files, **1,575,178** normalized tokens.
- **Local held-out benchmark question sets audited:** 20
- **Total normalized benchmark questions audited (unique across sets):** **424**
  - with a defined 13-gram window: 310 (questions shorter than 13 tokens have no 13-grams)
- **Unique questions with ≥1 exact 13-gram overlap:** **4**
- **Unique questions with normalized-question overlap:** **0**
- **Unique questions with ANY overlap (13-gram or normalized):** **4 / 424** (0.94%)
- **Clean questions (no overlap detected):** **420 / 424** (99.06%)
- **Total source×benchmark question overlap hit records:** 11
- **External HuggingFace eval datasets not present locally / not audited:** 6

## Key Findings

- `experiments/eval_qwen4_gaming_aaa.py`: **1 / 2** questions overlap (13-gram: 1, normalized-question: 0); sources: `data_factory/gaming_aaa/qwen4_after_verified/after_modern_rooftop_studio.py`.
- `experiments/run_qwen4_stage0_diagnostics.py`: **1 / 1** questions overlap (13-gram: 1, normalized-question: 0); sources: `data_factory/gaming_aaa/deepseek_props/hearth_cauldron_set.py`, `data_factory/gaming_aaa/deepseek_props/iron_banded_barrels_crates.py`, `data_factory/gaming_aaa/deepseek_props/modern_glass_office_desk.py`, `data_factory/gaming_aaa/deepseek_props/oak_trestle_table_bench.py`, `data_factory/gaming_aaa/deepseek_props/rustic_box_bed.py`, `data_factory/gaming_aaa/deepseek_props/scifi_hologram_console.py`, `data_factory/gaming_aaa/deepseek_props/wrought_iron_lantern_rack.py`, `data_factory/gaming_aaa/deepseek_props_verified.jsonl`.
- `experiments/study_entire_bible_qwen4.py`: **1 / 23** questions overlap (13-gram: 1, normalized-question: 0); sources: `data_factory/knowledge/king_james_bible.txt`.
- `experiments/train_qwen4_gaming_aaa.py`: **1 / 2** questions overlap (13-gram: 1, normalized-question: 0); sources: `data_factory/gaming_aaa/qwen4_after_verified/after_modern_rooftop_studio.py`.
- Overall: **4 / 424** unique audited questions overlap any local training source (99.06% clean); **0** have a normalized-question match.
- Interpretation: inspect the examples below. Surface 13-gram hits can come from shared boilerplate/template/telemetry strings (e.g., Blender script telemetry code) or from a question deliberately quoting source text (e.g., a KJV verse phrase); they do not by themselves prove benchmark answer leakage.

## Definitions & Method

- **Normalization:** NFKC not used; lowercase + re.findall(r'[a-z0-9]+', text.lower()), matching living_mind/factory_trainer.py and experiments/fetch_academic_datasets.py.
- **13-gram overlap:** A benchmark question overlaps a training source if ANY exact 13-token sequence of the normalized question appears contiguously in a normalized training string/stream. Questions shorter than 13 tokens have zero 13-grams by definition.
- **Normalized-question overlap:** Full normalized benchmark question equals a normalized question/prompt/q/problem field of a structured training record (structured_field_exact) OR appears as a contiguous token subsequence inside a training string (text_substring) for questions with >= 4 tokens. Shorter questions rely on structured_field_exact only, preventing trivial 1-token matches such as 'hi'.
- **Aggregation:** Counts per benchmark use unique normalized questions; counts per source count unique normalized questions hit in that source; source x benchmark matrix cells are sparse (only nonzero cells stored) with per-cell no. of overlapped questions and shared 13-gram count.
- **Question text only:** Only benchmark QUESTION/PROMPT text is audited; benchmark answer leakage, semantic fact leakage, and paraphrases below exact 13-gram length are NOT measured by this audit.
- **Frontier logs isolation:** `data_factory/frontier_logs` is pruned from `os.walk` before traversal and checked by resolved path; **0 files read**.

## Datasets: Local vs External HuggingFace

### Local Training Data (audited)

- Roots: `data_factory/ (excluding frontier_logs/), sample_books/`
- Files scanned: **60**, text bytes: **8,895,111**, normalized tokens: **1,575,178**
- Excluded from training scan: `data_factory/frontier_logs/` (never touched), held-out eval files (`data_factory/academic/eval/*`, `codex_of_valdris_exam.json`, `puzzles_eval_*.json`), metadata/docs/manifests, and binary assets (`.glb/.fbx/.png`). See JSON `exclusion_policy.excluded_data_factory_files` for the complete list.

### Locally Present Held-Out Eval Question Sets (audited)

| Benchmark / Eval File | Questions | Referenced By | Source Dataset(s) |
| --- | ---: | --- | --- |
| `data_factory/academic/eval/math_500_50.json` | 50 | experiments/run_academic_college_mastery.py | HuggingFaceH4/MATH-500 |
| `data_factory/academic/eval/mmlu_pro_biology_50.json` | 49 | experiments/run_academic_college_mastery.py | TIGER-Lab/MMLU-Pro |
| `data_factory/academic/eval/mmlu_pro_chemistry_50.json` | 50 | experiments/run_academic_college_mastery.py | TIGER-Lab/MMLU-Pro |
| `data_factory/academic/eval/mmlu_pro_physics_50.json` | 50 | experiments/run_academic_college_mastery.py | TIGER-Lab/MMLU-Pro |
| `data_factory/knowledge/codex_of_valdris_exam.json` | 18 | experiments/run_massive_book_mastery.py | — |
| `data_factory/chess/puzzles_eval_heldout.json` | 60 | experiments/run_qwen4_stage0_diagnostics.py, experiments/train_qwen4_critical_thinking.py | Lichess puzzles (per repo docs) |
| `data_factory/chess/puzzles_eval_24.json` | 24 | experiments/run_qwen4_stage0_diagnostics.py, experiments/train_qwen4_critical_thinking.py | Lichess puzzles (per repo docs) |

### External HuggingFace Datasets (loaded at runtime, NOT present locally, NOT audited)

| Dataset | Config | Split | Used By | Role |
| --- | --- | --- | --- | --- |
| `FinGPT/fingpt-convfinqa` | — | train | experiments/run_overnight_factory.py | external_huggingface_dataset_or_train_stream |
| `FreedomIntelligence/medical-o1-reasoning-SFT` | en | train | experiments/run_overnight_factory.py | external_huggingface_dataset_or_train_stream |
| `HuggingFaceH4/MATH-500` | — | test | benchmarks/bench_macro_vs_separate.py, experiments/fetch_academic_datasets.py | external_huggingface_eval_or_held_out_slice |
| `HuggingFaceTB/openstax_paragraphs` | — | train | experiments/enrich_academic_factory.py, experiments/fetch_academic_datasets.py | external_huggingface_dataset_or_train_stream |
| `KodCode/KodCode-Light-RL-10K` | — | train | benchmarks/bench_macro_vs_separate.py, experiments/run_overnight_factory.py | external_huggingface_eval_or_held_out_slice |
| `MegaScience/TextbookReasoning` | — | train | experiments/enrich_academic_factory.py, experiments/run_overnight_factory.py | external_huggingface_dataset_or_train_stream |
| `SWE-bench/SWE-smith-trajectories` | — | tool | experiments/run_overnight_factory.py | external_huggingface_dataset_or_train_stream |
| `Skywork/Skywork-Reward-Preference-80K-v0.2` | — | train | experiments/run_overnight_factory.py | external_huggingface_eval_or_held_out_slice |
| `TIGER-Lab/MMLU-Pro` | — | test | benchmarks/bench_macro_vs_separate.py, experiments/fetch_academic_datasets.py, experiments/run_overnight_factory.py, experiments/run_wave4_star_expansion.py | external_huggingface_eval_or_held_out_slice |
| `TIGER-Lab/WebInstruct-verified` | — | train | experiments/fetch_academic_datasets.py, experiments/run_overnight_factory.py | external_huggingface_dataset_or_train_stream |
| `UCSC-VLAA/MedReason` | — | train | experiments/run_overnight_factory.py | external_huggingface_dataset_or_train_stream |
| `WildEval/ZebraLogic` | grid_mode | test | experiments/run_overnight_factory.py | external_huggingface_eval_or_held_out_slice |
| `common-pile/libretexts` | — | train | experiments/run_overnight_factory.py, experiments/run_wave4_star_expansion.py | external_huggingface_dataset_or_train_stream |
| `jablonkagroup/chempile-education` | LibreText_Chemistry-default | train | experiments/run_overnight_factory.py | external_huggingface_dataset_or_train_stream |
| `jablonkagroup/chempile-instruction` | chempile-education | train | experiments/run_overnight_factory.py | external_huggingface_dataset_or_train_stream |
| `open-r1/OpenR1-Math-220k` | default | train | experiments/run_overnight_factory.py | external_huggingface_dataset_or_train_stream |
| `open-thoughts/OpenThoughts-Agent-SFT-100K` | — | train | experiments/run_overnight_factory.py | external_huggingface_dataset_or_train_stream |
| `open-thoughts/OpenThoughts3-1.2M` | — | train | experiments/fetch_academic_datasets.py | external_huggingface_dataset_or_train_stream |
| `peiyi9979/Math-Shepherd` | — | train | experiments/run_overnight_factory.py | external_huggingface_eval_or_held_out_slice |

_Locally present and audited: all training decks in data_factory/ + sample_books/, plus locally snapshotted eval questions (data_factory/academic/eval/*.json, codex_of_valdris_exam.json, chess puzzles_eval_*.json) and static prompt literals in benchmarks/ + experiments/. External HuggingFace eval datasets (e.g. MMLU-Pro test, MATH-500 test, KodCode streamed slices, Math-Shepherd, Skywork-Reward, ZebraLogic) are loaded at runtime by benchmark scripts but are not stored in this repo; they are NOT audited offline._

## Per-Benchmark Results (Denominators Explicit)

| Benchmark | Questions | With 13-grams defined | 13-gram overlap Qs | Normalized-Q overlap Qs | Any overlap Qs | Clean Qs | Clean % | Overlapping sources |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `benchmarks/bench_agentic_engineering.py` | 24 | 24 | 0 | 0 | 0 | 24 | 100.00% | 0 |
| `benchmarks/bench_codebase_arch.py` | 30 | 29 | 0 | 0 | 0 | 30 | 100.00% | 0 |
| `benchmarks/bench_multi_lora_stack.py` | 18 | 18 | 0 | 0 | 0 | 18 | 100.00% | 0 |
| `benchmarks/bench_router_500.py` | 20 | 0 | 0 | 0 | 0 | 20 | 100.00% | 0 |
| `benchmarks/bench_router_precision.py` | 10 | 7 | 0 | 0 | 0 | 10 | 100.00% | 0 |
| `benchmarks/bench_v55_hybrid_multilora.py` | 4 | 4 | 0 | 0 | 0 | 4 | 100.00% | 0 |
| `data_factory/academic/eval/math_500_50.json` | 50 | 47 | 0 | 0 | 0 | 50 | 100.00% | 0 |
| `data_factory/academic/eval/mmlu_pro_biology_50.json` | 49 | 35 | 0 | 0 | 0 | 49 | 100.00% | 0 |
| `data_factory/academic/eval/mmlu_pro_chemistry_50.json` | 50 | 44 | 0 | 0 | 0 | 50 | 100.00% | 0 |
| `data_factory/academic/eval/mmlu_pro_physics_50.json` | 50 | 45 | 0 | 0 | 0 | 50 | 100.00% | 0 |
| `data_factory/chess/puzzles_eval_24.json` | 24 | 0 | 0 | 0 | 0 | 24 | 100.00% | 0 |
| `data_factory/chess/puzzles_eval_heldout.json` | 60 | 0 | 0 | 0 | 0 | 60 | 100.00% | 0 |
| `data_factory/knowledge/codex_of_valdris_exam.json` | 18 | 18 | 0 | 0 | 0 | 18 | 100.00% | 0 |
| `experiments/eval_qwen4_gaming_aaa.py` | 2 | 2 | 1 | 0 | 1 | 1 | 50.00% | 1 |
| `experiments/run_academic_college_mastery.py` | 10 | 8 | 0 | 0 | 0 | 10 | 100.00% | 0 |
| `experiments/run_massive_book_mastery.py` | 2 | 2 | 0 | 0 | 0 | 2 | 100.00% | 0 |
| `experiments/run_qwen4_stage0_diagnostics.py` | 1 | 1 | 1 | 0 | 1 | 0 | 0.00% | 8 |
| `experiments/study_entire_bible_qwen4.py` | 23 | 23 | 1 | 0 | 1 | 22 | 95.65% | 1 |
| `experiments/train_qwen4_critical_thinking.py` | 3 | 3 | 0 | 0 | 0 | 3 | 100.00% | 0 |
| `experiments/train_qwen4_gaming_aaa.py` | 2 | 2 | 1 | 0 | 1 | 1 | 50.00% | 1 |

Duplicate-normalized-question records within a benchmark set are counted once (shown as `extracted_records` in JSON): `data_factory/academic/eval/mmlu_pro_biology_50.json` dropped 1 duplicate(s).

## Per-Source Results

All locally scanned training sources are listed below (including zero-overlap sources) so denominators are fully transparent.

| Training Source | Category | Kind | Tokens | Benchmarks w/ overlap | Unique Qs overlapped | 13-gram Qs | Norm-Q Qs |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| `data_factory/gaming_aaa/qwen4_after_verified/after_modern_rooftop_studio.py` | data_factory/gaming_aaa/qwen4_after_verified | py | 2,024 | 2 | 2 | 2 | 0 |
| `data_factory/gaming_aaa/deepseek_props/hearth_cauldron_set.py` | data_factory/gaming_aaa/deepseek_props | py | 1,352 | 1 | 1 | 1 | 0 |
| `data_factory/gaming_aaa/deepseek_props/iron_banded_barrels_crates.py` | data_factory/gaming_aaa/deepseek_props | py | 1,587 | 1 | 1 | 1 | 0 |
| `data_factory/gaming_aaa/deepseek_props/modern_glass_office_desk.py` | data_factory/gaming_aaa/deepseek_props | py | 1,282 | 1 | 1 | 1 | 0 |
| `data_factory/gaming_aaa/deepseek_props/oak_trestle_table_bench.py` | data_factory/gaming_aaa/deepseek_props | py | 973 | 1 | 1 | 1 | 0 |
| `data_factory/gaming_aaa/deepseek_props/rustic_box_bed.py` | data_factory/gaming_aaa/deepseek_props | py | 892 | 1 | 1 | 1 | 0 |
| `data_factory/gaming_aaa/deepseek_props/scifi_hologram_console.py` | data_factory/gaming_aaa/deepseek_props | py | 1,489 | 1 | 1 | 1 | 0 |
| `data_factory/gaming_aaa/deepseek_props/wrought_iron_lantern_rack.py` | data_factory/gaming_aaa/deepseek_props | py | 1,386 | 1 | 1 | 1 | 0 |
| `data_factory/gaming_aaa/deepseek_props_verified.jsonl` | data_factory/gaming_aaa | jsonl | 20,727 | 1 | 1 | 1 | 0 |
| `data_factory/knowledge/king_james_bible.txt` | data_factory/knowledge | txt | 857,542 | 1 | 1 | 1 | 0 |
| `data_factory/academic/textbooks/biology_openstax.md` | data_factory/academic/textbooks | md | 28,025 | 0 | 0 | 0 | 0 |
| `data_factory/academic/textbooks/chemistry_openstax.md` | data_factory/academic/textbooks | md | 29,092 | 0 | 0 | 0 | 0 |
| `data_factory/academic/textbooks/math_openstax.md` | data_factory/academic/textbooks | md | 31,360 | 0 | 0 | 0 | 0 |
| `data_factory/academic/textbooks/physics_openstax.md` | data_factory/academic/textbooks | md | 30,223 | 0 | 0 | 0 | 0 |
| `data_factory/academic/train/biology_derivations.jsonl` | data_factory/academic/train | jsonl | 21,454 | 0 | 0 | 0 | 0 |
| `data_factory/academic/train/biology_openthoughts.jsonl` | data_factory/academic/train | jsonl | 0 | 0 | 0 | 0 | 0 |
| `data_factory/academic/train/biology_webinstruct.jsonl` | data_factory/academic/train | jsonl | 4,739 | 0 | 0 | 0 | 0 |
| `data_factory/academic/train/chemistry_derivations.jsonl` | data_factory/academic/train | jsonl | 25,625 | 0 | 0 | 0 | 0 |
| `data_factory/academic/train/chemistry_openthoughts.jsonl` | data_factory/academic/train | jsonl | 0 | 0 | 0 | 0 | 0 |
| `data_factory/academic/train/chemistry_webinstruct.jsonl` | data_factory/academic/train | jsonl | 5,998 | 0 | 0 | 0 | 0 |
| `data_factory/academic/train/math_derivations.jsonl` | data_factory/academic/train | jsonl | 25,849 | 0 | 0 | 0 | 0 |
| `data_factory/academic/train/math_openthoughts.jsonl` | data_factory/academic/train | jsonl | 0 | 0 | 0 | 0 | 0 |
| `data_factory/academic/train/math_webinstruct.jsonl` | data_factory/academic/train | jsonl | 7,651 | 0 | 0 | 0 | 0 |
| `data_factory/academic/train/physics_derivations.jsonl` | data_factory/academic/train | jsonl | 27,756 | 0 | 0 | 0 | 0 |
| `data_factory/academic/train/physics_openthoughts.jsonl` | data_factory/academic/train | jsonl | 0 | 0 | 0 | 0 | 0 |
| `data_factory/academic/train/physics_webinstruct.jsonl` | data_factory/academic/train | jsonl | 7,845 | 0 | 0 | 0 | 0 |
| `data_factory/chess/books/capablanca_chess_fundamentals.txt` | data_factory/chess/books | txt | 47,703 | 0 | 0 | 0 | 0 |
| `data_factory/chess/books/lasker_chess_strategy.txt` | data_factory/chess/books | txt | 78,714 | 0 | 0 | 0 | 0 |
| `data_factory/chess/books/staunton_blue_book_of_chess.txt` | data_factory/chess/books | txt | 110,880 | 0 | 0 | 0 | 0 |
| `data_factory/chess/chess_compendium.md` | data_factory/chess | md | 10,451 | 0 | 0 | 0 | 0 |
| `data_factory/chess/neon_chess_critic.jsonl` | data_factory/chess | jsonl | 6,927 | 0 | 0 | 0 | 0 |
| `data_factory/chess/openings/a.tsv` | data_factory/chess/openings | tsv | 14,220 | 0 | 0 | 0 | 0 |
| `data_factory/chess/openings/b.tsv` | data_factory/chess/openings | tsv | 16,333 | 0 | 0 | 0 | 0 |
| `data_factory/chess/openings/c.tsv` | data_factory/chess/openings | tsv | 29,270 | 0 | 0 | 0 | 0 |
| `data_factory/chess/openings/d.tsv` | data_factory/chess/openings | tsv | 16,471 | 0 | 0 | 0 | 0 |
| `data_factory/chess/openings/e.tsv` | data_factory/chess/openings | tsv | 10,127 | 0 | 0 | 0 | 0 |
| `data_factory/chess/puzzles_train.json` | data_factory/chess | json | 4,219 | 0 | 0 | 0 | 0 |
| `data_factory/chess/qwen4_blunders_harvested.jsonl` | data_factory/chess | jsonl | 13,908 | 0 | 0 | 0 | 0 |
| `data_factory/critical_thinking/neon_reasoning_gold.jsonl` | data_factory/critical_thinking | jsonl | 4,223 | 0 | 0 | 0 | 0 |
| `data_factory/gaming_aaa/compact_complete/alpine_cabin_compact.py` | data_factory/gaming_aaa/compact_complete | py | 1,868 | 0 | 0 | 0 | 0 |
| `data_factory/gaming_aaa/compact_complete/modern_penthouse_compact.py` | data_factory/gaming_aaa/compact_complete | py | 1,126 | 0 | 0 | 0 | 0 |
| `data_factory/gaming_aaa/deepseek_props/timber_shelving_clutter.py` | data_factory/gaming_aaa/deepseek_props | py | 790 | 0 | 0 | 0 | 0 |
| `data_factory/gaming_aaa/neon_aaa_critic.jsonl` | data_factory/gaming_aaa | jsonl | 3,508 | 0 | 0 | 0 | 0 |
| `data_factory/gaming_aaa/neon_gold/aaa_fx_and_godot_shaders.py` | data_factory/gaming_aaa/neon_gold | py | 3,393 | 0 | 0 | 0 | 0 |
| `data_factory/gaming_aaa/neon_gold/alpine_timber_cabin.py` | data_factory/gaming_aaa/neon_gold | py | 13,439 | 0 | 0 | 0 | 0 |
| `data_factory/gaming_aaa/neon_gold/blacksmith_workshop_cottage.py` | data_factory/gaming_aaa/neon_gold | py | 11,878 | 0 | 0 | 0 | 0 |
| `data_factory/gaming_aaa/neon_gold/human_biomechanics_walk_ik.py` | data_factory/gaming_aaa/neon_gold | py | 7,107 | 0 | 0 | 0 | 0 |
| `data_factory/gaming_aaa/neon_gold/modern_glass_skyscraper_penthouse.py` | data_factory/gaming_aaa/neon_gold | py | 6,598 | 0 | 0 | 0 | 0 |
| `data_factory/gaming_aaa/neon_gold/outputs/human_walk_stride.json` | data_factory/gaming_aaa/neon_gold/outputs | json | 3 | 0 | 0 | 0 | 0 |
| `data_factory/gaming_aaa/neon_gold/outputs/shaders/fire_flipbook_particle.gdshader` | data_factory/gaming_aaa/neon_gold/outputs/shaders | gdshader | 489 | 0 | 0 | 0 | 0 |
| `data_factory/gaming_aaa/neon_gold/outputs/shaders/hologram_scanline.gdshader` | data_factory/gaming_aaa/neon_gold/outputs/shaders | gdshader | 320 | 0 | 0 | 0 | 0 |
| `data_factory/gaming_aaa/neon_gold/outputs/shaders/pbr_weathering_grime.gdshader` | data_factory/gaming_aaa/neon_gold/outputs/shaders | gdshader | 498 | 0 | 0 | 0 | 0 |
| `data_factory/gaming_aaa/neon_gold/outputs/shaders/wind_foliage_sway.gdshader` | data_factory/gaming_aaa/neon_gold/outputs/shaders | gdshader | 303 | 0 | 0 | 0 | 0 |
| `data_factory/gaming_aaa/neon_gold/scifi_orbital_command_deck.py` | data_factory/gaming_aaa/neon_gold | py | 5,370 | 0 | 0 | 0 | 0 |
| `data_factory/gaming_aaa/qwen4_after_verified/after_trapper_cabin.py` | data_factory/gaming_aaa/qwen4_after_verified | py | 2,937 | 0 | 0 | 0 | 0 |
| `data_factory/knowledge/codex_of_valdris_6vol.txt` | data_factory/knowledge | txt | 1,925 | 0 | 0 | 0 | 0 |
| `data_factory/knowledge/codex_of_valdris_v2_amendment.txt` | data_factory/knowledge | txt | 184 | 0 | 0 | 0 | 0 |
| `data_factory/knowledge/last_light_architecture_bible.md` | data_factory/knowledge | md | 13,662 | 0 | 0 | 0 | 0 |
| `sample_books/chess_openings_and_tactics_manual.txt` | sample_books | txt | 622 | 0 | 0 | 0 | 0 |
| `sample_books/chronicles_of_aethelgard.txt` | sample_books | txt | 841 | 0 | 0 | 0 | 0 |

## Nonzero Source × Benchmark Overlap Matrix

| Training Source | Benchmark | 13-gram Qs | Normalized-Q Qs | Any Qs | Unique shared 13-grams |
| --- | --- | ---: | ---: | ---: | ---: |
| `data_factory/gaming_aaa/deepseek_props/hearth_cauldron_set.py` | `experiments/run_qwen4_stage0_diagnostics.py` | 1 | 0 | 1 | 1 |
| `data_factory/gaming_aaa/deepseek_props/iron_banded_barrels_crates.py` | `experiments/run_qwen4_stage0_diagnostics.py` | 1 | 0 | 1 | 1 |
| `data_factory/gaming_aaa/deepseek_props/modern_glass_office_desk.py` | `experiments/run_qwen4_stage0_diagnostics.py` | 1 | 0 | 1 | 1 |
| `data_factory/gaming_aaa/deepseek_props/oak_trestle_table_bench.py` | `experiments/run_qwen4_stage0_diagnostics.py` | 1 | 0 | 1 | 1 |
| `data_factory/gaming_aaa/deepseek_props/rustic_box_bed.py` | `experiments/run_qwen4_stage0_diagnostics.py` | 1 | 0 | 1 | 1 |
| `data_factory/gaming_aaa/deepseek_props/scifi_hologram_console.py` | `experiments/run_qwen4_stage0_diagnostics.py` | 1 | 0 | 1 | 1 |
| `data_factory/gaming_aaa/deepseek_props/wrought_iron_lantern_rack.py` | `experiments/run_qwen4_stage0_diagnostics.py` | 1 | 0 | 1 | 1 |
| `data_factory/gaming_aaa/deepseek_props_verified.jsonl` | `experiments/run_qwen4_stage0_diagnostics.py` | 1 | 0 | 1 | 1 |
| `data_factory/gaming_aaa/qwen4_after_verified/after_modern_rooftop_studio.py` | `experiments/eval_qwen4_gaming_aaa.py` | 1 | 0 | 1 | 1 |
| `data_factory/gaming_aaa/qwen4_after_verified/after_modern_rooftop_studio.py` | `experiments/train_qwen4_gaming_aaa.py` | 1 | 0 | 1 | 1 |
| `data_factory/knowledge/king_james_bible.txt` | `experiments/study_entire_bible_qwen4.py` | 1 | 0 | 1 | 2 |

## Overlap Examples (Evidence)

### q0119 — `data_factory/gaming_aaa/deepseek_props_verified.jsonl` ↔ `experiments/run_qwen4_stage0_diagnostics.py` (item `None`)

- **Benchmark question:** Write a complete, deterministic, standalone Blender 5.1 Python script (Last Light AAA workflow) to build an enterable **Two-Storey Lakeside Trapper's Timber Cabin** (7.2m x 5.6m) with: - Coursed bevelled fieldstone plinth (0.45m) and stone fireplace/chimney on the gable wall - Half-timbered walls (real oak posts, studs
- **Match types:** 13-gram=True; normalized=none
- **Matched 13-gram(s) (up to 10):** `tris total tris meshes mesh cnt materials len bpy data materials probe pass`
- **Source context:** `len ob data loop triangles print lm metric json dumps name name tris total tris meshes mesh cnt materials len bpy data materials probe pass total tris 600`

### q0119 — `data_factory/gaming_aaa/deepseek_props/hearth_cauldron_set.py` ↔ `experiments/run_qwen4_stage0_diagnostics.py` (item `None`)

- **Benchmark question:** Write a complete, deterministic, standalone Blender 5.1 Python script (Last Light AAA workflow) to build an enterable **Two-Storey Lakeside Trapper's Timber Cabin** (7.2m x 5.6m) with: - Coursed bevelled fieldstone plinth (0.45m) and stone fireplace/chimney on the gable wall - Half-timbered walls (real oak posts, studs
- **Match types:** 13-gram=True; normalized=none
- **Matched 13-gram(s) (up to 10):** `tris total tris meshes mesh cnt materials len bpy data materials probe pass`
- **Source context:** `len ob data loop triangles print lm metric json dumps name name tris total tris meshes mesh cnt materials len bpy data materials probe pass total tris 600`

### q0119 — `data_factory/gaming_aaa/deepseek_props/iron_banded_barrels_crates.py` ↔ `experiments/run_qwen4_stage0_diagnostics.py` (item `None`)

- **Benchmark question:** Write a complete, deterministic, standalone Blender 5.1 Python script (Last Light AAA workflow) to build an enterable **Two-Storey Lakeside Trapper's Timber Cabin** (7.2m x 5.6m) with: - Coursed bevelled fieldstone plinth (0.45m) and stone fireplace/chimney on the gable wall - Half-timbered walls (real oak posts, studs
- **Match types:** 13-gram=True; normalized=none
- **Matched 13-gram(s) (up to 10):** `tris total tris meshes mesh cnt materials len bpy data materials probe pass`
- **Source context:** `false apply unit scale true print lm metric json dumps name name tris total tris meshes mesh cnt materials len bpy data materials probe pass total tris 600`

### q0119 — `data_factory/gaming_aaa/deepseek_props/modern_glass_office_desk.py` ↔ `experiments/run_qwen4_stage0_diagnostics.py` (item `None`)

- **Benchmark question:** Write a complete, deterministic, standalone Blender 5.1 Python script (Last Light AAA workflow) to build an enterable **Two-Storey Lakeside Trapper's Timber Cabin** (7.2m x 5.6m) with: - Coursed bevelled fieldstone plinth (0.45m) and stone fireplace/chimney on the gable wall - Half-timbered walls (real oak posts, studs
- **Match types:** 13-gram=True; normalized=none
- **Matched 13-gram(s) (up to 10):** `tris total tris meshes mesh cnt materials len bpy data materials probe pass`
- **Source context:** `false apply unit scale true print lm metric json dumps name name tris total tris meshes mesh cnt materials len bpy data materials probe pass total tris 600`

### q0119 — `data_factory/gaming_aaa/deepseek_props/oak_trestle_table_bench.py` ↔ `experiments/run_qwen4_stage0_diagnostics.py` (item `None`)

- **Benchmark question:** Write a complete, deterministic, standalone Blender 5.1 Python script (Last Light AAA workflow) to build an enterable **Two-Storey Lakeside Trapper's Timber Cabin** (7.2m x 5.6m) with: - Coursed bevelled fieldstone plinth (0.45m) and stone fireplace/chimney on the gable wall - Half-timbered walls (real oak posts, studs
- **Match types:** 13-gram=True; normalized=none
- **Matched 13-gram(s) (up to 10):** `tris total tris meshes mesh cnt materials len bpy data materials probe pass`
- **Source context:** `false apply unit scale true print lm metric json dumps name name tris total tris meshes mesh cnt materials len bpy data materials probe pass total tris 600`

### q0119 — `data_factory/gaming_aaa/deepseek_props/rustic_box_bed.py` ↔ `experiments/run_qwen4_stage0_diagnostics.py` (item `None`)

- **Benchmark question:** Write a complete, deterministic, standalone Blender 5.1 Python script (Last Light AAA workflow) to build an enterable **Two-Storey Lakeside Trapper's Timber Cabin** (7.2m x 5.6m) with: - Coursed bevelled fieldstone plinth (0.45m) and stone fireplace/chimney on the gable wall - Half-timbered walls (real oak posts, studs
- **Match types:** 13-gram=True; normalized=none
- **Matched 13-gram(s) (up to 10):** `tris total tris meshes mesh cnt materials len bpy data materials probe pass`
- **Source context:** `false apply unit scale true print lm metric json dumps name name tris total tris meshes mesh cnt materials len bpy data materials probe pass total tris 600`

### q0119 — `data_factory/gaming_aaa/deepseek_props/scifi_hologram_console.py` ↔ `experiments/run_qwen4_stage0_diagnostics.py` (item `None`)

- **Benchmark question:** Write a complete, deterministic, standalone Blender 5.1 Python script (Last Light AAA workflow) to build an enterable **Two-Storey Lakeside Trapper's Timber Cabin** (7.2m x 5.6m) with: - Coursed bevelled fieldstone plinth (0.45m) and stone fireplace/chimney on the gable wall - Half-timbered walls (real oak posts, studs
- **Match types:** 13-gram=True; normalized=none
- **Matched 13-gram(s) (up to 10):** `tris total tris meshes mesh cnt materials len bpy data materials probe pass`
- **Source context:** `false apply unit scale true print lm metric json dumps name name tris total tris meshes mesh cnt materials len bpy data materials probe pass total tris 600`

### q0119 — `data_factory/gaming_aaa/deepseek_props/wrought_iron_lantern_rack.py` ↔ `experiments/run_qwen4_stage0_diagnostics.py` (item `None`)

- **Benchmark question:** Write a complete, deterministic, standalone Blender 5.1 Python script (Last Light AAA workflow) to build an enterable **Two-Storey Lakeside Trapper's Timber Cabin** (7.2m x 5.6m) with: - Coursed bevelled fieldstone plinth (0.45m) and stone fireplace/chimney on the gable wall - Half-timbered walls (real oak posts, studs
- **Match types:** 13-gram=True; normalized=none
- **Matched 13-gram(s) (up to 10):** `tris total tris meshes mesh cnt materials len bpy data materials probe pass`
- **Source context:** `false apply unit scale true print lm metric json dumps name name tris total tris meshes mesh cnt materials len bpy data materials probe pass total tris 600`

### q0108 — `data_factory/gaming_aaa/qwen4_after_verified/after_modern_rooftop_studio.py` ↔ `experiments/eval_qwen4_gaming_aaa.py` (item `after_modern_rooftop_studio`)

- **Benchmark question:** Write a complete, deterministic, standalone Blender 5.1 Python script to build an enterable Modern Minimalist Rooftop Glass Studio Loft (8.0m x 6.0m) with dark steel frame columns, floor-to-ceiling tinted glass curtain walls, cantilevered timber deck with glass railing, architectural concrete floor, warm recessed ceili
- **Match types:** 13-gram=True; normalized=none
- **Matched 13-gram(s) (up to 10):** `low profile sofa glass coffee table cantilevered desk with monitor lamp minimalist bookshelf`
- **Source context:** `architectural concrete floor true warm recessed led cove light true interior objects low profile sofa glass coffee table cantilevered desk with monitor lamp minimalist bookshelf capsule probe radius m probe r height m probe h door width`

### q0147 — `data_factory/gaming_aaa/qwen4_after_verified/after_modern_rooftop_studio.py` ↔ `experiments/train_qwen4_gaming_aaa.py` (item `after_modern_rooftop_studio`)

- **Benchmark question:** Write a complete, deterministic, standalone Blender 5.1 Python script to build an enterable Modern Minimalist Rooftop Glass Studio Loft (8.0m x 6.0m) with dark steel frame columns, floor-to-ceiling tinted glass curtain walls, cantilevered timber deck with glass railing, architectural concrete floor, warm recessed ceili
- **Match types:** 13-gram=True; normalized=none
- **Matched 13-gram(s) (up to 10):** `low profile sofa glass coffee table cantilevered desk with monitor lamp minimalist bookshelf`
- **Source context:** `architectural concrete floor true warm recessed led cove light true interior objects low profile sofa glass coffee table cantilevered desk with monitor lamp minimalist bookshelf capsule probe radius m probe r height m probe h door width`

### q0125 — `data_factory/knowledge/king_james_bible.txt` ↔ `experiments/study_entire_bible_qwen4.py` (item `hist_3_benaiah_snow`)

- **Benchmark question:** In 2 Samuel 23:20 (KJV), which mighty man from Kabzeel went down and slew a lion in the midst of a pit in time of snow?
- **Match types:** 13-gram=True; normalized=none
- **Matched 13-gram(s) (up to 10):** `and slew a lion in the midst of a pit in time of`; `slew a lion in the midst of a pit in time of snow`
- **Source context:** `acts he slew two lionlike men of moab he went down also and slew a lion in the midst of a pit in time of snow 23 21 and he slew an egyptian a goodly man and`

## Limitations & Honest Caveats

- External HuggingFace evaluation datasets (MMLU-Pro test, MATH-500 test, KodCode-Light-RL-10K held-out slices, Math-Shepherd, Skywork-Reward, ZebraLogic, etc.) are streamed at runtime and not stored locally; this audit cannot verify their train/test overlap.
- Benchmark question sets built dynamically at runtime (bench_router_500 generated queries, bench_macro_vs_separate external eval loaders, run_overnight_factory streamed eval slices, run_wave4_star_expansion streamed MMLU-Pro) are not statically extractable; only local literal/static question lists are audited.
- Questions embedded inside living_mind/ (e.g. shadow_forge arena prompts) are outside the requested benchmarks/ + experiments/ scope.
- Only surface-form overlap is measured: exact 13-token n-grams and normalized full-question matches. Semantic paraphrase leakage, fact leakage, answer leakage, or shorter n-gram overlap (e.g. 8-grams) are not measured. A clean question still tests facts from books that may contain the underlying answer passages.
- 13-gram overlap is defined only for questions with at least 13 normalized tokens; shorter questions (e.g. 'hi', short math statements, FEN strings) are covered only by normalized-question matching.
- Training json/jsonl records are scanned via all string values; this includes code, answers, reasoning traces, and prompts, which is appropriate for surface-form leakage but means code identifiers/comments can collide with natural-language questions.
- f-string benchmark prompts are normalized with dynamic expression placeholders (e.g. after_exports), so text spanning an interpolation is approximated coherently for both train/eval gaming scripts.
- Chess held-out puzzles are audited using FEN position text as the 'question'; puzzle ID/move-sequence duplication should also be checked separately if desired (note: puzzles_eval_24 is a subset of puzzles_eval_heldout).
- Data_factory/gaming_aaa/qwen4_after_verified/after_*.py are included as local training-ready text decks per the requested data_factory scan, though they may be model outputs from evaluation prompts; their inclusion/exclusion should be reviewed if used for a new training run.
- Local eval snapshots in data_factory/academic/eval are audited as held-out benchmark questions; the experiment script only uses the first 40 of each 50, while this audit checks all 50 in each local file.
- Some local eval files contain duplicate normalized question text with different options/answers (observed: mmlu_pro_biology_50.json has two records whose questions normalize identically); per-benchmark totals dedupe by normalized question and report duplicate_normalized_records_dropped.

## Reproduction

```bash
PYTHONPATH=. .venv/bin/python benchmarks/audit_train_test_overlap.py
# dry run (no files written):
PYTHONPATH=. .venv/bin/python benchmarks/audit_train_test_overlap.py --dry-run
```
