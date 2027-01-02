# Eval & Confound Bug Hunt (Living Mind)

**Scope (read-only audit):** `living_mind/academic_arena.py`, `living_mind/brain.py`, `living_mind/study_engine.py`, `living_mind/factory_trainer.py`, `living_mind/iq_engine.py`, `living_mind/shadow_forge.py`, `living_mind/execution_trace.py`, `benchmark_living_mind.py`, `benchmarks/*.py`, `experiments/*.py` (excluding `data_factory/frontier_logs/`).  
**Constraint respected:** no MLX load, no process kills, no source edits/commits.  
**Already known (not re-reported as new):** `max_think_tokens=240` think-budget chop in `living_mind/academic_arena.py` + `living_mind/brain.py`.

---

## CRITICAL

### 1) Academic sandbox confirmation overwrites a valid answer with a 180-token 2nd-pass answer (grading/truncation confound)
- **Evidence:** `living_mind/academic_arena.py:244-279` — on sandbox path it generates `out1` (560 tokens), extracts python, runs sandbox, then **always** generates `out2` with `max_tokens=180`, `enable_thinking=False` and sets `txt = out2["text"]` (line 279) even when sandbox fails / out2 is empty / out2 truncates.
- **Why it matters:** a correct out1 can be replaced by a truncated/empty out2; accuracy becomes sensitive to a tiny confirmation budget and to sandbox-path control flow, not model knowledge. This also makes base-vs-LoRA deltas noisy.
- **Reproduction:** run `evaluate_academic_subject(..., use_python_sandbox=True)` on an item where out1 contains a correct `\boxed{}` answer but no python block or where out2 hits 180 tokens; observe `pred` comes from out2 only.
- **Fix:** only accept out2 if it contains a parseable, non-empty final answer (and/or higher grader confidence); otherwise keep out1. Give out2 a budget >= out1 answer budget (or at least 320). Record `selected_pass` in rows.

### 2) Packed SFT sequences train on the 2nd sample's prompt tokens (label leak / wrong loss target)
- **Evidence:** `living_mind/factory_trainer.py:232-255` — when packing two samples it builds `packed_ids = ids_a + ids_b` but keeps `chosen_off = off_a` (offset into first sample only) and stores one dataset item.
- **Why it matters:** loss is computed over `packed_ids[off_a:]`, which includes **sample B's prompt/system/user tokens** as supervised targets. This contaminates gradients and can inflate/deflate loss unpredictably; packed vs non-packed runs are not comparable.
- **Reproduction:** tokenize two short pairs, pack them, inspect `packed_ids[off_a:]`; it spans B's prompt + B's answer.
- **Fix:** do not pack samples with different prompt boundaries into one label-masked sequence unless you supply per-token loss masks. Safest fix: disable packing for chat SFT (`pack_sequences=False`) or pack only same-prompt continuations with an explicit mask array.

### 3) `save`/resume/cache can compare incompatible eval runs (silent metric confound)
- **Evidence:** `experiments/run_academic_college_mastery.py:52-113` reuses cached `before_base`/`after_pure_cartridge`/`after_full_system` when keys exist; no eval-code hash, model-id hash, dataset hash, max_tokens/think settings, or grader version. Similar pattern in `experiments/eval_qwen4_gaming_aaa.py:136-156` merges into existing summary.
- **Why it matters:** reported "before -> after" can mix different models, prompts, truncation limits, or grader bugs. A stale "before" makes LoRA gains/losses meaningless.
- **Reproduction:** run once, change eval logic (or model), rerun; script prints `[REUSED ...]` and keeps old numbers.
- **Fix:** key cached results by `{model_id, eval_file_sha256, n_items, prompt_version, grader_version, max_tokens, max_think_tokens, temp, sandbox_mode}`. Refuse reuse on mismatch.

### 4) "Full system" comparison is not a pure base-vs-LoRA comparison (tool/prompt confound)
- **Evidence:** `experiments/run_academic_college_mastery.py:55-105` compares `before_base` (no sandbox, no vault, base MCQ/math prompt) to `after_full_system` (LoRA + OpenStax vault + SymPy sandbox + python-agent prompt). `academic_arena.py:244-291` uses different system prompts and extra tool turn for sandbox mode.
- **Why it matters:** FULL SYSTEM delta attributes gains to the cartridge even when they come from prompt change, retrieval, or Python execution. The script prints a single verdict line as if it were one progression.
- **Reproduction:** run base with `use_python_sandbox=True`/vault context (same prompt/tooling) and compare; delta shrinks/changes.
- **Fix:** report a 2x2 matrix: `{base,lora} x {no_tools,tools+vault}`. Only `base(no_tools)` vs `lora(no_tools)` is a pure LoRA effect.

## HIGH

### 5) MCQ fallback grabs the last A-J token in the tail (false positives/negatives)
- **Evidence:** `living_mind/academic_arena.py:72-103` — after boxed/explicit patterns fail, fallback returns the last standalone `[A-J]` in the last 120 chars (`re.findall(r"\b([A-J])\b", tail)`), returning it as a prediction (`box_fallback=True`).
- **Why it matters:** common prose letters ("A ...", option mentions) can be graded as the chosen answer; empty/rambling outputs can become "answered". Inflates/deflates MCQ accuracy nondeterministically.
- **Reproduction:** model outputs `"Option A is tempting but B fails because..."` (no final answer) -> extractor returns `A` or `B` depending on tail; graded as answered.
- **Fix:** remove last-letter-in-tail fallback or gate it behind `allow_ambiguous=False` default; require an explicit answer marker. At minimum mark as `ambiguous_fallback` and exclude from primary accuracy.

### 6) Empty boxed-math fallback is misreported as `box_fallback=False`
- **Evidence:** `living_mind/academic_arena.py:128-141` — when no `\boxed{}` is found it sets `box_fallback=True`, extracts fallback, but if final `pred` is empty it resets `box_fallback=False` (line 138) and returns empty pred.
- **Why it matters:** telemetry undercounts fallback/format failures; confound metrics look cleaner than reality.
- **Reproduction:** output with no boxed answer and no extractable final line => returned `(False, "", False)`.
- **Fix:** keep `box_fallback` as "boxed missing" (or separate `used_fallback` vs `had_answer` flags); never clear it on empty pred.

### 7) Closed-book exam grading is permissive and can false-pass / false-fail
- **Evidence:** `living_mind/study_engine.py:247-320` — `grade_closed_book_answer` passes on `recall >= 0.66` or `(total==2 and matched==2)`; refusal detection only checks start/first 120 chars for a few phrases; number-word mapping is small; fallback fact extraction (`_filter_answer_facts`, lines 214-245) invents "distinctive" numbers/words from ground truth not in question.
- **Why it matters:** mastery can be inflated by partial keyword hits and by fallback facts that are not the intended required facts. It can also miss refusals phrased differently.
- **Reproduction:** answer containing 2/3 required keywords plus wrong conclusion passes at 66%. A model saying "I really do not know" after a long preamble may evade the first-120-char refusal check depending on phrasing/position.
- **Fix:** require all critical facts or an explicit per-item rubric; detect refusal anywhere; don't synthesize required facts when author-provided facts are missing/in question—mark item invalid instead.

### 8) Held-out exam split is systematically biased (index 0 never held out)
- **Evidence:** `living_mind/study_engine.py:155-183` — split computes candidate indices then forces `while ... idx <= 0 ...: idx = (idx+1)%n`; selected held-out indices are therefore never 0.
- **Why it matters:** the first exam item (and any item shifted into index 0) is always in the RLVR-practice pool, leaking its chapter/position into training selection. Held-out set is not representative.
- **Reproduction:** n=6 => held indices {2,4}; n=4 => {2}; index 0 always practice.
- **Fix:** use a seeded hash of item id/question for deterministic partitioning, or remove `idx <= 0` special-case and allow index 0.

### 9) "Held-out" exam is only held out from RLVR weak-spot drilling, not from studying source text
- **Evidence:** `living_mind/study_engine.py:1265-1395` — exam is generated from chapter text (`_generate_exam_bank`, 560-625), study notes are generated from the same chapters (`_generate_seal_study_notes`, 700+), pre/post eval uses held-out exam but model was trained on same-book chapter-derived SEAL notes.
- **Why it matters:** reported "closed-book mastery" measures memorization of studied source, not generalization to unseen questions. This is acceptable for an internal mastery gate but misleading if presented as generalization.
- **Reproduction:** inspect flow: same `chapters` feed exam generation and SEAL note generation.
- **Fix:** label metric as "same-source closed-book recall"; for generalization, hold out chapters/passages (not just questions) or use an independently authored exam.

### 10) Study-engine exam has no truncation/empty-answer telemetry
- **Evidence:** `living_mind/study_engine.py:642-699` (`_run_closed_book_exam`) ignores `generate_text` return fields (`hit_max_tokens`, `truncation_reason`, `think_chopped`, tokens). It grades `res["text"]` directly.
- **Why it matters:** truncation can look like forgetting/incorrect recall; base-vs-lobe comparisons are confounded the same way academic arena already had to guard against.
- **Reproduction:** force small `max_tokens` or induce long answer; exam records FAIL with no truncation flag.
- **Fix:** capture and persist truncation fields per exam item; exclude/flag truncated-empty preds from mastery denominator.

## MEDIUM

### 11) Shadow-forge ORPO has wrong lp_c fallback when capture box is empty
- **Evidence:** `living_mind/shadow_forge.py:1005-1045` — if `exact_lp_c_box` is empty, fallback sets `lp_c_exact = min(-float(loss_val.item()), -1e-5)` (uses negative loss as logprob proxy).
- **Why it matters:** wrong `lp_c_exact` corrupts `delta/sig_neg/w_r` for rejected gradient weighting; can apply unstable or inverted pressure on hard-mined negatives.
- **Reproduction:** make `chosen_orpo_fn` not execute/capture (mock or graph anomaly) -> fallback path uses loss value.
- **Fix:** hard-fail if exact lp_c not captured; never substitute loss for logprob.

### 12) Sequence packing can silently drop/duplicate intent is hard to audit; also trims answer tails by token count
- **Evidence:** `living_mind/factory_trainer.py:232-255` packing logic; `shadow_forge.py:650-689` `_tokenize_keep_prompt` trims answer to `max_ans` (`ans_ids[:max_ans]`) with no "was_truncated" return.
- **Why it matters:** over-budget examples are silently truncated at token boundary (can cut EOS/mid-thought) unless caller filters. Factory trainer does filter (`len(c_ids) < max_seq_length - 4`) — good — but other callers may not.
- **Reproduction:** pass an answer longer than `max_seq_length - len(prompt_ids)` to `_tokenize_keep_prompt`; returned ids end mid-answer.
- **Fix:** return a truncation flag; callers must drop or mark truncated training examples.

### 13) Gaming AAA "AFTER" eval is best-of-3 with critic/tool-assisted revisions, not a single-shot LoRA eval
- **Evidence:** `experiments/eval_qwen4_gaming_aaa.py:72-135` generates draft, then up to 2 critic-guided revisions and accepts if score improves / ok flips true. Summary stores final accepted score.
- **Why it matters:** compared to a one-shot base number in comments (`Base Qwen4 scored 15/100`), this is an unfair apples-to-oranges comparison (extra tokens, extra model calls, critic lobe, retries).
- **Reproduction:** run script; observe `[Surgical Rev ...] accepted=...` can replace draft score.
- **Fix:** report `draft1_score`, `best_of_n_score`, `n_revisions`, `critic_used`, and compare against base under same protocol.

### 14) Zero-forgetting check is too weak to support "0.0% catastrophic forgetting" claim
- **Evidence:** `experiments/run_academic_college_mastery.py:131-170` — only 5 prompts total; pass criterion is substring `all(tok.lower() in out["text"].lower() for tok in exp)`; no baseline-before-study comparison, no unrelated-control prompts, no truncation tracking; prints "0.0% CATASTROPHIC FORGETTING CHECK" regardless of result.
- **Why it matters:** substring hits can false-pass; tiny sample can miss real forgetting; failures are not "0.0%".
- **Reproduction:** model outputs any text containing `528` and `Mistlands` tokens in wrong context => PASS.
- **Fix:** use the same graded exam format with held-out questions, larger N, include control/no-lobe baseline, and rename metric to observed pass rate.

### 15) `benchmark_living_mind.py` is not a verifiable benchmark (crash-on-empty, no assertions, no determinism)
- **Evidence:** `benchmark_living_mind.py:36-38` indexes `hits[0]` without checking empty; lines 56-114 print results but assert nothing; generation uses nonzero temps (0.2) and no fixed seeds; "proving" claim in docstring.
- **Why it matters:** script can crash or "pass" with degraded outputs; not publishable evidence.
- **Reproduction:** empty vault/search index or no hit => `IndexError` at line 37.
- **Fix:** add explicit assertions/thresholds, guard empty hits, log raw outputs + machine-readable JSON, fix seeds/temps for eval mode.

### 16) Factory trainer hardcodes `mastery_post=1.0` on seal
- **Evidence:** `living_mind/factory_trainer.py:470-483` sets `mastery_pre=0.0, mastery_post=1.0` in catalog metadata regardless of any evaluation.
- **Why it matters:** downstream UI/reports can display fabricated mastery.
- **Reproduction:** seal any cartridge via `train_int8_cartridge`; catalog shows 100% mastery without exam.
- **Fix:** store `null`/omitted unless measured; write actual eval results when available.

## MEDIUM/LOW (but real)

### 17) Academic grader normalizes away structure too aggressively and can misgrade equivalent forms
- **Evidence:** `living_mind/academic_arena.py:105-167` — string norm strips all `\s$\\{}` (`frac12` vs `1/2`), sympy parse is best-effort with broad `except Exception: pass`.
- **Why it matters:** some equivalent answers fail string path and also fail sympy parse (custom notation, tuples, units text), causing false negatives; broad exception hides parse bugs.
- **Reproduction:** predicted `\frac{1}{2}` vs truth `1/2` relies on sympy; sympy parse failure returns incorrect.
- **Fix:** add structured numeric/interval/tuple normalizers; log parse failures per item; keep a "ungraded_parse_error" bucket.

### 18) `run_python_sandbox` leaves temp files behind; subprocess env inherits full environment
- **Evidence:** `living_mind/academic_arena.py:170-195` uses `NamedTemporaryFile(delete=False)` and never unlinks in `finally`; runs with inherited env.
- **Why it matters:** disk clutter in repeated evals; environment leakage can make verification non-reproducible.
- **Reproduction:** run many sandbox evals; `/tmp` accumulates `.py` files.
- **Fix:** unlink in `finally`; pass minimal env; keep timeout (already present).

### 19) Audit script can false-positive "overlap" / misses semantic contamination
- **Evidence:** `benchmarks/audit_train_test_overlap.py:31-45, 200-260` uses exact 13-gram contiguous match and normalized-question containment; does not canonicalize math/MCQ choices, ignores paraphrase contamination, and only scans declared local sources.
- **Why it matters:** can report "clean" when leaked paraphrases exist, or report overlap for boilerplate. Good as a first-pass gate, not proof of no-leak.
- **Reproduction:** paraphrase an eval question in training data => no 13-gram hit.
- **Fix:** label as lexical-contamination audit; add embedding/fuzzy nearest-neighbor pass and choice-aware canonicalization.

## Notes on inspected areas with no additional concrete bug found
- `living_mind/execution_trace.py`: simple JSONL append/read helpers; swallow exceptions (low-risk telemetry only).
- `living_mind/iq_engine.py`: not fully exhaustively audited line-by-line in this pass after higher-priority eval files; no eval-metric claim path as central as study/academic/benchmarks. Recommend a follow-up focused pass on sandbox grading/rollback acceptance criteria.

## Priority fix order
1. `factory_trainer.py` packed-sequence label mask/off-by-prompt (**CRITICAL**). 
2. `academic_arena.py` sandbox second-pass overwrite + MCQ fallback (**CRITICAL/HIGH**).
3. `run_academic_college_mastery.py` result-cache keying + 2x2 fair comparison (**CRITICAL/HIGH**).
4. `study_engine.py` grading/held-out split/truncation telemetry (**HIGH**).
5. `shadow_forge.py` ORPO fallback + eval protocol labeling (**MEDIUM**).
