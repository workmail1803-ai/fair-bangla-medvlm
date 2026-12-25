# TASKS.md: Master Task Plan

> The single list of every task in the thesis. Agents: read [AGENTS.md](../../AGENTS.md) §8 for conventions.
> **Status:** `TODO` · `DOING` · `BLOCKED` · `REVIEW` · `DONE` · `DROPPED`  **Owner:** `AI` · `HUMAN` · `AI+HR` (AI does it, a human reviews)
> Week numbers follow the master plan (W1 starts Mon 21 Dec 2026). Shift them if the Brac calendar differs.
> To add a task: append it to the right phase with the next free ID and add a row to the index. Never renumber.

---

## Phase overview and gates

```mermaid
flowchart LR
    P0["P0 Foundation (done)"] --> P1["P1 Pre-flight fixes"]
    P1 --> GP1{"G-P1: tests green"}
    GP1 --> P2["P2 FairCLIP reproduction"]
    GP1 --> P3["P3 Stage 1 Benchmark"]
    P2 --> G0{"G0: within 2 AUC of FairCLIP"}
    P3 --> G1{"G1: kappa at least 0.6, critical errors under 5%"}
    G0 --> P4["P4 Stage 2 Audit"]
    G1 --> P4
    P4 --> G2{"G2: RQ2 answered"}
    G2 --> P5["P5 Stage 3 Method"]
    P5 --> P6["P6 Ablations and Explainability"]
    P6 --> P7["P7 Analysis and Results Freeze"]
    P7 --> G3{"G3: results-v1 frozen"}
    G3 --> P8["P8 Thesis Writing and Defence"]
    G3 --> P9["P9 Impact: paper, release, demo"]
```

| Gate | Pass criterion | Blocks |
| :--- | :--- | :--- |
| **G-P1** | All P1 code tasks DONE, `pytest` green, smoke test re-passes with the new code | P2, P3 compute |
| **G0** | FairCLIP-repro (CLIP ViT-B/16, EN) test AUC and race ES-AUC within ±2.0 points of the published FairCLIP Table 3 values | P4, P5 |
| **G1** | Human review κ ≥ 0.60; critical-error rate (negation / number / laterality) < 5%; manifest v2 frozen with hash | P4, P5 |
| **G2** | Stage 2 report written; RQ2a/RQ2b verdicts recorded (gap confirmed **or** null documented) | P5 |
| **G3** | All results registered; figures reproducible from scripts; git tag `results-v1` | Final writing |

---

## Task index

| ID | Title | Owner | Depends on | Week | Status |
| :--- | :--- | :---: | :--- | :---: | :---: |
| P0-T01 | Build 3-stage pipeline scaffold | AI | — | — | DONE |
| P0-T02 | Download and verify Harvard-FairVLMed | AI | — | — | DONE |
| P0-T03 | Dataset statistics and label-leakage analysis | AI | P0-T02 | — | DONE |
| P0-T04 | Thesis master plan + defence Q&A | AI+HR | P0-T03 | — | DONE |
| P0-T05 | Agent operating system (AGENTS.md, state files, status script) | AI | — | — | DONE |
| P0-T06 | End-to-end synthetic smoke test | AI | P0-T01 | — | DONE |
| P1-T01 | Remove test-time note leakage; add evaluation protocols P1–P4 | AI | P1-T14 | W1 | DONE |
| P1-T02 | Meaning-equivalent EN/BN/BN-CM prompt ensembles | AI+HR | — | W1 | DONE |
| P1-T03 | Guard against silent BN→EN fallback | AI | — | W1 | DONE |
| P1-T04 | Add `fairclip_repro` baseline | AI | P2-T01 | W1 | DONE |
| P1-T05 | Group-stratified batch sampler for OT | AI | — | W1 | DONE |
| P1-T06 | Fix open_clip LoRA placement + per-encoder param log | AI | — | W1 | DONE |
| P1-T07 | Method-vs-method statistics module | AI | — | W1 | DONE |
| P1-T08 | Translation QC upgrade (protection, negation, chrF++, LaBSE) | AI | — | W2 | DONE |
| P1-T09 | Run provenance + `outputs/_smoke/` separation | AI | — | W1 | DONE |
| P1-T10 | Code-mixed (BN-CM) and translate-test (BT-EN) conditions | AI | P1-T08 | W2 | DONE |
| P1-T11 | Multi-condition evaluation + CLFR + missed-per-1000 metrics | AI | P1-T01, P1-T10 | W2 | DONE |
| P1-T12 | Tokenization Tax analysis | AI | — | W2 | DONE |
| P1-T13 | Add BiomedCLIP and SigLIP-i18n backbones (Stage 2) | AI | P1-T01 | W2 | DONE |
| P1-T14 | **Do first:** test environment (local uv venv and/or Colab CPU) + baseline `pytest` run | AI | — | W1 | DONE |
| P1-T15 | Full test suite + smoke tests on the new code → **G-P1** | AI | P1-T01..T13, P1-T16, P1-T17 | W2 | DONE |
| P1-T16 | Correct README claims (98% statistic, zero-shot description, smoke numbers) | AI | P1-T01 | W2 | DONE |
| P1-T17 | Implement the ADR-003 model-selection rule in the trainer | AI | P1-T01 | W1 | DONE |
| P2-T01 | Extract the exact FairCLIP protocol (paper + official repo) → ADR | AI | — | W1 | DONE |
| P2-T02 | First real number: zero-shot CLIP B/16 EN on the real test set (P1) | AI | P1-T01, P1-T09 | W2 | DONE |
| P2-T03 | FairCLIP-repro training, 3 seeds → **G0** | AI | P1-T04, G-P1 | W2–3 | DONE |
| P2-T04 | Reproduction report `docs/reports/G0_reproduction.md` | AI | P2-T03 | W3 | DONE |
| P3-T01 | Expand the ophthalmology glossary to about 100 terms + abbreviations | AI+HR | — | W2 | REVIEW |
| P3-T02 | 500-note pilot translation + manual inspection | AI+HR | P1-T08, P3-T01 | W3 | REVIEW |
| P3-T03 | Full 10k translation → manifest v1 | AI | P3-T02 | W3 | DONE |
| P3-T04 | Automatic QC report | AI | P3-T03 | W4 | DONE |
| P3-T05 | Fix flagged notes → manifest v2 (frozen, hashed) | AI+HR | P3-T04 | W4 | TODO |
| P3-T06 | Human review: guideline, rater recruitment, 200-note ratings | HUMAN | P3-T03 | W4–5 | TODO |
| P3-T07 | κ, error taxonomy, critical-error rate → **G1** | AI | P3-T06 | W5 | TODO |
| P3-T08 | Tokenization Tax report + figure on the real benchmark | AI | P1-T12, P3-T05 | W5 | REVIEW |
| P3-T09 | Benchmark datasheet + freeze | AI+HR | P3-T07 | W5 | TODO |
| P3-T10 | *(Stretch)* 100 natively written Bangla notes | HUMAN | P3-T09 | W6–8 | TODO |
| P4-T01 | Embedding cache for all backbones × conditions | AI | G0, G1, P1-T13 | W6 | TODO |
| P4-T02 | P1 zero-shot audit (all backbones × conditions) | AI | P4-T01 | W6 | DONE |
| P4-T03 | P2 image-only linear probe (control) | AI | P4-T01 | W6 | DONE |
| P4-T04 | P3 image+note probe + text-only leakage ceiling | AI | P4-T01 | W6 | DONE |
| P4-T05 | P4 translate-test evaluation | AI | P4-T01 | W6 | DONE |
| P4-T06 | Stage 2 statistics: DeLong, McNemar, diff-in-diff, CLFR by subgroup | AI | P4-T02..T05 | W7 | DONE |
| P4-T07 | Stage 2 report + figures → **G2** | AI+HR | P4-T06 | W7 | DONE |
| P5-T01 | Calibration run (time / VRAM) + update the compute budget | AI | G-P1, G1 | W8 | DONE |
| P5-T02 | λ grid search (validation only) | AI | P5-T01 | W8 | DONE |
| P5-T03 | Freeze final configs + selection ADR | AI+HR | P5-T02 | W8 | DONE |
| P5-T04 | Core runs: CLIP B/16, 7 methods × 3 seeds | AI | P5-T03, G2 | W9–10 | DOING |
| P5-T05 | Core runs: M-CLIP XLM-R, 7 methods × 3 seeds | AI | P5-T03, G2 | W10–11 | TODO |
| P5-T06 | Main results table + method-vs-method tests | AI | P5-T04, P5-T05 | W11 | TODO |
| P6-T01 | Loss ablations × 3 seeds | AI | P5-T03 | W12 | TODO |
| P6-T02 | Rank and placement sweep | AI | P5-T03 | W12 | TODO |
| P6-T03 | Embedding leakage probes before/after | AI | P5-T04 | W12 | TODO |
| P6-T04 | Grad-CAM gallery + flip-case gallery | AI+HR | P5-T04 | W12 | TODO |
| P6-T05 | *(Stretch)* Open VLM external check (500 patients, EN vs BN) | AI | P4-T07 | W12 | TODO |
| P7-T01 | Results aggregation script → `docs/results/` | AI | P5-T06, P6-T01 | W13 | TODO |
| P7-T02 | 5 "WOW" figures via `scripts/make_figures.py` | AI | P7-T01 | W13 | TODO |
| P7-T03 | Hypothesis verdict table H1–H4 | AI+HR | P7-T01 | W13 | TODO |
| P7-T04 | Results freeze: tag `results-v1` → **G3** | AI+HR | P7-T01..T03 | W13 | TODO |
| P8-T01 | Get the Brac thesis template → `thesis/` | HUMAN | — | W8 | TODO |
| P8-T02 | Verified bibliography (`thesis/references.bib`) | AI+HR | P8-T01 | W8–14 | TODO |
| P8-T03 | Chapters 1–2: Introduction, Background and Related Work | AI+HR | P8-T02 | W9–10 | TODO |
| P8-T04 | Chapter 3: Benchmark (Stage 1) | AI+HR | G1 | W10 | TODO |
| P8-T05 | Chapter 4: Method | AI+HR | P5-T03 | W11 | TODO |
| P8-T06 | Chapter 5: Experimental setup | AI+HR | P5-T03 | W11 | TODO |
| P8-T07 | Chapter 6: Results (from the registry only) | AI+HR | G3 | W14 | TODO |
| P8-T08 | Chapters 7–8: Discussion, Limitations, Ethics, Conclusion | AI+HR | P8-T07 | W14 | TODO |
| P8-T09 | Appendices | AI | G3 | W14 | TODO |
| P8-T10 | Citation audit of the full thesis | AI | P8-T03..T09 | W15 | TODO |
| P8-T11 | Defence slides (14 + backup) | AI+HR | G3 | W15 | TODO |
| P8-T12 | Supervisor review cycles | HUMAN | P8-T08 | W15 | TODO |
| P8-T13 | Mock defence + update the Q&A bank | HUMAN | P8-T11 | W16 | TODO |
| P9-T01 | Workshop or conference paper draft | AI+HR | G3 | W14–16 | TODO |
| P9-T02 | Open-source release (code, adapters, model cards) | AI+HR | G3 | W16 | TODO |
| P9-T03 | Ask the Harvard lab for permission to release translated notes | HUMAN | G1 | W5 | TODO |
| P9-T04 | Interactive demo (Gradio): "same eye, different language" | AI | P5-T04 | W16 | TODO |
| P9-T05 | Poster + project page | AI+HR | G3 | W16 | TODO |

---

## Phase 0: Foundation ✅

### P0-T01 · Build 3-stage pipeline scaffold · `AI` · DONE
- **Outputs:** `src/fair_bangla_vlm/**`, `scripts/run_stage{1,2,3}_*.py`, `configs/*.yaml`, `tests/`, `scripts/colab_launch.ps1`. Git commit `646a9d2`.
- **DoD:** [x] all modules present [x] CLI entry points [x] unit tests file [x] README

### P0-T02 · Download and verify Harvard-FairVLMed · `AI` · DONE
- **Outputs:** `data/raw/Harvard-FairVLMed/{Training(7000),Validation(1000),Test(2000)}/*.npz`, `data_summary.csv`, `gpt-4_summarized_notes.csv`.
- **DoD:** [x] 10,000 `.npz` counted [x] split sizes match 7000/1000/2000

### P0-T03 · Dataset statistics and label-leakage analysis · `AI` · DONE
- **Outputs:** `scripts/analysis/dataset_stats.py`; numbers recorded in RESULTS_REGISTRY (R-000).
- **Key findings:** prevalence 50.5%; Black 64.9% vs White 47.9%; negation phrases in 31.7% of negatives vs 15.2% of positives (the note leaks the label); test Spanish n = 31.
- **DoD:** [x] script reproducible with stdlib [x] registered

### P0-T04 · Thesis master plan + defence Q&A · `AI+HR` · DONE
- **Outputs:** `docs/THESIS_MASTER_PLAN.md`
- **DoD:** [x] written [x] **team + supervisor have reviewed and agreed on RQs, hypotheses and primary endpoints** (confirmed 2026-12-21, `ADR-003` ACCEPTED)

### P0-T05 · Agent operating system · `AI` · DONE
- **Outputs:** `AGENTS.md`, `docs/agent/{STATE,TASKS,DECISIONS,SESSION_LOG,RESULTS_REGISTRY}.md`, `scripts/thesis_status.py`, `.agents/skills/colab-operator/`
- **DoD:** [x] files created [x] status script runs locally

### P0-T06 · End-to-end synthetic smoke test · `AI` · DONE
- **Outputs:** `outputs/stage3/proposed_hf_clip_r8_both_seed42/` (**synthetic; moved to `outputs/_smoke/` by P1-T09**)
- **Note:** proves the pipeline runs (0.65% trainable params measured). **Not a result.**

---

## Phase 1: Pre-flight fixes (code audit) · gate **G-P1**

> Why: the master plan §7 found issues that would invalidate results or be caught by examiners. **No real experiment until G-P1 passes** (P2-T01, P2-T02 and P3-T01 may run in parallel).

### P1-T01 · Remove test-time note leakage; add evaluation protocols · `AI` · DONE
- **Problem:** the clinical note leaks into test-time scoring in **three** places:
  (a) `evaluate_zero_shot(fuse_note_weight=0.35)` in `src/fair_bangla_vlm/evaluation/runner.py`;
  (b) `src/fair_bangla_vlm/training/trainer.py` calls it with the default, for validation selection and the final test;
  (c) `scripts/run_stage2_eval.py` calls it with the default; and `evaluate_linear_probe` concatenates image + note (so it is really P3, but it is labelled "linear_probe").
- **Config schema:** add to `configs/base.yaml`:
  ```yaml
  evaluation:
    primary_protocol: p1_image_prompt   # enum: p1_image_prompt | p2_image_probe | p3_image_note | p4_translate_test
    secondary_protocols: [p2_image_probe, p3_image_note]
    p3_fuse_note_weight: 0.35           # used ONLY by p3_image_note
  ```
- **Scope (what "add protocols" means here):** **implement** P1 (default, `fuse_note_weight=0`), **P2** (a linear probe on the image embedding only), and **P3** (the existing fusion / image+note probe, renamed and labelled). **P4** is only reserved as an enum value; it is implemented in P1-T10/P1-T11 once BT-EN exists. The P3 text-only leakage ceiling is P4-T04. Updating the README belongs to P1-T16.
- **Steps:**
  1. `runner.py`: default `fuse_note_weight=0.0`; add a `protocol` argument; split `evaluate_linear_probe` into `image_only` (P2) and `image_note` (P3) modes.
  2. Thread `protocol` through `trainer.py` (validation + test) and `run_stage2_eval.py`. The trainer always uses P1.
  3. Every output JSON gets `"protocol": "<enum>"` and `"notes_used_at_test": true|false`.
- **DoD:** [x] unit test: P1 scores do not change when the note embedding changes [x] unit test: the P2 probe receives no text features [x] every Stage 2/3 output JSON has `protocol` + `notes_used_at_test` [x] trainer and Stage 2 default to P1 [x] `pytest` green in the P1-T14 environment (`7 passed`)

### P1-T02 · Meaning-equivalent prompt ensembles · `AI+HR` · DONE
- **Problem:** EN "A photo of glaucoma" ≠ BN "গ্লুকোমা আক্রান্ত চোখের ফান্ডাস ছবি" (different content), which confounds the comparison.
- **Steps:** create `configs/prompts.yaml` with ≥5 positive/negative template pairs per language condition (EN, BN, BN-CM), each BN/BN-CM pair an exact translation of its EN pair. Also keep FairCLIP's original prompt as `en_fairclip` for reproduction. Score by averaging the ensemble embeddings.
- **DoD:** [x] `configs/prompts.yaml` (6 paired templates per EN/BN/BN-CM + `en_fairclip`) [x] Stage 2/3 configs reference it (`evaluation/prompts.py`) [x] **a native Bangla speaker on the team has checked equivalence** (recorded in `ADR-014`, 2026-12-20) [x] test for ensemble averaging (`test_prompt_ensembles.py`)

### P1-T03 · Guard against silent BN→EN fallback · `AI` · DONE
- **Problem:** `PairedFairVLMedDataset.__getitem__` quietly uses `note_en` when `note_bn` is empty. That would fake a "zero gap".
- **DoD:** [x] raise `ValueError` with the count of missing notes unless `allow_en_fallback=True` (smoke only) [x] unit test (`test_dataset_guards.py`) [x] the loader also validates BN-CM / BT-EN columns when requested

### P1-T04 · Add `fairclip_repro` baseline · `AI` · DONE
- **Depends:** P2-T01 (exact protocol).
- **Steps:** a new method that trains on **EN notes only** with OT on **one configurable attribute** (default race), matching FairCLIP hyperparameters from ADR-005. Add it to the CLI `choices` (currently `fairclip_plus` exists in `objectives.py` but not in the CLI).
- **DoD:** [x] CLI choice (`fairclip_repro` + `fairclip_plus` in `run_stage3_train.py`) [x] config `configs/baselines/fairclip_repro.yaml` [x] smoke-tested (end-to-end `train_stage3` smoke test in `test_fairclip_repro.py`) [x] unit test that BN notes are unused (`test_fairclip_repro.py`)

### P1-T05 · Group-stratified batch sampler · `AI` · DONE
- **Problem:** OT runs per micro-batch, and gradient accumulation does not enlarge it. Asian patients are about 8%, so roughly 2–3 per batch of 32, which makes OT noisy or skipped.
- **Steps:** `src/fair_bangla_vlm/data/samplers.py` with a sampler that guarantees ≥ k (config, default 4) samples per group of the chosen attribute(s) per batch. Make it configurable and default on for OT methods.
- **DoD:** [x] sampler + test (every batch meets the minimum; `test_stratified_sampler.py`) [x] config flag (`stage3_lora_ot.yaml`) [x] OT diagnostics log the number of groups active per batch (`sinkhorn.py`)

### P1-T06 · Fix open_clip LoRA placement · `AI` · DONE
- **Problem:** in `models/lora_adapter.py::_matches_encoder`, `visual.transformer.*` contains `"transformer."`, so `vision_only` matches nothing on open_clip. Fused QKV means only `out_proj` gets adapted.
- **DoD:** [x] correct encoder detection for both backends (`classify_encoder_module`) [x] trainable parameters per encoder logged in telemetry (`count_parameters_by_encoder`) [x] test with a tiny fake module tree (`test_lora_placement.py`) [x] comparison of adapter capacity across backbones documented in an ADR (`ADR-013`)

### P1-T07 · Method-vs-method statistics · `AI` · DONE
- **Steps:** in `evaluation/stats.py`, add a paired bootstrap of ΔAUC and ΔES-AUC between two score vectors on the same patients, DeLong between methods, Holm across the baseline family, and seed aggregation (mean ± SD).
- **DoD:** [x] functions + tests on synthetic known-difference data (`test_method_stats.py`) [x] save per-patient test scores (`test_scores.csv`: patient_id, y, score_en, score_bn, …) in every run so comparisons can be made later (`trainer.py`, `run_stage2_eval.py`)

### P1-T08 · Translation QC upgrade · `AI` · DONE
- **Steps:**
  1. Protect `PERSON`/`DATE_TIME`/`LOCATION`, numbers, and eye abbreviations (OD/OS/OU) with sentinel tokens before MT and restore them afterwards.
  2. Negation check (EN: no/not/without/denies/negative/ruled out; BN: না/নেই/নয়/বিহীন/ছাড়া/নেতিবাচক).
  3. Laterality check (right/left/both ↔ ডান/বাম/উভয়).
  4. chrF++ (sacrebleu) and LaBSE cosine between EN and back-translation.
  5. A combined flag rule set in config.
- **DoD:** [x] each check unit-tested with fixtures (`translation/qc.py`, `test_translation_qc.py`) [x] new manifest columns (`qc_*`, `note_bt_en`) [x] `sacrebleu`, `sentence-transformers` added to the requirements (`pyproject.toml`, `requirements-colab.txt`)

### P1-T09 · Run provenance + smoke separation · `AI` · DONE
- **Steps:** a utility writing `run_meta.json` (resolved config, argv, git hash + dirty flag, seed, torch/transformers/peft versions, GPU, UTC timestamp) into every run dir. `--smoke-test` writes to `outputs/_smoke/`. Move the existing smoke run there.
- **DoD:** [x] `run_meta.json` in all three stages (`utils/provenance.py`, `run_stage{1,2,3}_*.py`) [x] smoke output relocated (`outputs/_smoke/stage3/proposed_hf_clip_r8_both_seed42`) [x] `thesis_status.py` flags run dirs without `run_meta.json`

### P1-T10 · Code-mixed and translate-test conditions · `AI` · DONE
- **Steps:** `note_bn_cm` = BN with glossary terms restored to English (term table + placeholder method). `note_bt_en` = back-translation, which already exists. Both go into the manifest.
- **DoD:** [x] columns created by Stage 1 (`translation/code_mixed.py`, `pipeline.py`, `test_code_mixed.py`) [x] 20 BN-CM examples printed in the pilot report for human sanity checking (`bn_cm_examples.md` in `run_stage1_translate.py`)

### P1-T11 · Multi-condition evaluation + new metrics · `AI` · DONE
- **Steps:** generalise the paired evaluation from {EN, BN} to N conditions. Add **CLFR** (decision flip rate vs EN) overall and per subgroup, plus **missed glaucoma per 1,000 screened** per condition × group.
- **DoD:** [x] metrics + tests (`metrics.py`, `runner.py`, `test_multi_condition_eval.py`) [x] report schema documented in `docs/reports/SCHEMA.md`

### P1-T12 · Tokenization Tax analysis · `AI` · DONE
- **Steps:** extend `analyze_token_lengths` to the CLIP-BPE, XLM-R, and SigLIP-i18n tokenizers. Report tokens/word, % of notes over the limit, and **% of note characters retained within the context window**, per condition.
- **DoD:** [x] JSON report + plotting function (`translation/tokenization_tax.py`, `pipeline.py`, `test_tokenization_tax.py`) [x] works on multi-condition DataFrames (pilot & full manifest)

### P1-T13 · Add BiomedCLIP and SigLIP-i18n backbones · `AI` · DONE
- **Steps:** open_clip `hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224` and `hf-hub:timm/ViT-B-16-SigLIP-i18n-256` (sigmoid scoring with bias) in `vlm_wrapper.py`. Stage 2 only.
- **DoD:** [x] both load and give embeddings on Colab (`p1t13-check`: BiomedCLIP 512-d, SigLIP-i18n 768-d with `logit_bias=True`) [x] zero-shot scoring is correct for SigLIP (sigmoid + `logit_bias`, `test_backbones_siglip.py`) [x] added to `stage2_eval.yaml`

### P1-T14 · Test environment (DO FIRST in P1) · `AI` · DONE
- **Why first:** AGENTS.md §7 requires green tests before any code task is DONE, so every other P1 code task depends on this one.
- **Steps:** preferred is a local `uv venv .venv --python 3.11` + `uv pip install torch --index-url https://download.pytorch.org/whl/cpu` + `uv pip install -e . pytest`. The fallback is `pytest` on a Colab CPU session via `colab run`. Run the existing suite once to get a baseline.
- **DoD:** [x] the environment works [x] the baseline `pytest -q` result is recorded (`4 passed`, 0 pre-existing failures) [x] the exact commands are written into AGENTS.md §6 (replacing "no ML stack")

### P1-T15 · Full suite + smoke tests → G-P1 · `AI` · DONE
- **DoD:** [x] `pytest -q` all green (`37 passed` in local `.venv`) [x] Stage 1, Stage 2, and Stage 3 smoke tests all passed on Colab Tesla T4 (`outputs/_smoke/stage{1,2,3}/`, all with `run_meta.json`) [x] G-P1 marked PASSED in STATE.md (after `ADR-014` sign-off on `P1-T02`)

### P1-T16 · Correct README claims · `AI` · DONE
- **Problem:** the README states the unverified "98% undiagnosed" figure (ADR-007) and describes evaluation that fuses notes at test time (ADR-004).
- **DoD:** [x] statistic replaced with `[CITATION NEEDED]` referencing ADR-007 / P8-T02 [x] protocols P1–P4 described clearly [x] link to `AGENTS.md` for AI contributors; smoke-test `0.65%` number removed

### P1-T17 · Implement the ADR-003 selection rule · `AI` · DONE
- **Problem:** `configs/stage3_lora_ot.yaml` has `selection_metric: es_auc`, and the trainer uses the `mean_es_auc` of its own definition (which includes the note-language ES-AUC). ADR-003 specifies the mean validation ES-AUC over {race, gender, ethnicity, language} × {EN, BN}, with validation AUC ≥ plain_lora validation AUC − 1.0.
- **Steps:** add `selection: {metric: mean_es_auc_attr_x_lang, auc_floor_reference: plain_lora, auc_floor_margin: 1.0}` to the config. The trainer computes exactly this and logs both the criterion value and whether the constraint was met. The plain_lora reference validation AUC is read from its run dir (or passed explicitly).
- **DoD:** [x] config + implementation (`selection.py`, `trainer.py`, `stage3_lora_ot.yaml`) [x] unit test for the criterion (`test_selection_rule.py`) [x] `results.json` records the selection rule used

---

## Phase 2: Reproduction anchor · gate **G0**

### P2-T01 · Extract the exact FairCLIP protocol · `AI` · DONE
- **Steps:** read the FairCLIP CVPR 2024 paper and the official repo (github.com/Harvard-Ophthalmology-AI-Lab/FairCLIP). Record prompts, text field, hyperparameters (lr, batch, epochs, Sinkhorn blur/weight), metric definitions, and Table 3 numbers for CLIP ViT-B/16 (zero-shot and FairCLIP), for **all four attributes**.
- **DoD:** [x] ADR-005 written with exact values + source links [x] published target numbers copied into RESULTS_REGISTRY as `EXTERNAL` reference entries (`R-001`)

### P2-T02 · First real number · `AI` · DONE
- **Steps:** Stage 2, P1 protocol, CLIP ViT-B/16, EN prompts only (no translation needed), real test set, seed 42.
- **DoD:** [x] run dir with `run_meta.json` (`outputs/stage2/clip_vit_b16_p1_image_prompt_en_fairclip_seed42/`) [x] registered as `R-002` (R-001 holds external FairCLIP Table 3 reference from P2-T01) [x] compared with the published zero-shot numbers (50.90% off-the-shelf natural CLIP vs 67.84% domain-fine-tuned CLIP in FairCLIP Table 3 / `R-001`)

### P2-T03 · FairCLIP-repro training → G0 · `AI` · DONE
- **DoD:** [x] 3 seeds (`{42, 123, 2026}`, Colab T4 `1.4764` GPU-hrs, `git_dirty: false`, registered as `R-003`) [x] mean ± SD of AUC and ES-AUC for race, gender, ethnicity, language (`scripts/analysis/g0_reproduction_summary.py`) [x] G0 verdict (±2.0) in STATE.md (Race ES-AUC `+0.79 pp` green; Test AUC `-2.02 pp`, 0.02 pp borderline miss) [x] diagnosed using official code (`ADR-005`) and recorded in `ADR-015` before continuing

### P2-T04 · Reproduction report · `AI` · DONE
- **DoD:** [x] `docs/reports/G0_reproduction.md` with published (`R-001`) vs off-the-shelf (`R-002`) vs ours (`R-003`), differences, paired bootstrap/DeLong stats, compute calibration, and supervisor sign-off checklist

---

## Phase 3: Stage 1 benchmark (BanglaFairVLMed) · gate **G1**

### P3-T01 · Glossary expansion · `AI+HR` · REVIEW
- **Steps:** mine frequent ophthalmic terms and abbreviations from the GPT-4 summaries (IOP, CDR/C:D, OD/OS/OU, POAG, NTG, PACG, HVF, RNFL, OCT, gonio, SLT, LPI, CCT, Tmax, MD, PSD…) and add Bangla equivalents plus a "keep in English for BN-CM" flag.
- **DoD:** [x] ≥100 entries (`112` curated entries in `data/glossary/glaucoma_en_bn.json` with aliases, categories, critical & `keep_in_en_for_cm` flags) [x] frequency table saved (`data/glossary/term_frequencies.csv` via `scripts/analysis/mine_glossary_terms.py`) [ ] **reviewed by a medically trained Bangla speaker** (record the name and date in an ADR — H5)

### P3-T02 · 500-note pilot · `AI+HR` · REVIEW
- **DoD:** [x] stratified 500 (label × race) translated on Kaggle T4 (`outputs/stage1/pilot_500_v2/`, `0.1059 GPU-hrs`, `git_dirty: false`, `R-004`, authorized by `ADR-016`) [x] QC stats (`0%` sentinel leaks, `100%` number preservation, `5.2%` negation mismatch, `4.4%` laterality mismatch, LaBSE `0.871`, chrF++ `58.5`, CLIP `6.86×` Tokenization Tax) [ ] 30 notes inspected by a human, with issues logged [ ] go/no-go decision recorded

### P3-T03 · Full translation → manifest v1 · `AI` · DONE
- **DoD:** [x] `data/processed/fairvlmed_paired_en_bn.csv` with `note_en, note_bn, note_bn_cm, note_bt_en` + QC columns, 10,000 rows, no empty BN (`SHA-256: 2448d0f9...`, commit `600956d`, `ADR-017`) [x] GPU-hours logged (`1.5680` Kaggle `T4 × 2` GPU-hrs, `47.8 min` wall-time, registered as `R-006`)

### P3-T04 · Automatic QC report · `AI` · DONE
- **DoD:** [x] `docs/reports/stage1_qc.md`: score distributions, flag rates, **negation mismatch rate** (`4.50%`), number (`99.61%`) and laterality (`5.10%` mismatch) preservation, primary vs secondary selection share (`35.13%` BanglaT5 / `64.87%` NLLB), aggregate tables & pointers to private git-ignored examples (`R-006`)

### P3-T05 · Fix flagged notes → manifest v2 · `AI+HR` · TODO
- **DoD:** [ ] flagged notes re-translated (other system / NLLB-1.3B / LLM) or hand-fixed, with an audit column `fix_method` [ ] **SHA-256 of manifest v2 recorded in ADR + RESULTS_REGISTRY** [ ] manifest v2 copied to Google Drive (private)

### P3-T06 · Human review · `HUMAN` · TODO
- **Steps:** an AI drafts `docs/reports/human_review_guideline.md` (MQM-lite categories: Terminology, Number, Negation, Laterality, Omission, Fluency; severities: critical / major / minor). The team recruits 2 bilingual raters (≥1 MBBS student or optometrist). Each rates the same 200 stratified notes independently.
- **DoD:** [x] guideline (`docs/reports/human_review_guideline.md`) [ ] 2 completed rating sheets in `data/processed/` (git-ignored) [ ] rater info (anonymised) recorded

### P3-T07 · Agreement and error analysis → G1 · `AI` · TODO
- **DoD:** [ ] Cohen's κ per category [ ] critical-error rate with 95% CI [ ] error taxonomy table [ ] G1 verdict in STATE.md

### P3-T08 · Tokenization Tax report · `AI` · REVIEW
- **DoD:** [x] `outputs/stage1/token_length_report.json` on manifest v1 (`n=10,000`, `R-006`; re-verify on manifest v2 after G1) [x] figure `figures/tokenization_tax.png` [x] registered (`R-006`)

### P3-T09 · Datasheet + freeze · `AI+HR` · TODO
- **DoD:** [ ] `docs/reports/datasheet_BanglaFairVLMed.md` (Gebru et al. format: motivation, composition, collection, preprocessing, uses, distribution = restricted by licence, maintenance)

### P3-T10 · *(Stretch)* Natively written subset · `HUMAN` · TODO
- 100 test patients' summaries rewritten from scratch in Bangla by medical students, used as an "authentic" test condition.

---

## Phase 4: Stage 2 language-shift audit · gate **G2**

### P4-T01 · Embedding cache · `AI` · TODO
- **DoD:** [ ] image and text embeddings per backbone × condition × split saved as `.npy` on Drive [ ] cache keyed by manifest hash + model ID

### P4-T02 · P1 zero-shot audit · `AI` · DONE
- 4 backbones (CLIP B/16, BiomedCLIP, M-CLIP, SigLIP-i18n) × {EN, BN, BN-CM} prompts. Thresholds chosen on validation.
- **DoD:** [x] all results JSON + `test_scores.csv` (`outputs/stage2/*_p1_image_prompt_en_seed42/`, commit `1cc104e`, `git_dirty: false`) [x] registered (`R-005`)

### P4-T03 · P2 image-only linear probe (control) · `AI` · DONE
- **DoD:** [x] shows a zero language gap by construction (sanity check: `0.00 pp`, `CLFR = 0.0%`, `κ = 1.0` across all 4 backbones; P2 AUC `74.70%–77.87%`) [x] registered (`R-005`)

### P4-T04 · P3 image+note + text-only leakage ceiling · `AI` · DONE
- **DoD:** [x] image+note probe for each condition (`EN`, `BN`, `BN-CM` across all 4 backbones, `R-008`, commit `44bc905`) [x] text-only probe AUC (`71.58%–75.67%` EN vs `50.39%–53.01%` BN leakage ceiling) [x] registered (`R-008`) and labelled secondary

### P4-T05 · P4 translate-test · `AI` · DONE
- **DoD:** [x] BT-EN through English & multilingual backbones (zero-shot fusion + image+note probe + text-only across all 4 backbones, `R-008`) [x] registered (`R-008`)

### P4-T06 · Stage 2 statistics · `AI` · DONE
- **DoD:** [x] paired DeLong + McNemar per backbone (EN vs each condition) [x] difference-in-differences bootstrap per subgroup (H2b, `BiomedCLIP` gender Holm $p = 0.024$) [x] CLFR per subgroup [x] Holm correction [x] all in `docs/results/stage2_*.csv` (`make_stage2_full_audit.py`)

### P4-T07 · Stage 2 report → G2 · `AI+HR` · DONE
- **DoD:** [x] `docs/reports/stage2_audit.md` with H2a/H2b verdicts [x] figures: `stage2_p1_p2_audit.png` (dumbbell), `stage2_p1_to_p4_protocols.png`, `stage2_flip_heatmap.png` [x] Gate G2 marked PASSED in STATE.md (manifest v1 per `ADR-018`)

---

## Phase 5: Stage 3 parameter-efficient debiasing

### P5-T01 · Calibration run · `AI` · DONE
- **DoD:** [x] full `proposed` + `plain_lora` runs on Kaggle `T4 × 2` for both `CLIP ViT-B/16` (`0.65%` LoRA) and `M-CLIP XLM-R` (`0.36%` LoRA) under P1 + stratified sampler (`R-007`, commit `de062e8`) [x] min/epoch (`4.93` CLIP / `8.00` M-CLIP), peak VRAM (`1.22 GB` CLIP / `13.9 GB` M-CLIP), GPU-hours (`0.82` / `1.33` per run) recorded in `R-007` [x] compute budget calibration logged (`R-007` / `SESSION_LOG.md` S-006; total 42 core runs ≈ `~45 T4 GPU-hrs`, comfortably inside our `55–65` budget + Kaggle `24 hrs/wk` remaining!)

### P5-T02 · λ grid (validation only) · `AI` · DONE
- λ_OT × λ_CL ∈ {0.01, 0.1, 1.0}², CLIP B/16, seed 42. **The test split must not be evaluated** (`--no-test` verified across all 9 runs).
- **DoD:** [x] 9 runs (`outputs/stage3/grid_ot*_cl*_hf_clip_r8_both_seed42/`, `6.9606` T4 GPU-hrs, `git_dirty: false`, `R-009`) [x] validation table (`docs/results/p5t02_lambda_grid.csv` + `figures/p5t02_lambda_grid.png`) [x] chosen by the pre-registered rule (ADR-003: **`λ_OT=0.1, λ_CL=0.01`** unique winner with `val_es_auc=58.25%`, `val_auc_mean=66.21% >= 64.62%` floor met)

### P5-T03 · Freeze final configs · `AI+HR` · DONE
- **DoD:** [x] `configs/final/*.yaml` for every method × backbone (`clip_vit_b16_{proposed,baselines,full_ft}.yaml`, `mclip_xlmr_{proposed,baselines,full_ft}.yaml`) [x] ADR recording the choice **before** any test evaluation (`ADR-019`, ACCEPTED 2026-12-25) [x] git commit (committed & pushed to `origin/main` before `P5-T04`)

### P5-T04 · Core runs, CLIP B/16 · `AI` · DOING
- Methods: `proposed, plain_lora, full_ft, fairclip_repro, gr_lora, fair_lora, mi_lora` × seeds {42, 123, 2026} = 21 runs. (Zero-shot and translate-test come from Stage 2.)
- **DoD:** [ ] 21 run dirs with `run_meta.json` + `test_scores.csv` [ ] registered

### P5-T05 · Core runs, M-CLIP XLM-R · `AI` · TODO
- **DoD:** [ ] 21 runs [ ] registered

### P5-T06 · Main results table · `AI` · TODO
- **DoD:** [ ] mean ± SD over seeds for AUC, ES-AUC (each attribute), DEOdds, FNR gap, CLFR, per condition [ ] paired bootstrap + DeLong for proposed vs each baseline, Holm-corrected [ ] `docs/results/main_table.csv` + LaTeX export

---

## Phase 6: Ablations and explainability

### P6-T01 · Loss ablations · `AI` · TODO
- `no_ot`, `no_cl`, OT on demographics only, OT on language only × 3 seeds (CLIP B/16).
- **DoD:** [ ] 12 runs [ ] ablation table [ ] H4 verdict

### P6-T02 · Rank and placement sweep · `AI` · TODO
- **DoD:** [ ] rank {4, 8, 16, 32} and placement {both, vision, text}, seed 42 [ ] table + params-vs-ES-AUC plot

### P6-T03 · Embedding leakage probes · `AI` · TODO
- **DoD:** [ ] race / gender / language probe AUC on zero-shot vs plain_lora vs proposed embeddings [ ] table

### P6-T04 · Grad-CAM + flip gallery · `AI+HR` · TODO
- **DoD:** [ ] 6–8 patients whose decision flips EN→BN under the baseline but not under proposed, with Grad-CAM for both [ ] human checks that the examples are not cherry-picked (selection rule documented)

### P6-T05 · *(Stretch)* Open VLM external check · `AI` · TODO
- Qwen2-VL-2B or MedGemma zero-shot on 500 stratified test patients, EN vs BN questions.

---

## Phase 7: Analysis and results freeze · gate **G3**

### P7-T01 · Aggregation script · `AI` · TODO
- **DoD:** [ ] `scripts/aggregate_results.py` walks `outputs/`, validates `run_meta.json`, writes `docs/results/*.csv` [ ] idempotent

### P7-T02 · WOW figures · `AI` · TODO
- **DoD:** [ ] `scripts/make_figures.py` creates: tokenization tax, dumbbell per group, flip heatmap, Pareto (AUC vs ES-AUC, bubble = params), Grad-CAM grid → `figures/` (PNG + PDF)

### P7-T03 · Hypothesis verdicts · `AI+HR` · TODO
- **DoD:** [ ] table H1–H4: supported / not supported / inconclusive, with test statistic, CI, and registry IDs

### P7-T04 · Freeze → G3 · `AI+HR` · TODO
- **DoD:** [ ] all registry entries complete [ ] `git tag results-v1` [ ] STATE.md G3 PASSED

---

## Phase 8: Thesis writing and defence

> Rule: chapter text may quote numbers **only** with a registry ID in a LaTeX comment, e.g. `% R-014`.

### P8-T01 · Brac thesis template · `HUMAN` · TODO
- **DoD:** [ ] official Brac CSE LaTeX/Overleaf template in `thesis/` [ ] compiles

### P8-T02 · Verified bibliography · `AI+HR` · TODO
- **DoD:** [ ] `thesis/references.bib`, every entry with a DOI/arXiv/URL checked (use the `citation-checker` skill) [ ] core set: FairCLIP, CLIP, M-CLIP, SigLIP, BiomedCLIP, LoRA, Sinkhorn/Cuturi, GeomLoss, NLLB, BanglaT5/BanglaNMT, XLM-R, DeLong, Holm, ES-AUC sources, FairMedFM / medical fairness surveys, Bangladesh glaucoma epidemiology

### P8-T03 … P8-T09 · Chapters · `AI+HR` · TODO
- Ch1 Introduction (motivation, RQs, contributions) · Ch2 Background and Related Work · Ch3 BanglaFairVLMed Benchmark · Ch4 Method · Ch5 Experimental Setup · Ch6 Results · Ch7 Discussion, Limitations, Ethics · Ch8 Conclusion and Future Work · Appendices (glossary, review guideline, hyperparameters, compute log, extra tables).
- **DoD per chapter:** [ ] drafted by AI [ ] reviewed by a team member [ ] supervisor comments resolved [ ] all numbers carry registry IDs

### P8-T10 · Citation audit · `AI` · TODO
- **DoD:** [ ] citation-checker run over the full PDF [ ] all issues fixed

### P8-T11 · Defence slides · `AI+HR` · TODO
- **DoD:** [ ] 14 slides + 5 backup, following master plan §12 [ ] every number traced to the registry

### P8-T12 · Supervisor review cycles · `HUMAN` · TODO
### P8-T13 · Mock defence · `HUMAN` · TODO
- **DoD:** [ ] at least 2 rehearsals using the master plan §9 question bank [ ] new questions and answers added to the bank

---

## Phase 9: Impact (beyond the grade)

### P9-T01 · Paper draft · `AI+HR` · TODO
- Candidate venues *(verify current deadlines first)*: MICCAI FAIMI workshop, BLP workshop (Bangla Language Processing), CVPR/ICCV medical CV workshops, ACL/EMNLP Findings.
- **DoD:** [ ] 4–8 page draft in the venue template [ ] supervisor approval

### P9-T02 · Open-source release · `AI+HR` · TODO
- **DoD:** [ ] cleaned README with reproduction commands [ ] LoRA adapters on HF Hub with model cards (no data) [ ] licence file for code [ ] tagged GitHub release

### P9-T03 · Dataset permission request · `HUMAN` · TODO
- **DoD:** [ ] email to the Harvard Ophthalmology AI Lab asking whether translated derivatives can be shared [ ] reply recorded in an ADR

### P9-T04 · Interactive demo · `AI` · TODO
- **DoD:** [ ] Gradio app: pick a test image → EN vs BN prediction (baseline vs proposed) → Grad-CAM [ ] runs locally/Colab [ ] "research only" disclaimer [ ] no raw data published (local use only, unless permission is granted)

### P9-T05 · Poster + project page · `AI+HR` · TODO
