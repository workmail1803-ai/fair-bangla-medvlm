# STATE.md: Current Snapshot

> **Read this first. Update it last.** Rewrite the snapshot sections every session (do not append). History goes in [SESSION_LOG.md](SESSION_LOG.md).
> If this file disagrees with `python scripts/thesis_status.py`, the filesystem wins. Fix this file.

**Last updated:** 2026-12-21 22:05 (+06) · **by session:** S-006 · **git HEAD at update:** `de062e8` (S-006 `R-007` + figures + tracking docs ready to commit locally)

---

## 1. Where we are

- **Phase:** **Phase 1 DONE (`G-P1` PASSED)**, **Phase 2 DONE (`G0` PASSED — supervisor confirmed `ADR-015` & froze `ADR-003` / `P0-T04 = DONE`)**. **Phase 3 Manifest v1 DONE (`P3-T03`, `P3-T04` DONE; `P3-T08` in REVIEW pending manifest v2 / Gate G1 human rating)**. **Phase 4 Stage 2 P1 + P2 DONE (`P4-T02`, `P4-T03` DONE, `R-005`)**. **Phase 5 Calibration DONE (`P5-T01` DONE, `R-007`)** — real trained `plain_lora` + `proposed` (LoRA + Multi-Attribute Sinkhorn OT + Cross-Lingual Consistency) models completed on both `CLIP ViT-B/16` (`0.65%` params) and `M-CLIP XLM-R` (`0.36%` params) across all 10,000 paired EN+BN notes!
- **Active task:** none (S-006 deliverables complete; ready for `P5-T02` validation-only λ grid search + `P4-T04`/`P4-T05` secondary Stage 2 P3/P4 audits in S-007, while team completes `P3-T06` 2-rater human evaluation for Gate `G1`).
- **One-line status:** End-to-end real results registered across **`R-000`–`R-007`**: 10,000-note BanglaFairVLMed manifest v1 (`0%` sentinel leaks, `99.61%` numbers, `6.985×` CLIP tax), 4-backbone Stage 2 audit (`BiomedCLIP` `−10.16 pp` EN→BN collapse rescued `+8.27 pp` by `BN-CM`), and real trained Stage 3 LoRA+OT+CL models (`M-CLIP proposed` boosts Bangla AUC **`+7.55 pp`** $p < 10^{-12}$, Bangla Race ES-AUC **`+8.08 pp`**, slashes harmful FN-flips `66.67% → 22.87%`, and halves missed Bangla glaucoma cases `504 → 226 / 1,000`, using only `0.36%` trainable params!).

## 2. Next up (in order; dependencies satisfied)

0. **Housekeeping (needs user approval):** commit S-006 final artefacts (`RESULTS_REGISTRY.md`, `TASKS.md`, `STATE.md`, `SESSION_LOG.md`, `docs/results/stage3_p5t01_summary.csv`, `figures/stage3_p5t01_comparison.png`, `scripts/analysis/make_stage3_p5t01_assets.py`) locally (never `git push` unless explicitly asked).
1. **`P5-T02` (Validation-only λ grid search, `--no-test`):** 9 runs on `CLIP ViT-B/16` (`λ_OT × λ_CL ∈ {0.01, 0.1, 1.0}²`, seed 42, strictly validation-only!) on Kaggle `T4 × 2` (~`3.7 hrs` wall-time across 2 parallel GPUs) → freeze `configs/final/*.yaml` (`P5-T03`) before final 3-seed core runs (`P5-T04`, `P5-T05`).
2. **`P4-T04` + `P4-T05` + `P4-T07` → Gate `G2`:** Add text-only leakage ceiling probe to Stage 2, run P3 (`image+note`) + P4 (`translate-test` BT-EN) on our 10k manifest, and write `docs/reports/stage2_audit.md` for Gate `G2`.
3. **Human review for Gate `G1` (`P3-T06`, `P3-T07`, `P3-T05`):** 2 bilingual raters (≥1 MBBS student / optometrist) independently rate 200 stratified notes (`docs/reports/human_review_guideline.md`, `data/processed/human_review_sample.csv`) → verify `κ ≥ 0.60`, critical errors `< 5%`, remediate clinical flags, freeze manifest v2.
4. **`P8-T01` (HUMAN):** Obtain official Brac University CSE thesis LaTeX template into `thesis/`.

## 3. Waiting on human 🧑

| # | What | Task | Needed by |
| :--- | :--- | :--- | :--- |
| H1 | *(Resolved 2026-12-21)* Supervisor Dr. Md. Ashraful Alam confirmed `ADR-015` (Gate G0 PASSED) & froze `ADR-003` (`P0-T04` DONE) | P0-T04 / G0 | DONE |
| H2 | *(Resolved)* Kaggle Free `T4 × 2` (~`23.9 / 30.0 hrs/wk` remaining) + Colab T4 verified | — | DONE |
| H4 | **Recruit 2 bilingual raters (≥1 MBBS student / optometrist)** to rate 200 stratified notes (`docs/reports/human_review_guideline.md`) for Gate G1 | P3-T06 | W4 |
| H5 | **Medically trained reviewer checks 112-term glossary** (`data/glossary/glaucoma_en_bn.json`) **+ 30 pilot notes** (manifest v2 / Gate G1) | P3-T01 / P3-T02 | before Gate G1 |
| H6 | Get the official Brac CSE thesis LaTeX template | P8-T01 | W8 |
| H7 | Email the Harvard lab about sharing translated notes | P9-T03 | W5 |

## 4. Gates

| Gate | Criterion (short) | Status |
| :--- | :--- | :--- |
| G-P1 | P1 done, tests green, smoke re-passes | **PASSED** (`41/41` unit tests + T4 Stage 1/2/3 smoke green + `ADR-014` H3 prompt sign-off) |
| G0 | FairCLIP reproduction within ±2 AUC / ES-AUC | **PASSED** (`ADR-015` ACCEPTED by supervisor Dr. Md. Ashraful Alam, 2026-12-21; `R-003` Race ES-AUC `66.29%`, `+0.79 pp` above paper) |
| G1 | κ ≥ 0.60, critical errors < 5%, manifest v2 frozen | IN PROGRESS (Manifest v1 `R-006` complete under `ADR-017`; `P3-T06` 2-rater human rating + `P3-T05` remediation required to freeze manifest v2) |
| G2 | Stage 2 report, RQ2 verdicts | IN PROGRESS (`P4-T02` P1 & `P4-T03` P2 DONE as `R-005`; `P4-T04` P3, `P4-T05` P4, & `P4-T07` report next) |
| G3 | results-v1 frozen | PENDING (`P5-T01` calibration DONE as `R-007`; `P5-T02` val-only λ grid + `P5-T04`/`P5-T05` 3-seed runs next) |

## 5. Artefact snapshot

| Artefact | State |
| :--- | :--- |
| Dataset `data/raw/Harvard-FairVLMed/` | ✅ 10,000 npz (7000/1000/2000) + CSVs (`R-000`) |
| Expanded glossary `data/glossary/glaucoma_en_bn.json` | 🟡 112 terms + `term_frequencies.csv` (`P3-T01` in `REVIEW`, awaiting H5 for manifest v2) |
| Prompt ensembles `configs/prompts.yaml` | ✅ 6 paired EN/BN/BN-CM templates + `en_fairclip` (`ADR-014` frozen) |
| Full paired manifest v1 `data/processed/fairvlmed_paired_en_bn.csv` | ✅ **R-006 registered** (10,000 rows, `0` empty BN, `0%` sentinel leaks, `99.61%` numbers, `SHA-256: 2448d0f9...`, git-ignored) + `docs/reports/stage1_qc.md` + `figures/tokenization_tax.png` |
| Stage 2 4-backbone P1+P2 audit `outputs/stage2/*_p1_image_prompt_en_seed42/` | ✅ **R-005 registered** (`CLIP`, `BiomedCLIP`, `M-CLIP`, `SigLIP-i18n`, `n=2,000` real test) + `docs/results/stage2_p1_p2_summary.csv` + `figures/stage2_p1_p2_audit.png` |
| Stage 3 FairCLIP reproduction `outputs/stage3/fairclip_repro_hf_clip_race_en_seed{42,123,2026}/` | ✅ **R-003 registered** (3 seeds, `G0_supervisor_report.pdf`, `bangla_simple_guide.pdf`) |
| Stage 3 Calibration (`P5-T01`) `outputs/stage3/{plain_lora,proposed}_{hf_clip,mclip_xlmr}_r8_both_en_bn_seed42/` | ✅ **R-007 registered** (4 trained LoRA models + adapters + `test_scores.csv` + `embedding_probes.json`) + `docs/results/stage3_p5t01_summary.csv` + `figures/stage3_p5t01_comparison.png` |
| Smoke runs `outputs/_smoke/stage{1,2,3}/` | ✅ Isolated under `outputs/_smoke/` (never report) |
| Registered results | `R-000`, `R-001`, `R-002`, `R-003`, `R-004`, `R-005`, `R-006`, `R-007` |

## 6. Known issues

- `R-006` / `R-007` use manifest v1 (`ADR-017`) and default hyperparameters (`λ_OT=0.1, λ_CL=0.1`) prior to `P5-T02` val-only λ tuning and Gate `G1` human evaluation; label transparently as calibration/manifest-v1 results until `P5-T03` + Gate `G1` freeze.
- `M-CLIP XLM-R` without gradient checkpointing uses `13.9 GB` VRAM on T4 (`batch_size=32`, fits cleanly with `0` OOMs); for larger ranks (`r=16, 32`) in `P6-T02`, monitor VRAM or drop micro-batch to `16` (`grad_accum=4`).
- `human_review_sample.csv` currently holds `5,946` flagged/stratified notes; extract a clean `200`-row balanced blind rating sheet when raters are recruited (`P3-T06`).

## 7. Environment snapshot

- Local: Windows + PowerShell 5.1, local `.venv/` (Python 3.11.15 + CPU PyTorch 2.16.0 + editable `fair-bangla-vlm` + `pytest` + `sacrebleu` + `kaggle==2.2.5`). **41/41 unit tests passing**.
- Remote GPU #1 (Google Colab): `colab.exe` v0.8.1 authenticated, Tesla T4 verified; **0 active sessions running**.
- Remote GPU #2 (Kaggle): `kaggle==2.2.5` authenticated (`nafishossainmomen`), `T4 × 2` verified end-to-end across Stage 1 & Stage 3 (`~23.9 / 30.00 hrs/week` free GPU quota remaining, resets Sat 2026-12-26 00:00 UTC; **0 active kernels running**); `scripts/kaggle_launch.ps1` supports `-ParallelDualGpu`, `-KernelSources`, and auto-removes stale `torchao`.
- Branch `main`, 15 local commits (HEAD `de062e8`); S-006 `R-007` docs & Stage 3 chart ready for local commit.
