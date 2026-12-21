# STATE.md: Current Snapshot

> **Read this first. Update it last.** Rewrite the snapshot sections every session (do not append). History goes in [SESSION_LOG.md](SESSION_LOG.md).
> If this file disagrees with `python scripts/thesis_status.py`, the filesystem wins. Fix this file.

**Last updated:** 2026-12-21 18:45 (+06) · **by session:** S-006 (in progress) · **git HEAD at update:** `b9a3c42`

---

## 1. Where we are

- **Phase:** **Phase 1 DONE & Gate G-P1 PASSED** (`17/17` P1 tasks `DONE`). **Phase 2 DONE & Gate G0 PASSED** (supervisor Dr. Md. Ashraful Alam confirmed `ADR-015` and froze `ADR-003` / `P0-T04 = DONE` on 2026-12-21). **Phase 3 (`P3-T03`) ACTIVE** (`ADR-017` authorizes full 10,000-note manifest v1 translation on Kaggle `T4 × 2`), while Stage 2 4-backbone cross-lingual audit (`P4-T01`–`P4-T02`) runs in parallel.
- **Active task:** `P3-T03` (Full 10,000-note Stage 1 translation sharded across Kaggle `T4 × 2`) + parallel Stage 2 4-backbone Protocol P1 (`EN / BN / BN-CM`) & P2 audit on Colab T4, followed by first real Stage 3 proposed `LoRA + Sinkhorn OT + CL` training run once manifest v1 completes.
- **One-line status:** Gate `G0` PASSED by supervisor (`ADR-015`); launching full 10,000-note EN→BN/BN-CM translation on Kaggle `T4 × 2` (`ADR-017`) and 4-backbone Stage 2 audit in parallel.

## 2. Next up (in order; dependencies satisfied)

1. **`P3-T03` (DOING):** Run full 10,000-note Stage 1 translation sharded `5,000 + 5,000` across Kaggle `T4 × 2` → pull & verify `data/processed/fairvlmed_paired_en_bn.csv` (`10,000` rows, `0` empty BN), register `R-006`, write `docs/reports/stage1_qc.md` (`P3-T04`), generate `figures/tokenization_tax.png` (`P3-T08`).
2. **`P4-T01`–`P4-T02` (Stage 2 P1 + P2):** Evaluate all 4 backbones (`clip_vit_b16`, `biomedclip_vit_b16`, `mclip_xlmr_vit_b32`, `siglip_i18n_vit_b16`) on all 2,000 real test patients under Protocol P1 (`EN` vs `BN` vs `BN-CM`) + P2 image-only linear probe control → register `R-005`.
3. **`P5-T01` (manifest v1 calibration):** Train our proposed **LoRA (0.65% params, `r=8`, `both`) + Multi-Attribute Sinkhorn OT + Cross-Lingual Consistency** model + `plain_lora` baseline on real paired 10,000 EN+BN scans → register `R-007` (labeled manifest v1 pending Gate `G1` human review & `P5-T02` val-only grid search).
4. **Human review for Gate `G1` (`P3-T05`, `P3-T06`, `P3-T07`):** 2 bilingual raters score the 200-note stratified `data/processed/human_review_sample.csv` (`κ ≥ 0.60`, critical errors `< 5%`) to freeze manifest v2.

## 3. Waiting on human 🧑

| # | What | Task | Needed by |
| :--- | :--- | :--- | :--- |
| H1 | *(Resolved 2026-12-21)* Supervisor Dr. Md. Ashraful Alam confirmed `ADR-015` (Gate G0 PASSED) & froze `ADR-003` (`P0-T04` DONE) | P0-T04 / G0 | DONE |
| H2 | *(Resolved)* Kaggle Free GPU (`29.74 / 30.00 hrs/week` remaining on `T4 × 2`) + Colab T4 verified | — | DONE |
| H4 | **Recruit 2 bilingual raters (≥1 MBBS student / optometrist)** to rate 200 notes (`docs/reports/human_review_guideline.md`) for Gate G1 | P3-T06 | W4 |
| H5 | **Medically trained reviewer checks 112-term glossary** (`data/glossary/glaucoma_en_bn.json`) **+ 30 pilot notes** (manifest v2 / Gate G1) | P3-T01 / P3-T02 | before Gate G1 |
| H6 | Get the official Brac CSE thesis LaTeX template | P8-T01 | W8 |
| H7 | Email the Harvard lab about sharing translated notes | P9-T03 | W5 |

## 4. Gates

| Gate | Criterion (short) | Status |
| :--- | :--- | :--- |
| G-P1 | P1 done, tests green, smoke re-passes | **PASSED** (39+ tests + T4 Stage 1/2/3 smoke green + `ADR-014` H3 prompt sign-off) |
| G0 | FairCLIP reproduction within ±2 AUC / ES-AUC | **PASSED** (`ADR-015` ACCEPTED by supervisor Dr. Md. Ashraful Alam, 2026-12-21; `R-003` Race ES-AUC `66.29%` `+0.79 pp` above paper) |
| G1 | κ ≥ 0.60, critical errors < 5%, manifest v2 frozen | IN PROGRESS (`P3-T03` manifest v1 launching under `ADR-017`; human rating `P3-T06` required before freezing manifest v2) |
| G2 | Stage 2 report, RQ2 verdicts | PENDING (4-backbone P1 + P2 launching now; P3 + P4 after manifest v1) |
| G3 | results-v1 frozen | PENDING |

## 5. Artefact snapshot

| Artefact | State |
| :--- | :--- |
| Dataset `data/raw/Harvard-FairVLMed/` | ✅ 10,000 npz (7000/1000/2000) + CSVs (SHA-256 in RESULTS_REGISTRY R-000) |
| Expanded glossary `data/glossary/glaucoma_en_bn.json` | 🟡 112 terms + `term_frequencies.csv` (`P3-T01` in `REVIEW`, awaiting H5 for manifest v2) |
| Prompt ensembles `configs/prompts.yaml` | ✅ 6 paired EN/BN/BN-CM templates + `en_fairclip` (`P1-T02` DONE, frozen by `ADR-014`) |
| Stage 1 500-note pilot `outputs/stage1/pilot_500_v2/` | ✅ **R-004 registered** (`0%` sentinel leaks, `100%` numbers, `6.86×` CLIP tax) |
| Full paired manifest `data/processed/fairvlmed_paired_en_bn.csv` | 🟡 `P3-T03` launching on Kaggle `T4 × 2` |
| Stage 2 real baseline `outputs/stage2/clip_vit_b16_p1_image_prompt_en_fairclip_seed42/` | ✅ **R-002 registered** (off-the-shelf CLIP B/16 EN P1, real 2,000 test patients) |
| Stage 3 FairCLIP reproduction `outputs/stage3/fairclip_repro_hf_clip_race_en_seed{42,123,2026}/` | ✅ **R-003 registered** (3 seeds, `git_dirty: false`, `1.4764` T4 GPU-hrs) + `G0_supervisor_report.pdf` + `bangla_simple_guide.pdf` |
| Smoke runs `outputs/_smoke/stage{1,2,3}/` | ✅ Isolated under `outputs/_smoke/` with `run_meta.json` (never report) |
| Registered results | `R-000`, `R-001`, `R-002`, `R-003`, `R-004` |

## 6. Known issues

- `P3-T03` runs manifest v1 under `ADR-017` so downstream evaluation/calibration progresses without blocking; Gate `G1` still requires 2-rater human evaluation (`κ ≥ 0.60`, `< 5%` critical errors) on `human_review_sample.csv` before freezing final thesis manifest v2.
- Pilot `R-004` note: `back_translation_flag_rate` is `62.6%` primarily due to strict `min_glossary_score: 0.75` against natural Bangla paraphrases; clinical safety metrics are strong (`0%` sentinel leaks, `100%` numbers, `5.2%` negation mismatch, `4.4%` laterality mismatch, `0.871` LaBSE cosine).

## 7. Environment snapshot

- Local: Windows + PowerShell 5.1, local `.venv/` (Python 3.11.15 + CPU PyTorch 2.16.0 + editable `fair-bangla-vlm` + `pytest` + `sacrebleu` + `kaggle==2.2.5`).
- Remote GPU #1 (Google Colab): `colab.exe` v0.8.1 authenticated, Tesla T4 verified; 0 active sessions running.
- Remote GPU #2 (Kaggle): `kaggle==2.2.5` authenticated (`nafishossainmomen`), `T4 × 2` verified (`29.74 / 30.00 hrs/week` remaining, resets Sat 2026-12-26 00:00 UTC).
- Branch `main`, 11 local commits (HEAD `b9a3c42`).
