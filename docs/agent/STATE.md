# STATE.md: Current Snapshot

> **Read this first. Update it last.** Rewrite the snapshot sections every session (do not append). History goes in [SESSION_LOG.md](SESSION_LOG.md).
> If this file disagrees with `python scripts/thesis_status.py`, the filesystem wins. Fix this file.

**Last updated:** 2026-12-25 22:32 (+06) · **by session:** S-008 (in progress) · **git HEAD at update:** `82c8716` (committing `P5-T03` + pushing to GitHub, then launching `P5-T04`)

---

## 1. Where we are

- **Phase:** **Phase 1 DONE (`G-P1` PASSED)**, **Phase 2 DONE (`G0` PASSED)**, **Phase 3 Manifest v1 DONE (`P3-T03`, `P3-T04` DONE; Gate `G1` awaiting `P3-T06` human review)**, **Phase 4 Stage 2 DONE (`G2` PASSED, `R-005` + `R-008`)**, **Phase 5 Config Freeze DONE (`P5-T01`, `P5-T02`, `P5-T03` DONE, `ADR-019` ACCEPTED)** → **`P5-T04` (`CLIP ViT-B/16` 3-seed core runs) ACTIVE**!
- **Active task:** `P5-T04` (Core 3-seed runs on `CLIP ViT-B/16` across Kaggle `T4 × 2` + Colab `T4`).
- **One-line status:** **Gate `G2` PASSED** (`R-008`: English text-only leakage `71.6%–75.7%` collapses `−19` to `−25 pp` in Bangla even on multilingual VLMs; adding Bangla notes hurts below P2 image-only; `BiomedCLIP` gender DiD Holm $p = 0.024$) AND all **9 `P5-T02` validation-only runs DONE (`R-009`)** selecting **`λ_OT = 0.1, λ_CL = 0.01`** as the unique `ADR-003` floor-passing winner (`58.25%` val ES-AUC, `62.90%` val BN AUC, `7.55%` FN-flip, `116` missed BN/1k)!

## 2. Next up (in order; dependencies satisfied)

0. **Housekeeping + `P5-T03` sign-off (needs user approval):** Approve `ADR-019` (`λ_OT = 0.1, λ_CL = 0.01`) and commit S-007 files (`R-009`, `configs/final/*.yaml`, `ADR-019`, `p5t02_lambda_grid.{csv,png}`, `STATE.md`, `TASKS.md`, `SESSION_LOG.md`) locally so `P5-T03` becomes `DONE` (`git_dirty: false`).
1. **`P5-T04` (Core 3-seed runs, `CLIP ViT-B/16`):** Train frozen `proposed (λ_OT=0.1, λ_CL=0.01)`, `plain_lora`, `full_ft`, `gr_lora`, `fair_lora`, `mi_lora` × seeds `{42, 123, 2026}` (`fairclip_repro` × 3 seeds ALREADY DONE in `R-003`! → `18` remaining runs ≈ `14.5` T4 GPU-hrs, fits easily across Kaggle `T4 × 2` `~17.8 hrs` left + Colab `T4`!).
2. **`P5-T05` (Core 3-seed runs, `M-CLIP XLM-R`):** 7 methods × 3 seeds on `M-CLIP XLM-R` using frozen `configs/final/mclip_xlmr_*.yaml` (Kaggle quota resets Sat 2026-12-26 00:00 UTC with fresh `30 hrs`!).
3. **`P6-T01`–`P6-T04`:** Loss ablations (`no_ot`, `no_cl`), LoRA rank/placement sweep, embedding probes table, and Grad-CAM flip gallery.
4. **Human review for Gate `G1` (`P3-T06`, `P3-T07`, `P3-T05`):** 2 bilingual raters (`≥1` MBBS student / optometrist) rate 200 stratified notes (`docs/reports/human_review_guideline.md`) to finalize manifest v2 before Gate `G3`.

## 3. Waiting on human 🧑

| # | What | Task | Needed by |
| :--- | :--- | :--- | :--- |
| H1 | *(Resolved 2026-12-21)* Supervisor confirmed `ADR-015` (Gate G0) & `ADR-003` (`P0-T04`) | P0-T04 / G0 | DONE |
| H2 | *(Resolved)* Kaggle Free `T4 × 2` (`~17.8 / 30.0 hrs/wk` left; resets Sat Dec 26) + Colab `T4` verified | — | DONE |
| H4 | **Recruit 2 bilingual raters (≥1 MBBS student / optometrist)** to rate 200 stratified notes (`docs/reports/human_review_guideline.md`) for Gate G1 | P3-T06 | before Gate G3 |
| H5 | **Medically trained reviewer checks 112-term glossary + 30 pilot notes** (manifest v2 / Gate G1) | P3-T01 / P3-T02 | before Gate G3 |
| H6 | Get the official Brac CSE thesis LaTeX template | P8-T01 | W8 |
| H7 | Email the Harvard lab about sharing translated notes | P9-T03 | W5 |
| H8 | **Confirm `P5-T03` / `ADR-019` (`λ_OT=0.1, λ_CL=0.01`)** + local commit to launch `P5-T04` 3-seed core runs | P5-T03 | now |

## 4. Gates

| Gate | Criterion (short) | Status |
| :--- | :--- | :--- |
| G-P1 | P1 done, tests green, smoke re-passes | **PASSED** (`43/43` unit tests + T4 smoke green + `ADR-014`) |
| G0 | FairCLIP reproduction within ±2 AUC / ES-AUC | **PASSED** (`ADR-015` ACCEPTED by supervisor; `R-003` Race ES-AUC `+0.79 pp`) |
| G1 | κ ≥ 0.60, critical errors < 5%, manifest v2 frozen | IN PROGRESS (Manifest v1 `R-006` audited via `ADR-018`; formal 2-rater `P3-T06`/`P3-T07` required prior to final freeze `G3`) |
| G2 | Stage 2 report, RQ2 verdicts | **PASSED** (`docs/reports/stage2_audit.md`, `R-005` + `R-008`: H2a SUPPORTED, H2b PARTIALLY SUPPORTED with BiomedCLIP gender DiD Holm $p = 0.024$) |
| G3 | results-v1 frozen | PENDING (`P5-T02` DONE as `R-009`; `P5-T03` configs frozen in `ADR-019`; `P5-T04`/`P5-T05` 3-seed runs next) |

## 5. Artefact snapshot

| Artefact | State |
| :--- | :--- |
| Dataset `data/raw/Harvard-FairVLMed/` | ✅ 10,000 npz (7000/1000/2000) + CSVs (`R-000`) |
| Paired manifest v1 `data/processed/fairvlmed_paired_en_bn.csv` | ✅ **R-006** (`10,000` rows, `0` empty BN, `93.4%` LaBSE ≥ 0.80, `99.61%` numbers, `SHA-256: 2448d0f9...`) + `docs/reports/stage1_qc.md` + `figures/tokenization_tax.png` |
| Stage 2 Full Audit (`P1`–`P4`, 4 backbones) | ✅ **R-005 + R-008** + `docs/reports/stage2_audit.md` + 4 CSVs (`docs/results/stage2_*.csv`) + 3 figures (`stage2_p1_p2_audit.png`, `stage2_p1_to_p4_protocols.png`, `stage2_flip_heatmap.png`) |
| Stage 3 FairCLIP-repro (`R-003`) & Calibration (`R-007`) | ✅ 3-seed FairCLIP-repro (`R-003`) + 4 calibration LoRA runs (`R-007`, `figures/stage3_p5t01_comparison.png`) |
| Stage 3 Validation-Only λ Grid (`P5-T02`) | ✅ **R-009** (9 `--no-test` runs, `docs/results/p5t02_lambda_grid.csv`, `figures/p5t02_lambda_grid.png`) + frozen `configs/final/*.yaml` (`ADR-019`) |
| Registered results | `R-000`, `R-001`, `R-002`, `R-003`, `R-004`, `R-005`, `R-006`, `R-007`, `R-008`, `R-009` |

## 6. Known issues

- Gate `G1` formal 2-rater human evaluation (`P3-T06`/`P3-T07`) remains pending before final thesis freeze (`G3`); manifest v1 progression is transparently documented in `ADR-017` and `ADR-018`.
- `M-CLIP XLM-R` uses `13.9 GB` VRAM at `batch_size=32` on T4 (fits cleanly with `0` OOMs); for larger ranks (`r=16, 32` in `P6-T02`), use `batch_size=16, grad_accum=4`.

## 7. Environment snapshot

- Local: Windows + PowerShell 5.1, `.venv/` (Python 3.11.15 + CPU PyTorch 2.16.0 + editable `fair-bangla-vlm` + `pytest` + `kaggle==2.2.5`). **43/43 unit tests passing**.
- Remote GPU #1 (Google Colab): `colab.exe` v0.8.1, Tesla T4; **0 active sessions running**.
- Remote GPU #2 (Kaggle): `nafishossainmomen`, `T4 × 2` (`~17.8 / 30.00 hrs/week` remaining, resets Sat 2026-12-26 00:00 UTC; **0 active kernels running**).
- Branch `main`, 20 local commits (HEAD `82c8716`); `R-009` + `configs/final/*.yaml` + `ADR-019` ready to commit locally.
