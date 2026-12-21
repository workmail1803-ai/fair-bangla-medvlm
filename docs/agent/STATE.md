# STATE.md: Current Snapshot

> **Read this first. Update it last.** Rewrite the snapshot sections every session (do not append). History goes in [SESSION_LOG.md](SESSION_LOG.md).
> If this file disagrees with `python scripts/thesis_status.py`, the filesystem wins. Fix this file.

**Last updated:** 2026-12-21 13:45 (+06) · **by session:** S-005 · **git HEAD at update:** `ea3a73a` (S-005 `R-004` registration and state docs ready to commit locally)

---

## 1. Where we are

- **Phase:** **Phase 1 DONE & Gate G-P1 PASSED** (`17/17` P1 tasks `DONE`, `39/39` unit tests passing). **Phase 2 DONE (`4/4` tasks `DONE`: `P2-T01`–`P2-T04`)** — `G0_supervisor_report.pdf` + `bangla_simple_guide.pdf` ready for supervisor review (`ADR-015`). **Phase 3 (`P3-T02`) pilot DONE on Kaggle GPU (`R-004`)** — moved to `REVIEW` awaiting 30-note human inspection + H5 medical glossary sign-off before launching full 10,000-note translation (`P3-T03`).
- **Active task:** none. All autonomous pre-gate work (including `P3-T02` 500-note pilot translation + bug fixes + re-run `pilot_500_v2`) is finished and registered (`R-000`–`R-004`). Waiting on supervisor meeting (`H1` / `ADR-015`), medical glossary check (`H5` / `P3-T01`), and 30-note pilot inspection (`P3-T02`).
- **One-line status:** Cleaned 500-note stratified Bangla + BN-CM pilot (`R-004`, Kaggle T4 `6.4 min`, `0.106 GPU-hrs`, `git_dirty: false`) achieved **0% sentinel leaks**, **100% number preservation**, **5.2% negation mismatch** (down 5.3× from v1), **0.871 LaBSE cosine**, and measured a real **6.86× CLIP-BPE Tokenization Tax** (CLIP retains only **38.9%** of Bangla notes vs **89.6%** for XLM-R).

## 2. Next up (in order; dependencies are satisfied or awaiting human sign-off)

0. **Housekeeping (needs user approval):** commit S-005 documentation updates (`RESULTS_REGISTRY.md`, `TASKS.md`, `STATE.md`, `SESSION_LOG.md`) locally (do not push unless asked).
1. **Supervisor meeting (`H1` + `ADR-015`):** present `docs/reports/G0_supervisor_report.pdf` + `R-004` Tokenization Tax (`6.86×`) + `THESIS_MASTER_PLAN.md` to Dr. Md. Ashraful Alam → approve `ADR-015` (Gate **G0 = PASSED**) and freeze `ADR-003` (`P0-T04` = DONE).
2. **H5 (`P3-T01` medical glossary review) + `P3-T02` 30-note inspection:** medically trained Bangla speaker checks `data/glossary/glaucoma_en_bn.json` (112 terms) + inspects 30 notes from `outputs/stage1/pilot_500_v2/human_review_sample.csv` & `bn_cm_examples.md` → go/no-go decision unlocks **`P3-T03`** (full 10,000-note translation on Kaggle `T4 × 2`, estimated ~`1.1`–`2.1` hrs!).
3. **H4 (`P3-T06`):** recruit 2 bilingual raters (≥1 MBBS student / optometrist) using `docs/reports/human_review_guideline.md`.
4. **H6 (`P8-T01`):** obtain the official Brac University CSE thesis LaTeX template into `thesis/`.

## 3. Waiting on human 🧑

| # | What | Task | Needed by |
| :--- | :--- | :--- | :--- |
| H1 | Team + supervisor review `G0_supervisor_report.pdf`, `R-004`, and `THESIS_MASTER_PLAN.md`; **approve `ADR-015` (Gate G0) and freeze `ADR-003`** | P0-T04 / G0 | now (W1–W2) |
| H2 | *(Resolved)* Kaggle Free GPU (`29.74 / 30.00 hrs/week` remaining on `T4 × 2`, verified live end-to-end) + Colab T4 verified | — | — |
| H4 | **Start recruiting 2 bilingual raters (≥1 MBBS student / optometrist) now.** Guideline drafted at `docs/reports/human_review_guideline.md` | P3-T06 | W4 |
| H5 | **Medically trained reviewer checks the 112-term glossary** (`data/glossary/glaucoma_en_bn.json`) **+ 30 pilot notes** (`outputs/stage1/pilot_500_v2/`) | P3-T01 / P3-T02 | before P3-T03 (W2–W3) |
| H6 | Get the official Brac CSE thesis LaTeX template | P8-T01 | W8 |
| H7 | Email the Harvard lab about sharing translated notes | P9-T03 | W5 |

## 4. Gates

| Gate | Criterion (short) | Status |
| :--- | :--- | :--- |
| G-P1 | P1 done, tests green, smoke re-passes | **PASSED** (39 tests + T4 Stage 1/2/3 smoke green + `ADR-014` H3 prompt sign-off) |
| G0 | FairCLIP reproduction within ±2 AUC / ES-AUC | REVIEW (`R-003`: Race ES-AUC `+0.79 pp` green; Test AUC `−2.02 pp`, 0.02 pp borderline — see `ADR-015` & `G0_supervisor_report.pdf`; awaiting H1/supervisor sign-off) |
| G1 | κ ≥ 0.60, critical errors < 5%, manifest v2 frozen | PENDING (`P3-T02` 500-note pilot `R-004` complete; awaiting H5 + 30-note inspection before `P3-T03`) |
| G2 | Stage 2 report, RQ2 verdicts | PENDING |
| G3 | results-v1 frozen | PENDING |

## 5. Artefact snapshot

| Artefact | State |
| :--- | :--- |
| Dataset `data/raw/Harvard-FairVLMed/` | ✅ 10,000 npz (7000/1000/2000) + CSVs (SHA-256 in RESULTS_REGISTRY R-000) |
| Expanded glossary `data/glossary/glaucoma_en_bn.json` | 🟡 112 terms + `term_frequencies.csv` (`P3-T01` in `REVIEW`, awaiting H5) |
| Prompt ensembles `configs/prompts.yaml` | ✅ 6 paired EN/BN/BN-CM templates + `en_fairclip` (`P1-T02` DONE, frozen by `ADR-014`) |
| Stage 1 500-note pilot `outputs/stage1/pilot_500_v2/` | ✅ **R-004 registered** (500 stratified EN/BN/BN-CM/BT-EN notes, `0%` sentinel leaks, `100%` numbers, `6.86×` CLIP tax; `P3-T02` in `REVIEW` awaiting 30-note inspection) |
| Full paired manifest `data/processed/fairvlmed_paired_en_bn.csv` | ❌ not created yet (`P3-T03`, after H5 + P3-T02 sign-off) |
| Stage 2 real baseline `outputs/stage2/clip_vit_b16_p1_image_prompt_en_fairclip_seed42/` | ✅ **R-002 registered** (off-the-shelf CLIP B/16 EN P1, real 2,000 test patients, Tesla T4) |
| Stage 3 FairCLIP reproduction `outputs/stage3/fairclip_repro_hf_clip_race_en_seed{42,123,2026}/` | ✅ **R-003 registered** (3 seeds, `git_dirty: false`, `1.4764` T4 GPU-hrs) + `G0_supervisor_report.pdf` + `bangla_simple_guide.pdf` |
| Smoke runs `outputs/_smoke/stage{1,2,3}/` | ✅ Isolated under `outputs/_smoke/` with `run_meta.json` (never report) |
| Registered results | `R-000` (descriptive), `R-001` (external FairCLIP Table 3), `R-002` (off-the-shelf CLIP), `R-003` (3-seed FairCLIP-repro), `R-004` (500-note pilot QC & Tokenization Tax) |

## 6. Known issues

- Gate `G0` (`R-003`): Race ES-AUC (`66.29%`, `+0.79 pp`), Gender ES-AUC (`64.94%`), and Ethnicity ES-AUC excl. unknown (`64.12%`) match or beat published FairCLIP Table 3 (`R-001`), while 3-seed mean test AUC (`68.22 ± 3.90%`) is `−2.02 pp` due to refusing FairCLIP's test-set checkpoint peeking (`ADR-005`). Documented in `ADR-015` & `G0_supervisor_report.pdf`.
- Pilot `R-004` minor note: `back_translation_flag_rate` is `62.6%` primarily because the `min_glossary_score: 0.75` rule is strict against natural Bangla paraphrases; core clinical safety metrics are strong (`0%` sentinel leaks, `100%` number preservation, `5.2%` negation mismatch, `4.4%` laterality mismatch, `0.871` LaBSE cosine).

## 7. Environment snapshot

- Local: Windows + PowerShell 5.1, local `.venv/` (Python 3.11.15 + CPU PyTorch 2.16.0 + editable `fair-bangla-vlm` + `pytest` + `sacrebleu` + `kaggle==2.2.5`). `.venv\Scripts\pytest.exe -q` (**39 passed**). MiKTeX (`pdflatex`/`xelatex`) + Chrome headless + `Kalpurush` Bengali font verified.
- Remote GPU #1 (Google Colab): `colab.exe` v0.8.1 authenticated, Tesla T4 verified (`0.492 GPU-hrs/seed` full-FT); **0 active sessions running**.
- Remote GPU #2 (Kaggle): `kaggle==2.2.5` authenticated (`nafishossainmomen`), **verified live end-to-end on `T4 × 2`** (`0.106 GPU-hrs` / 500 Stage 1 notes; **`29.74 / 30.00 hrs/week`** free GPU quota remaining, resets Sat 2026-12-26 00:00 UTC); private launcher `scripts/kaggle_launch.ps1` uses `/tmp/thesis` + `/tmp/Harvard-FairVLMed` for 2-second pulls and strict CC BY-NC-ND 4.0 compliance.
- Branch `main`, 10 local commits (HEAD `ea3a73a`); S-005 tracking docs uncommitted awaiting user commit confirmation.
