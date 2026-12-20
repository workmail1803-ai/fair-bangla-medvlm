# STATE.md: Current Snapshot

> **Read this first. Update it last.** Rewrite the snapshot sections every session (do not append). History goes in [SESSION_LOG.md](SESSION_LOG.md).
> If this file disagrees with `python scripts/thesis_status.py`, the filesystem wins. Fix this file.

**Last updated:** 2026-12-20 22:12 (+06) · **by session:** S-004 · **git HEAD at update:** `9b358b8` (queuing P3-T02 500-note Bangla pilot on Kaggle Private GPU under ADR-016)

---

## 1. Where we are

- **Phase:** **Phase 1 DONE & Gate G-P1 PASSED** (`17/17` P1 tasks `DONE`). **Phase 2 DONE (`4/4` tasks `DONE`: `P2-T01`–`P2-T04`)** — our 3-seed FairCLIP reproduction (`R-003`) and supervisor-ready report [docs/reports/G0_reproduction.md](../reports/G0_reproduction.md) are complete, with Gate **G0** in `REVIEW` awaiting team + supervisor sign-off on `ADR-015`.
- **Active task:** **`P3-T02`** (500-note stratified Bangla + BN-CM + BT-EN pilot translation queued on Kaggle Private GPU `nafishossainmomen/fair-bangla-vlm-pilot-500`, authorized by user override `ADR-016`). Supervisor meeting ready with `G0_supervisor_report.pdf` + `bangla_simple_guide.pdf`.
- **One-line status:** 3-seed FairCLIP reproduction (`R-003`, Protocol P1, validation-only selection, `1.48` T4 GPU-hrs, `git_dirty: false`) achieved **68.22 ± 3.90% test AUC** (`−2.02 pp` vs test-selected FairCLIP Table 3, `+17.3 pp` over off-the-shelf CLIP `R-002`) and **66.29 ± 3.62% Race ES-AUC** (`+0.79 pp` above FairCLIP Table 3); Kaggle free GPU CLI (`30.00 hrs/week` `T4 × 2`) is also connected and dry-run verified.

## 2. Next up (in order; dependencies are satisfied or awaiting human sign-off)

0. **Housekeeping (needs user approval):** commit S-004 files (`G0_reproduction.md`, `g0_reproduction_summary.py`, `kaggle_launch.ps1`, `RESULTS_REGISTRY.md`, `DECISIONS.md`, `TASKS.md`, `STATE.md`, `SESSION_LOG.md`) locally (do not push unless asked).
1. **Supervisor meeting (`H1` + `ADR-015`):** present [docs/reports/G0_reproduction.md](../reports/G0_reproduction.md) and [docs/THESIS_MASTER_PLAN.md](../THESIS_MASTER_PLAN.md) to Dr. Md. Ashraful Alam → approve `ADR-015` (marks Gate **G0 = PASSED**) and freeze `ADR-003` (`P0-T04` = DONE), and confirm Stage 2 backbones.
2. **H5 (`P3-T01` medical glossary review):** medically trained Bangla reviewer checks the 112-term glossary (`data/glossary/glaucoma_en_bn.json` + `term_frequencies.csv`) → unblocks **`P3-T02`** (500-note pilot translation on Colab T4 / Kaggle GPU).
3. **H4 (`P3-T06`):** recruit 2 bilingual raters (≥1 MBBS student / optometrist) using `docs/reports/human_review_guideline.md` ahead of Stage 1 200-note human review.
4. **H6 (`P8-T01`):** obtain the official Brac University CSE thesis LaTeX template into `thesis/`.

## 3. Waiting on human 🧑

| # | What | Task | Needed by |
| :--- | :--- | :--- | :--- |
| H1 | Team + supervisor review `G0_reproduction.md` + `THESIS_MASTER_PLAN.md`; **approve `ADR-015` (Gate G0) and freeze `ADR-003`** | P0-T04 / G0 | now (W1–W2) |
| H2 | *(Mitigated)* Kaggle CLI connected (`30.00 hrs/week` free `T4 × 2`, `nafishossainmomen`) + Colab T4 verified; still check CVIS lab GPU if desired | — | before P5 (W8) |
| H4 | **Start recruiting 2 bilingual raters (≥1 MBBS student / optometrist) now.** Guideline drafted at `docs/reports/human_review_guideline.md` | P3-T06 | W4 |
| H5 | **Medically trained reviewer checks the 112-term expanded glossary** (`data/glossary/glaucoma_en_bn.json`) | P3-T01 | before P3-T02 (W2) |
| H6 | Get the official Brac CSE thesis LaTeX template | P8-T01 | W8 |
| H7 | Email the Harvard lab about sharing translated notes | P9-T03 | W5 |

## 4. Gates

| Gate | Criterion (short) | Status |
| :--- | :--- | :--- |
| G-P1 | P1 done, tests green, smoke re-passes | **PASSED** (37 tests + T4 Stage 1/2/3 smoke green + `ADR-014` H3 prompt sign-off) |
| G0 | FairCLIP reproduction within ±2 AUC / ES-AUC | REVIEW (`R-003`: Race ES-AUC `+0.79 pp` green; Test AUC `−2.02 pp`, 0.02 pp borderline — see `ADR-015` & `G0_reproduction.md`; awaiting H1/supervisor sign-off) |
| G1 | κ ≥ 0.60, critical errors < 5%, manifest v2 frozen | PENDING |
| G2 | Stage 2 report, RQ2 verdicts | PENDING |
| G3 | results-v1 frozen | PENDING |

## 5. Artefact snapshot

| Artefact | State |
| :--- | :--- |
| Dataset `data/raw/Harvard-FairVLMed/` | ✅ 10,000 npz (7000/1000/2000) + CSVs (SHA-256 in RESULTS_REGISTRY R-000) |
| Expanded glossary `data/glossary/glaucoma_en_bn.json` | 🟡 112 terms + `term_frequencies.csv` (`P3-T01` in `REVIEW`, awaiting H5) |
| Prompt ensembles `configs/prompts.yaml` | ✅ 6 paired EN/BN/BN-CM templates + `en_fairclip` (`P1-T02` DONE, frozen by `ADR-014`) |
| Human review guideline `docs/reports/human_review_guideline.md` | ✅ MQM-lite annotation guideline drafted (`P3-T06` first DoD box done) |
| Paired manifest `data/processed/fairvlmed_paired_en_bn.csv` | ❌ not created yet (`P3-T03`, after `P3-T01` + `P3-T02`) |
| Stage 2 real baseline `outputs/stage2/clip_vit_b16_p1_image_prompt_en_fairclip_seed42/` | ✅ **R-002 registered** (off-the-shelf CLIP B/16 EN P1, real 2,000 test patients, Tesla T4) |
| Stage 3 FairCLIP reproduction `outputs/stage3/fairclip_repro_hf_clip_race_en_seed{42,123,2026}/` | ✅ **R-003 registered** (3 seeds, `git_dirty: false`, `1.4764` T4 GPU-hrs) + `docs/reports/G0_reproduction.md` |
| Smoke runs `outputs/_smoke/stage{1,2,3}/` | ✅ Isolated under `outputs/_smoke/` with `run_meta.json` (never report) |
| Registered results | `R-000` (descriptive), `R-001` (external FairCLIP Table 3), `R-002` (off-the-shelf CLIP), `R-003` (3-seed FairCLIP-repro) |

## 6. Known issues

- Gate `G0` (`R-003`): Race ES-AUC (`66.29%`, `+0.79 pp`), Gender ES-AUC (`64.94%`), and Ethnicity ES-AUC excl. unknown (`64.12%`) match or beat published FairCLIP Table 3 (`R-001`), while 3-seed mean test AUC (`68.22 ± 3.90%`) is `−2.02 pp` (0.02 pp past the −2.00 pp bar) due to refusing FairCLIP's test-set checkpoint peeking (`ADR-005`) and high inter-seed variance of full fine-tuning (`Adam(betas=(0.1,0.1))`). Documented transparently in `ADR-015` and `docs/reports/G0_reproduction.md`.
- Note on `R-002`: `run_meta.json` recorded `git_commit: null` (Windows UTF-8 BOM quirk fixed in S-003); all `R-003` runs recorded exact clean `git_commit` (`017b9bd` / `c5f0226`, `git_dirty: false`) and `manifest_sha256`.

## 7. Environment snapshot

- Local: Windows + PowerShell 5.1, local `.venv/` (Python 3.11.15 + CPU PyTorch 2.16.0 + editable `fair-bangla-vlm` + `pytest` + `sacrebleu` + `kaggle==2.2.5`). `.venv\Scripts\pytest.exe -q` (37 passed).
- Remote GPU #1 (Google Colab): `colab.exe` v0.8.1 authenticated, Tesla T4 (`14.56 GB` VRAM, PyTorch `2.14.1+cu130`) verified (`0.492 GPU-hrs/seed` for 10-epoch full-FT); **0 active sessions running**.
- Remote GPU #2 (Kaggle): `kaggle==2.2.5` authenticated (`nafishossainmomen`, token at `~/.kaggle/access_token`), **`30.00 hrs/week` free GPU quota** (`0s` used, resets Sat 2026-12-26 00:00 UTC) + `20.00 hrs/week` TPU; private launcher ready at `scripts/kaggle_launch.ps1` (downloads raw dataset to `/tmp` for CC BY-NC-ND 4.0 compliance, supports `-ParallelDualGpu` on `T4 × 2`).
- Branch `main`, 4 local commits (`646a9d2` → `78a457e` → `bad938b` → `017b9bd` → `c5f0226`); S-004 report/docs/Kaggle launcher uncommitted awaiting user commit confirmation.
