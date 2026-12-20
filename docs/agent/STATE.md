# STATE.md: Current Snapshot

> **Read this first. Update it last.** Rewrite the snapshot sections every session (do not append). History goes in [SESSION_LOG.md](SESSION_LOG.md).
> If this file disagrees with `python scripts/thesis_status.py`, the filesystem wins. Fix this file.

**Last updated:** 2026-12-20 16:15 (+06) · **by session:** S-003 · **git HEAD at update:** `646a9d2` (S-002 + S-003 changes not yet committed; awaiting user commit confirmation)

---

## 1. Where we are

- **Phase:** **Phase 1 Pre-flight fixes are technically complete** (`15/17` P1 tasks `DONE`; `P1-T02` and `P1-T15` in `REVIEW` awaiting native Bangla speaker check H3 before marking Gate `G-P1` `PASSED`). **Phase 2 started:** `P2-T01` (`ADR-005`, `R-001`) and `P2-T02` (**first real experimental result `R-002`**) are `DONE`.
- **Active task:** none. All autonomous pre-gate AI work is finished; the next step requires brief human sign-offs (H1, H3, H5) or user approval to commit and begin `P2-T03` / `P3-T02`.
- **One-line status:** all 37 unit tests pass locally, all Stage 1/2/3 smoke tests passed on Colab Tesla T4, and our **first real experimental result (`R-002`)** is registered (off-the-shelf zero-shot CLIP ViT-B/16 achieves `50.90%` AUC and `46.94%` race ES-AUC on the real 2,000-patient test set under Protocol P1).

## 2. Next up (in order; dependencies are satisfied or awaiting human sign-off)

0. **Housekeeping (needs user approval):** commit uncommitted S-002 + S-003 work cleanly to local git (do not push unless asked).
1. **H3 (`P1-T02` sign-off) → pass Gate `G-P1` (`P1-T15`):** native Bangla speaker reviews `configs/prompts.yaml` (6 EN/BN/BN-CM template pairs) and signs off in an ADR → marks `P1-T02` and `P1-T15` `DONE` and **G-P1 = PASSED**.
2. **H5 (`P3-T01` sign-off):** medically trained Bangla reviewer checks the 112-term glossary (`data/glossary/glaucoma_en_bn.json` + `data/glossary/term_frequencies.csv`) → unblocks **P3-T02** (500-note pilot translation on Colab T4).
3. **P2-T03 (after G-P1):** FairCLIP-repro 3-seed training on Colab T4 (`configs/baselines/fairclip_repro.yaml`) → Gate **G0** (±2.0 AUC / ES-AUC vs `R-001`).
4. **H1 (`P0-T04` / ADR-003 approval):** team + supervisor approve `docs/THESIS_MASTER_PLAN.md` and freeze ADR-003 before Stage 3 tuning (`P5-T02`).

## 3. Waiting on human 🧑

| # | What | Task | Needed by |
| :--- | :--- | :--- | :--- |
| H1 | Team + supervisor review the master plan; **approve RQs, hypotheses, primary endpoints (ADR-003)** | P0-T04 | before P5-T02 (ideally W1) |
| H2 | Decide Colab Pro vs CVIS lab GPU for full multi-seed runs *(Colab CLI sign-in & free T4 14.56 GB GPU verified working in S-003)* | — | before P2-T03 / P5 (W2) |
| H3 | **Native Bangla speaker on the team checks prompt equivalence in `configs/prompts.yaml`** (blocks Gate `G-P1`) | P1-T02 | now (W1) |
| H4 | **Start recruiting 2 bilingual raters (≥1 MBBS student / optometrist) now.** Guideline drafted at `docs/reports/human_review_guideline.md` | P3-T06 | W4 |
| H5 | **Medically trained reviewer checks the 112-term expanded glossary** (`data/glossary/glaucoma_en_bn.json`) | P3-T01 | before P3-T02 (W2) |
| H6 | Get the official Brac CSE thesis LaTeX template | P8-T01 | W8 |
| H7 | Email the Harvard lab about sharing translated notes | P9-T03 | W5 |

## 4. Gates

| Gate | Criterion (short) | Status |
| :--- | :--- | :--- |
| G-P1 | P1 done, tests green, smoke re-passes | PENDING (37 tests + T4 Stage 1/2/3 smoke green; awaiting H3 on `P1-T02`) |
| G0 | FairCLIP reproduction within ±2 AUC / ES-AUC | PENDING (`P2-T01` + `P2-T02` done; `P2-T03` queued after G-P1) |
| G1 | κ ≥ 0.60, critical errors < 5%, manifest v2 frozen | PENDING |
| G2 | Stage 2 report, RQ2 verdicts | PENDING |
| G3 | results-v1 frozen | PENDING |

## 5. Artefact snapshot

| Artefact | State |
| :--- | :--- |
| Dataset `data/raw/Harvard-FairVLMed/` | ✅ 10,000 npz (7000/1000/2000) + CSVs (SHA-256 in RESULTS_REGISTRY R-000) |
| Expanded glossary `data/glossary/glaucoma_en_bn.json` | 🟡 112 terms + `term_frequencies.csv` (`P3-T01` in `REVIEW`, awaiting H5) |
| Prompt ensembles `configs/prompts.yaml` | 🟡 6 paired EN/BN/BN-CM templates + `en_fairclip` (`P1-T02` in `REVIEW`, awaiting H3) |
| Human review guideline `docs/reports/human_review_guideline.md` | ✅ MQM-lite annotation guideline drafted (`P3-T06` first DoD box done) |
| Paired manifest `data/processed/fairvlmed_paired_en_bn.csv` | ❌ not created yet (`P3-T03`, after `P3-T01` + `P3-T02`) |
| Stage 2 real baseline `outputs/stage2/clip_vit_b16_p1_image_prompt_en_fairclip_seed42/` | ✅ **R-002 registered** (off-the-shelf CLIP B/16 EN P1, real 2,000 test patients, Tesla T4) |
| Smoke runs `outputs/_smoke/stage{1,2,3}/` | ✅ Isolated under `outputs/_smoke/` with `run_meta.json` (never report) |
| Registered results | `R-000` (descriptive), `R-001` (external FairCLIP Table 3), `R-002` (first real run) |

## 6. Known issues

- All 7 code-audit issues from S-002 (`P1-T01`, `P1-T03`–`P1-T14`, `P1-T16`, `P1-T17`) are **resolved and verified by 37 unit tests + Colab Tesla T4 smoke runs**.
- Minor provenance note on `R-002`: `outputs/stage2/clip_vit_b16_p1_image_prompt_en_fairclip_seed42/run_meta.json` recorded `git_commit: null` due to a Windows PowerShell UTF-8 BOM quirk in `.git_provenance.json` (fixed immediately after in S-003 and verified populated in `outputs/_smoke/stage1/translation_smoke/run_meta.json`).

## 7. Environment snapshot

- Local: Windows + PowerShell 5.1, local `.venv/` (Python 3.11.15 + CPU PyTorch 2.16.0 + editable `fair-bangla-vlm` + `pytest` + `sacrebleu`). Run `.venv\Scripts\pytest.exe -q` (37 passed).
- Remote GPU: Google Colab CLI (`colab.exe` v0.8.1) authenticated (`oauth2` cached in Windows Credential Manager), Tesla T4 (14.56 GB VRAM, PyTorch 2.14.1+cu130) verified working; **0 active sessions running**.
- Branch `main`, 1 commit (`646a9d2`). S-002 and S-003 files are uncommitted on disk awaiting user confirmation.
