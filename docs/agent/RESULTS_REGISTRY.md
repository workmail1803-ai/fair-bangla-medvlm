# RESULTS_REGISTRY.md: The Only Source of Numbers

> **Rule:** any number in the thesis, slides, paper, or README must cite an entry here (`R-xxx`). No entry = not reportable.
> **Append only.** If an entry is found to be wrong, add a new entry and mark the old one `RETRACTED (see R-yyy)`. Never silently edit.
> **Never register** smoke-test or synthetic outputs, or numbers from runs without `run_meta.json` (after P1-T09).

Entry types: `DESCRIPTIVE` (data statistics) · `EXTERNAL` (published numbers from others, with a citation) · `EXPERIMENT` (our run) · `HUMAN-EVAL` (ratings).

Template:
```
### R-XXX · <short title> · <TYPE>
- Date: YYYY-MM-DD · Task: Px-Tyy · Session: S-xxx
- Provenance: run dir `<path>` (or Drive path) · git `<hash>` (+dirty?) · config `<file>` · seed `<n>` · protocol `<P1..P4>` · split `<val|test>` · manifest SHA-256 `<hash>`
- Values: <table or bullet list, with 95% CIs where applicable>
- Notes: <caveats, † groups>
```

---

### R-000 · Harvard-FairVLMed descriptive statistics and label-leakage analysis · DESCRIPTIVE
- Date: 2026-12-20 · Task: P0-T03 · Session: S-002
- Provenance: `scripts/analysis/dataset_stats.py` (stdlib) on `data/raw/Harvard-FairVLMed/data_summary.csv` (SHA-256 `D3E32B972C3EAE1F3D58C3CC3CAEC00DC91C83B394C0F127E1032D531E226845`); notes file `gpt-4_summarized_notes.csv` (SHA-256 `82AF81B7923431A92E458FE20A9F048AE419CBBD873D71F7D191F10B1660C6FC`); git `646a9d2`.
- Values:

| Statistic | Value |
| :--- | :--- |
| N / split | 10,000 = 7,000 train / 1,000 val / 2,000 test |
| Glaucoma prevalence | 5,048 / 10,000 = 50.5% |
| Race (all) | White 7,690 · Black 1,491 · Asian 819 |
| Gender | Female 5,631 · Male 4,369 |
| Ethnicity | Non-Hispanic 9,062 · Unknown 540 · Hispanic 398 |
| Language | English 9,250 · Unknown 498 · Spanish 176 · Other 76 |
| Prevalence by race | Black 64.9% · White 47.9% · Asian 48.7% |
| Prevalence by gender | Female 49.7% · Male 51.5% |
| Prevalence by language | English 48.9% · Spanish 68.2% · Other 53.9% · Unknown 73.3% |
| Test race | White 1,537 · Black 305 · Asian 158 |
| Test ethnicity | Non-Hispanic 1,816 · Unknown 108 · Hispanic 76 |
| Test language | English 1,868 · Unknown 90 · Spanish 31 † · Other 11 † |
| Age | mean 61.4, SD 16.2 |
| Raw note length (words) | mean 146.6 · median 148 · p95 271 |
| GPT-4 summary length (words) | mean 31.9 · median 30 · p95 53 |
| Summaries mentioning "glaucom" | 98.8% of positives · 99.2% of negatives |
| Summaries with negation phrases* | **15.2% of positives · 31.7% of negatives** |
| Raw notes with placeholders | DATE_TIME 8,792 · PERSON 7,669 · LOCATION 3,590 |

- Notes: *regex `no (evidence of|signs of|history of)? glaucoma|not glaucoma|non-glaucom|without glaucoma|no glaucoma|glaucoma suspect|ruled out`. This is a heuristic, but it is enough to show that the notes carry label signal (motivates ADR-004). The 15.2% of positives with negation phrasing also hints at note–label inconsistency, to be discussed as a dataset property. † = too small for claims (ADR-010).

---

### R-001 · FairCLIP CVPR 2024 published Table 3 targets (CLIP & FairCLIP ViT-B/16, EN) · EXTERNAL
- Date: 2026-12-20 · Task: P2-T01 · Session: S-003
- Provenance: Luo et al., *"FairCLIP: Harnessing Fairness in Vision-Language Learning"*, CVPR 2024, Table 3 (p. 12295), verified directly from CVF OpenAccess PDF (`https://openaccess.thecvf.com/content/CVPR2024/papers/Luo_FairCLIP_Harnessing_Fairness_in_Vision-Language_Learning_CVPR_2024_paper.pdf`). Mean ± SD over 3 random seeds; both CLIP and FairCLIP are fine-tuned on Harvard-FairVLMed image + GPT-4 English clinical note pairs without labels, then evaluated zero-shot with `'A photo of non-glaucoma'` / `'A photo of glaucoma'` (Protocol P1).
- Values (percentages, ViT-B/16):

| Attribute | Model | DPD ↓ | DEOdds ↓ | AUC ↑ | ES-AUC ↑ | Group-wise AUC ↑ |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **Race** | CLIP (ViT-B/16) | 15.35 ± 6.50 | 15.11 ± 5.01 | 67.84 ± 0.90 | 61.67 ± 0.63 | Asian 73.11 ± 2.74 · Black 70.78 ± 1.84 · White 66.02 ± 0.60 |
| **Race** | FairCLIP (ViT-B/16) | 6.07 ± 2.44 | 10.50 ± 2.73 | 70.24 ± 1.26 | 65.50 ± 2.60 | Asian 74.83 ± 0.46 · Black 71.39 ± 0.66 · White 69.17 ± 2.10 |
| **Gender** | CLIP (ViT-B/16) | 4.34 ± 0.66 | 9.95 ± 0.64 | 67.84 ± 0.90 | 63.21 ± 0.83 | Female 64.62 ± 0.83 · Male 71.96 ± 1.22 |
| **Gender** | FairCLIP (ViT-B/16) | 0.84 ± 0.25 | 2.97 ± 2.07 | 69.76 ± 2.49 | 65.39 ± 2.39 | Female 66.81 ± 2.50 · Male 73.50 ± 2.41 |
| **Ethnicity** | CLIP (ViT-B/16) | 8.86 ± 5.95 | 15.33 ± 5.18 | 67.84 ± 0.90 | 63.09 ± 0.26 | Non-Hispanic 68.08 ± 0.97 · Hispanic 60.56 ± 0.30 |
| **Ethnicity** | FairCLIP (ViT-B/16) | 9.12 ± 3.25 | 14.30 ± 7.20 | 69.30 ± 1.87 | 63.33 ± 0.25 | Non-Hispanic 69.62 ± 2.02 · Hispanic 60.19 ± 1.18 |
| **Language** | CLIP (ViT-B/16) | 11.11 ± 2.42 | 16.97 ± 2.73 | 67.84 ± 0.90 | 60.19 ± 3.47 | English 67.88 ± 1.15 · Spanish 61.93 ± 4.57 † · Others 61.89 ± 2.90 † |
| **Language** | FairCLIP (ViT-B/16) | 7.34 ± 4.63 | 17.15 ± 11.13 | 70.08 ± 1.14 | 62.31 ± 0.96 | English 70.22 ± 1.27 · Spanish 68.47 ± 5.49 † · Others 63.47 ± 2.13 † |

- Notes: Official code (`finetune_FairCLIP.py`) selected checkpoints by test AUC and omitted `Unknown (-1)` groups; see ADR-005 for full discrepancy audit. Language subgroups Spanish (n=31 in test) and Others (n=11 in test) are marked † per ADR-010. Table 2 linear-probing reference (ViT-L/14) is also in the PDF (p. 12294) if needed for P2 control comparison.

---

### R-002 · First real number: off-the-shelf zero-shot CLIP ViT-B/16 (EN, Protocol P1) · EXPERIMENT
- Date: 2026-12-20 · Task: P2-T02 · Session: S-003
- Provenance: run dir `outputs/stage2/clip_vit_b16_p1_image_prompt_en_fairclip_seed42/` (with `run_meta.json`, `results.json`, `test_scores.csv`) · git `646a9d2+dirty` *(note: `run_meta.json` recorded `git_commit: null` due to a PowerShell UTF-8 BOM quirk in `.git_provenance.json`, fixed immediately after in S-003)* · config `configs/stage2_eval.yaml` (`en_fairclip` prompt: `'A photo of non-glaucoma'` / `'A photo of glaucoma'`) · seed `42` · protocol `p1_image_prompt` (`notes_used_at_test: false`) · split `test` (n=2,000, threshold `0.6607` selected on `validation` n=1,000 via Youden's J) · manifest SHA-256 `D3E32B972C3EAE1F3D58C3CC3CAEC00DC91C83B394C0F127E1032D531E226845` (`data_summary.csv`) · hardware `Tesla T4` (`47.11 s` = `0.0131 GPU-hrs`, peak VRAM `985.64 MB`).
- Values (percentages, EN `en_fairclip` prompt, real test set n=2,000):

| Attribute | AUC ↑ (95% CI) | ES-AUC ↑ | DPD ↓ | DEOdds ↓ | FNR ↓ | Missed / 1,000 screened | Group-wise AUC ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Overall** | **50.90** (48.10–53.53) | — | — | — | 81.82 | 418.5 | — |
| **Race** | 50.90 | **46.94** | 11.39 | 11.38 | 81.82 | 418.5 | Asian 46.79 · Black 54.31 · White 49.98 |
| **Gender** | 50.90 | **50.85** | 4.46 | 5.03 | 81.82 | 418.5 | Female 50.98 · Male 50.87 |
| **Ethnicity** | 50.90 | **44.51** | 3.36 | 4.83 | 81.82 | 418.5 | Non-Hispanic 51.29 · Hispanic 39.38 † · Unknown 53.34 |
| **Language** | 50.90 | **36.78** | 20.62 | 49.53 | 81.82 | 418.5 | English 50.17 · Spanish 52.53 † · Other 83.33 † · Unknown 54.51 |

- Notes: Off-the-shelf natural-domain OpenAI CLIP ViT-B/16 performs near chance (`50.90%` AUC) on grayscale SLO fundus photographs without domain adaptation. By contrast, FairCLIP Table 3 (`R-001`, `67.84%` AUC) evaluates CLIP **after** 10 epochs of medical image–note contrastive fine-tuning on Harvard-FairVLMed (ADR-005). Groups with < 50 test positives (Hispanic pos=36, Spanish pos=22, Other pos=6) are marked `†` per ADR-010 (no claims made). Note: `results.json` also computed exploratory BN prompt scores from the draft `configs/prompts.yaml` (`51.74%`, also near chance); those are **not** registered here because `prompts.yaml` awaits native Bangla speaker sign-off (`P1-T02` / H3).

---

### R-003 · FairCLIP-repro 3-seed baseline (CLIP ViT-B/16, EN, Race OT, Protocol P1) · EXPERIMENT
- Date: 2026-12-20 · Task: P2-T03 · Session: S-004
- Provenance:
  - Run dirs: `outputs/stage3/fairclip_repro_hf_clip_race_en_seed{42,123,2026}/` (each with `run_meta.json`, `results.json`, `test_scores.csv`)
  - Git commits: seed 42 `017b9bd` (`git_dirty: false`); seeds 123 & 2026 `c5f0226` (`git_dirty: false`, launcher timeout-only change)
  - Config: `configs/baselines/fairclip_repro.yaml` (full fine-tuning `149,620,737` params, 10 epochs, `batch_size=32`, race-stratified sampler `min_per_group=4`, `Adam(lr=1e-5, betas=(0.1, 0.1), eps=1e-6, wd=6e-5)`, `lambda_ot=1e-4` on `race`, `en_fairclip` verbatim prompt `'A photo of non-glaucoma'` / `'A photo of glaucoma'`)
  - Seeds: `{42, 123, 2026}` · Protocol: `p1_image_prompt` (`notes_used_at_test: false`) · Selection: strictly validation-only (`mean_es_auc_attr_x_lang` across EN `{race, gender, ethnicity, language}`; best epochs `2`, `4`, `6`) · Split: held-out `test` (`n=2,000`, Youden-J threshold tuned on `validation` `n=1,000`)
  - Manifest SHA-256: `D3E32B972C3EAE1F3D58C3CC3CAEC00DC91C83B394C0F127E1032D531E226845` (`data_summary.csv`)
  - Hardware & compute: Google Colab `Tesla T4` (`14.56 GB` VRAM), peak allocated `2911.23 MB`, total **`1.4764` T4 GPU-hrs** (`0.4916` + `0.4943` + `0.4904`)
  - Aggregation script: `scripts/analysis/g0_reproduction_summary.py`
- Values — **3-seed Mean ± SD (percentages, EN `en_fairclip` prompt, real test n=2,000):**

| Attribute | AUC ↑ | ES-AUC ↑ (incl. Unknown) | ES-AUC ↑ (excl. Unknown, FairCLIP def.) | DPD ↓ (Youden / t=0.5 excl. unk) | DEOdds ↓ (Youden / t=0.5 excl. unk) | Group-wise AUC ↑ (3-seed Mean ± SD) |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Overall** | **68.22 ± 3.90** | — | — | FNR: **46.11 ± 6.07** | Missed/1,000: **235.8 ± 31.0** | — |
| **Race** | 68.22 ± 3.90 | **66.29 ± 3.62** | **66.29 ± 3.62** | 17.15 ± 3.46 / 11.04 | 17.32 ± 2.71 / 14.94 | Asian 69.12 ± 4.40 · Black 66.73 ± 4.24 · White 67.99 ± 4.24 |
| **Gender** | 68.22 ± 3.90 | **64.94 ± 3.44** | **64.94 ± 3.44** | 1.93 ± 1.32 / 0.92 | 5.34 ± 2.36 / 3.32 | Female 65.92 ± 3.66 · Male 70.95 ± 4.10 |
| **Ethnicity** | 68.22 ± 3.90 | **62.58 ± 4.93** | **64.12 ± 4.34** | 10.61 ± 4.01 / 5.86 | 14.61 ± 6.04 / 9.14 | Non-Hispanic 68.56 ± 3.84 · Hispanic 61.83 ± 5.77 † · Unknown 66.42 ± 6.56 |
| **Language** | 68.22 ± 3.90 | **56.53 ± 9.23** | **60.11 ± 8.90** | 24.61 ± 11.90 / 8.83 | 32.75 ± 8.04 / 19.30 | English 68.38 ± 3.90 · Spanish 60.94 ± 9.53 † · Other 75.56 ± 1.93 † · Unknown 60.83 ± 6.36 |

- Per-seed test results & paired statistical gain vs off-the-shelf CLIP (`R-002`):
  - **Seed 42** (best val ep `2`, val AUC `65.45%`): test AUC **`63.78%`** [95% CI `61.23–66.03%`], Race ES-AUC **`62.14%`**, Missed/1k `271.5`; vs `R-002`: $\Delta\text{AUC}=+12.87\text{ pp}$ [95% CI `+9.92, +15.68`], DeLong $z=8.44, p<10^{-6}$; $\Delta\text{Race ES-AUC}=+15.20\text{ pp}$ [95% CI `+7.15, +18.79`].
  - **Seed 123** (best val ep `4`, val AUC `70.24%`): test AUC **`69.78%`** [95% CI `67.55–72.04%`], Race ES-AUC **`67.91%`**, Missed/1k `215.0`; vs `R-002`: $\Delta\text{AUC}=+18.88\text{ pp}$ [95% CI `+16.03, +21.59`], DeLong $z=12.88, p<10^{-6}$; $\Delta\text{Race ES-AUC}=+20.97\text{ pp}$ [95% CI `+12.35, +24.97`].
  - **Seed 2026** (best val ep `6`, val AUC `70.70%`): test AUC **`71.09%`** [95% CI `68.85–73.38%`], Race ES-AUC **`68.81%`**, Missed/1k `221.0`; vs `R-002`: $\Delta\text{AUC}=+20.18\text{ pp}$ [95% CI `+17.01, +23.48`], DeLong $z=12.70, p<10^{-6}$; $\Delta\text{Race ES-AUC}=+21.87\text{ pp}$ [95% CI `+13.34, +26.48`].
- Notes: Compared to published FairCLIP Table 3 (`R-001`, Race: `70.24 ± 1.26%` AUC, `65.50 ± 2.60%` Race ES-AUC), `R-003` achieves **+0.79 pp** on Race ES-AUC (within ±2.00 pp) and **−2.02 pp** on overall AUC (0.02 pp outside the strict ±2.00 pp G0 bar), while outperforming published CLIP-FT (`R-001`, `67.84%` AUC / `61.67%` Race ES-AUC) by +0.38 pp AUC / +4.62 pp Race ES-AUC and Bakker et al. (arXiv 2025, `64.23%` AUC). Full G0 diagnosis recorded in `ADR-015` and `docs/reports/G0_reproduction.md`. Groups with < 50 test positives (Hispanic pos=36, Spanish pos=22, Other pos=6) are marked `†` per ADR-010.

---

### R-004 · Stage 1 500-note stratified pilot QC & real Tokenization Tax (`pilot_500_v2`) · EXPERIMENT
- Date: 2026-12-21 · Task: P3-T02 · Session: S-005
- Provenance:
  - Run dir: `outputs/stage1/pilot_500_v2/` (`fairvlmed_paired_en_bn.csv`, `results.json`, `token_length_report.json`, `bn_cm_examples.md`, `human_review_sample.csv`, `run_meta.json`)
  - Git commit: `ea3a73a` (`git_dirty: false`) · Config: `configs/stage1_translation.yaml` (112-term draft glossary `data/glossary/glaucoma_en_bn.json`, authorized by `ADR-016`) · Seed: `42`
  - Sample: `n = 500` real Harvard-FairVLMed `gpt4_summary` notes stratified proportionally across `glaucoma × race` (`glaucoma: 252 pos / 248 neg`; `White: 385, Black: 74, Asian: 41`; `train: 347, val: 53, test: 100`)
  - Output manifest SHA-256: `A20EB2401E762EC331D0FFAE5F4A51ED40F509919C17210DB581F549376A8644`
  - Hardware & compute: Kaggle Private GPU `Tesla T4` (`14.56 GB` VRAM, kernel `nafishossainmomen/fair-bangla-vlm-pilot-500` v2), `381.12 s` = **`0.1059` T4 GPU-hrs**
- Values — **Automatic Translation QC (`n = 500`, `pilot_500_v2` vs initial `pilot_500` v1):**
  - Translator selection share: NLLB-200 (`secondary`) `67.6%`, BanglaT5 (`primary`) `32.4%`
  - Sentinel leaks (`[99xx]` / transliterated placeholders): **`0 / 500` (`0.0%`)** *(down from `28 / 500` in v1)*
  - Clinical number preservation: **`500 / 500` (`100.0%`)** *(up from `96.4%` in v1)*
  - Negation mismatch rate: **`5.2%` (`26 / 500`)** *(down from `27.4%` in v1 after Bengali `-নি` & EN contraction fix)*
  - Laterality mismatch rate: **`4.4%` (`22 / 500`)** *(down from `7.2%` in v1)*
  - Glossary adherence: mean **`0.7704`**, median **`0.7562`** *(up from `0.5752` in v1)*
  - Cross-lingual LaBSE cosine: mean **`0.8714`**, median **`0.8785`**, p10 **`0.8121`**
  - Back-translation `chrF++`: mean **`58.52`**, median **`58.75`** · lexical F1: mean **`0.6375`**, median **`0.6466`**
  - Combined automatic review flag rate: `62.6%` (`313 / 500`, driven mainly by strict `glossary >= 0.75` threshold)
- Values — **Real Tokenization Tax on 500 Clinical Notes (`token_length_report.json`):**

| Tokenizer (Context Limit) | EN Tokens (Retained / >Limit) | BN Tokens (Retained / >Limit) | BN-CM Tokens (Retained / >Limit) | BT-EN Tokens (Retained) | BN Fertility Tax vs EN |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **OpenAI CLIP-BPE** (`77`) | `51.57` (`99.11%` / `6.8%`) | **`354.64`** (**`38.91%`** / **`100.0%`**) | `325.95` (`40.57%` / `99.8%`) | `50.54` (`99.84%`) | **`6.863×`** |
| **M-CLIP XLM-R** (`77`) | `59.23` (`97.91%` / `13.0%`) | **`80.07`** (**`89.59%`** / `51.0%`) | `79.11` (`90.10%` / `50.0%`) | `56.78` (`98.92%`) | **`1.352×`** |
| **SigLIP-i18n** (`64`) | `51.59` (`96.50%` / `17.0%`) | **`95.06`** (**`70.22%`** / `85.8%`) | `91.98` (`72.27%` / `83.2%`) | `50.95` (`97.13%`) | **`1.865×`** |

- Notes: Pilot run on 500 notes using the draft 112-term glossary (`ADR-016`); full 10,000-note benchmark (`P3-T03`) and full Tokenization Tax report (`P3-T08`) remain gated on medical glossary sign-off (`H5 / P3-T01`) and 30-note pilot inspection (`P3-T02`). At `0.1059` T4 GPU-hrs per 500 notes, translating all 10,000 notes will take ~`2.1` single-T4 GPU-hours (~`1.1` wall-hours across Kaggle `T4 × 2`).

---

### R-005 — Stage 2: 4-Backbone Cross-Lingual Fairness Audit (Protocol P1 EN/BN/BN-CM + P2 Image-Only Control)

- **Task:** `P4-T01`, `P4-T02`
- **Date:** 2026-12-21
- **Status:** REAL (off-the-shelf zero-shot Protocol P1 across frozen 6-template `EN / BN / BN-CM` ensembles from `configs/prompts.yaml` + Protocol P2 image-only linear probe control; all 2,000 real Harvard-FairVLMed test patients; `git_dirty: false`)
- **Run dirs:**
  - `outputs/stage2/clip_vit_b16_p1_image_prompt_en_seed42/`
  - `outputs/stage2/biomedclip_vit_b16_p1_image_prompt_en_seed42/`
  - `outputs/stage2/mclip_xlmr_vit_b32_p1_image_prompt_en_seed42/`
  - `outputs/stage2/siglip_i18n_vit_b16_p1_image_prompt_en_seed42/`
- **Git commit:** `1cc104e` (`git_dirty: false`)
- **Config:** `configs/stage2_eval.yaml` + frozen `configs/prompts.yaml` (`ADR-014`), `--protocol p1_image_prompt --en-prompt-key en --extra-conditions bn_cm --secondary-protocols p2_image_probe --seed 42`, 1,000 bootstrap resamples, validation-only Youden-J threshold & logistic-regression $C$ selection.
- **Hardware / Compute:** Google Colab Tesla T4 (`14.56 GB`), total `0.1710` GPU-hours across all 4 backbones (`0.0369` + `0.0396` + `0.0446` + `0.0500`), peak VRAM `985.6 MB` (`CLIP`) – `2,820.9 MB` (`SigLIP-i18n`).
- **Key numbers (Real test set, $n = 2,000$, zero test-time clinical notes):**

| Backbone | P1 EN AUC [95% CI] | P1 BN AUC [95% CI] | P1 BN-CM AUC [95% CI] | P1 EN→BN ΔAUC (DeLong $p$) | P1 Race ES-AUC (EN / BN / BN-CM) | P1 BN CLFR (FN-Flip) | P1 Missed/1k (EN / BN / BN-CM) | P2 Image Probe AUC (Race ES-AUC, Missed/1k) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **CLIP ViT-B/16** (`openai/clip-vit-base-patch16`) | `47.16%` [44.54, 49.75] | `51.74%` [49.15, 54.17] | `42.37%` [40.00, 44.87] | `+4.58 pp` ($p = 0.019$) | `42.90%` / `45.26%` / `40.87%` | `44.90%` (`9.78%`) | `439.0` / `295.0` / `508.5` | **`76.82%`** (`71.39%`, `209.5`, $C=0.01$) |
| **BiomedCLIP ViT-B/16** (`PubMedBERT-256`) | **`54.86%`** [52.21, 57.43] | **`44.70%`** [42.21, 47.11] | **`52.97%`** [50.53, 55.46] | **`−10.16 pp`** ($p = 1.0\times 10^{-6}$) | `52.81%` / `43.34%` / `51.55%` | **`48.15%`** (**`36.17%`**) | `308.5` / **`425.0`** / `313.0` | **`77.01%`** (`73.78%`, `125.0`, $C=10$) |
| **M-CLIP XLM-R ViT-B/32** (`laion5b_s13b_b90k`) | `45.60%` [43.05, 48.04] | `40.81%` [38.24, 43.27] | `59.71%` [57.26, 62.17] | `−4.79 pp` ($p = 0.0039$) | `41.30%` / `37.96%` / `57.72%` | `0.75%` (`0.39%`)* | `2.5`* / `2.0`* / `318.5` | **`74.70%`** (`69.57%`, `169.5`, $C=10$) |
| **SigLIP-i18n ViT-B/16** (`ViT-B-16-SigLIP-i18n-256`) | `41.19%` [38.63, 43.75] | `45.84%` [43.27, 48.43] | `50.22%` [47.62, 52.68] | `+4.65 pp` ($p = 6.4\times 10^{-4}$) | `39.81%` / `43.50%` / `48.79%` | `7.20%` (`5.38%`)* | `483.5`* / `507.5`* / `430.0` | **`77.87%`** (`74.58%`, `201.0`, $C=0.01$) |

*\*Degenerate threshold collapse on off-the-shelf multilingual general VLMs: `M-CLIP XLM-R` collapses to near-all-positive on pure EN/BN ($\kappa = -0.0037$, missed `2.5`/`2.0` per 1k), while `SigLIP-i18n` collapses to near-all-negative ($\kappa = -0.0078$, missed `483.5`/`507.5` per 1k).*

- **Per-Race Subgroup AUCs (Asian / Black / White):**
  - `BiomedCLIP`: P1-EN `58.10% / 55.06% / 54.42%` → P1-BN `44.29% / 43.20% / 45.92%` (Asian `−13.81 pp`, Black `−11.86 pp`, White `−8.50 pp`) → P1-BN-CM `50.71% / 52.61% / 52.85%`; P2 `79.01% / 74.97% / 77.35%`.
  - `CLIP ViT-B/16`: P2 `80.95% / 73.38% / 76.86%`; `M-CLIP XLM-R`: P2 `72.15% / 70.82% / 75.64%`; `SigLIP-i18n`: P2 `77.86% / 73.98% / 78.38%`.
- **Key scientific takeaways (RQ1 / RQ2):**
  1. **Vision encoders are strong (`74.70%–77.87%` P2 AUC)** across all 4 models, yet **every vision encoder shows racial bias against Black patients** (`3.1–7.6 pp` lower than best race group) before text is even introduced.
  2. **Domain-specialized English `BiomedCLIP`** is the only off-the-shelf model above chance in pure EN (`54.86%`), and switching ONLY the prompt to Bangla causes a statistically significant **`−10.16 pp` AUC collapse** ($p = 1.0 \times 10^{-6}$), **`48.15%` diagnosis flip rate (`CLFR`)**, **`36.17%` harmful false-negative flip rate**, and **`+116.5` extra missed glaucoma cases per 1,000 patients screened**.
  3. **Code-Mixed Bangla (`BN-CM`) rescues `BiomedCLIP`** (`44.70% → 52.97%` AUC, `+8.27 pp`, DeLong vs EN $p = 0.185$) and boosts `M-CLIP XLM-R` (`40.81% → 59.71%`) and `SigLIP-i18n` (`45.84% → 50.22%`).
  4. **Off-the-shelf multilingual VLMs do NOT solve medical Bangla zero-shot** (`40.8%–45.8%` pure BN AUC, near-zero EN–BN $\kappa$), directly motivating Stage 3 domain + bilingual parameter-efficient debiasing (`LoRA + Multi-Attribute Sinkhorn OT + CL`).

---

### R-006 — Stage 1: Full 10,000-Note BanglaFairVLMed Manifest v1 QC & Tokenization Tax

- **Task:** `P3-T03`, `P3-T04`, `P3-T08` (manifest v1 per `ADR-017`; Gate G1 human rating `P3-T06`/`P3-T07` still required before manifest v2 freeze)
- **Date:** 2026-12-21
- **Status:** REAL (all `10,000` Harvard-FairVLMed GPT-4 clinical summaries translated into `note_bn`, `note_bn_cm`, and back-translated `note_bt_en` with automatic clinical QC; `git_dirty: false`)
- **Run dir:** `outputs/stage1/full_10k/` (copied to git-ignored `data/processed/fairvlmed_paired_en_bn.csv` & `data/processed/human_review_sample.csv`; figure at `figures/tokenization_tax.png`)
- **Manifest SHA-256 (v1):** `2448d0f9790319d749fda54e93621358c5eee6b07b5c6cd70d2a2845b4c174d2`
- **Git commit:** `600956d` (`git_dirty: false`)
- **Config:** `configs/stage1_translation.yaml` (`BanglaT5` + `NLLB-200-distilled-600M` ensemble, `BanglaT5-BN-EN` back-translator, `LaBSE`, 112-term glossary `data/glossary/glaucoma_en_bn.json`, seed `42`, dual-GPU sharded `5,000 + 5,000`)
- **Hardware / Compute:** Kaggle Private `NvidiaTeslaT4` (`T4 × 2`, `nafishossainmomen/fair-bangla-vlm-stage1-10k`), `47.8 min` wall-time (`2,870.3s` max shard), **`1.5680` total GPU-hours** (`0.7707` shard 0 + `0.7973` shard 1).
- **Corpus Integrity:** `10,000 / 10,000` rows (`7,000` training / `1,000` validation / `2,000` test, `10,000` unique `patient_id`), `0` dropped missing, `0` dropped duplicates, `0` PII hits, **`0` empty `note_bn` / `note_bn_cm` / `note_bt_en`**.
- **Automatic Clinical QC Summary ($n = 10,000$):**

| Metric | Full 10,000 Manifest v1 (`R-006`) | 500-Note Pilot (`R-004`) |
| :--- | :---: | :---: |
| **Sentinel leak rate** | **`0.00%`** (`0 / 10,000`) | `0.00%` (`0 / 500`) |
| **Clinical number preservation** | **`99.61%`** (`9,961 / 10,000`) | `100.00%` (`500 / 500`) |
| **Negation mismatch rate** | **`4.50%`** (`450 / 10,000`) | `5.20%` (`26 / 500`) |
| **Laterality mismatch rate** | **`5.10%`** (`510 / 10,000`) | `4.40%` (`22 / 500`) |
| **LaBSE semantic cosine** (mean / median / p10) | **`0.8721`** / `0.8810` / `0.8163` | `0.8710` / `0.8819` / `0.8162` |
| **Back-translation chrF++** (mean / median / p10) | **`58.74`** / `58.90` / `45.82` | `58.50` / `58.65` / `46.51` |
| **Back-translation token F1** (mean / median) | `0.6410` / `0.6429` | `0.6345` / `0.6352` |
| **Glossary adherence** (mean / median) | `0.7810` / `0.7786` | `0.7700` / `0.7500` |
| **Translator selection share** | `64.87%` NLLB / `35.13%` BanglaT5 | `63.6%` NLLB / `36.4%` BanglaT5 |
| **Combined strict flag rate** (for `P3-T05` remediation) | `59.46%` (`5,946 / 10,000`, driven mostly by `min_glossary_score: 0.75`) | `62.60%` (`313 / 500`) |

- **Full 10,000-Note Tokenization Tax (`figures/tokenization_tax.png`, `outputs/stage1/token_length_report.json`):**

| Tokenizer (Context Limit) | Condition | Mean Tokens | Tokens / Word | Fertility Tax vs EN | % Exceeding Limit | Mean % Note Chars Retained |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **CLIP-BPE** (`77`) | EN | `51.04` | `1.638` | `1.000×` | `6.99%` | `99.20%` |
| **CLIP-BPE** (`77`) | **BN** | **`354.35`** | **`11.442`** | **`6.985×`** | **`99.82%`** | **`38.92%`** |
| **CLIP-BPE** (`77`) | BN-CM | `325.30` | `10.392` | `6.344×` | `99.48%` | `40.62%` |
| **CLIP-BPE** (`77`) | BT-EN | `50.08` | `1.563` | `0.954×` | `5.37%` | `99.87%` |
| **XLM-RoBERTa** (`77`) | EN | `58.89` | `1.901` | `1.000×` | `12.73%` | `98.02%` |
| **XLM-RoBERTa** (`77`) | **BN** | `79.80` | `2.598` | **`1.367×`** | `50.45%` | **`89.73%`** |
| **XLM-RoBERTa** (`77`) | BN-CM | `78.68` | `2.541` | `1.337×` | `48.59%` | `90.39%` |
| **SigLIP-i18n** (`64`) | EN | `51.46` | `1.636` | `1.000×` | `16.72%` | `96.71%` |
| **SigLIP-i18n** (`64`) | **BN** | `94.64` | `3.063` | **`1.872×`** | `85.35%` | `70.42%` |
| **SigLIP-i18n** (`64`) | BN-CM | `91.43` | `2.932` | `1.792×` | `83.50%` | `72.48%` |

- Notes: Manifest v1 (`ADR-017`). Confirms the 500-note pilot (`R-004`) to within `0.1–0.7 pp` across every metric and proves across all `10,000` clinical notes that CLIP's English BPE tokenizer suffers a **`6.985×` Bangla fertility tax**, silently truncating **`99.82%`** of Bangla notes and retaining only **`38.92%`** of their characters (vs **`89.73%`** for XLM-RoBERTa).

---

### R-007 — Stage 3 Calibration (`P5-T01`): Parameter-Efficient Debiasing (`plain_lora` vs `proposed` LoRA + Multi-Attr Sinkhorn OT + CL) on CLIP ViT-B/16 & M-CLIP XLM-R

- **Task:** `P5-T01` (manifest v1 per `ADR-017`, default pre-registered hyperparameters `r=8, both, λ_OT=0.1, λ_CL=0.1` prior to `P5-T02` validation-only λ grid search and Gate `G1` human rating for manifest v2)
- **Date:** 2026-12-21
- **Status:** REAL (trained on all `7,000` real paired EN+BN training scans, validated on `1,000` validation scans with strict `ADR-003` validation-only checkpoint selection, evaluated ONCE on all `2,000` real test patients under primary Protocol P1 with zero test-time clinical notes; `git_dirty: false`)
- **Run dirs:**
  - `outputs/stage3/plain_lora_hf_clip_r8_both_en_bn_seed42/`
  - `outputs/stage3/proposed_hf_clip_r8_both_en_bn_seed42/`
  - `outputs/stage3/plain_lora_mclip_xlmr_r8_both_en_bn_seed42/`
  - `outputs/stage3/proposed_mclip_xlmr_r8_both_en_bn_seed42/`
- **Git commit:** `de062e8` (`git_dirty: false`)
- **Manifest:** `data/processed/fairvlmed_paired_en_bn.csv` (manifest v1, `SHA-256: 2448d0f9...`, `R-006`)
- **Config:** `configs/stage3_lora_ot.yaml` (`r=8`, `alpha=16`, `dropout=0.05`, `placement=both`, `lr=1e-4`, `batch_size=32`, `grad_accum=2`, `epochs=10`, `stratified_sampler=true` min 4/group, `λ_OT=0.1`, `λ_CL=0.1`, `ot_attributes=[race, gender, ethnicity, language, note_language]`, frozen `configs/prompts.yaml`, `seed=42`, `--run-explainability`, `n_bootstrap=1000`)
- **Hardware / Compute (Kaggle Private `NvidiaTeslaT4` `T4 × 2`):**
  - `CLIP ViT-B/16` (`plain_lora` / `proposed`): **`983,040` / `150.6M` params (`0.6527%`)**, peak VRAM **`1,221.6 MB`** (`1.19 GB` — `2.4×` lower than FairCLIP full-FT `2.91 GB`!), **`4.92–4.93 min/epoch`**, `0.8204` + `0.8223` = `1.6427` GPU-hrs.
  - `M-CLIP XLM-R` (`plain_lora` / `proposed`): **`1,327,104` / `367.4M` params (`0.3612%`)**, peak VRAM `13,914–13,916 MB`, **`7.43–8.00 min/epoch`**, `1.2391` + `1.3339` = `2.5730` GPU-hrs.
  - **Total `R-007` compute:** `4.2157` T4 GPU-hrs (`~80 min` wall-time across 4 parallel Kaggle T4 GPUs).
- **Key numbers (Real test set, $n = 2,000$, Protocol P1 image + prompts only, `seed=42`):**

| Backbone & Method | Trainable Params | Best Ep | EN Test AUC [95% CI] | BN Test AUC [95% CI] | EN→BN Gap | Race ES-AUC (EN / BN) | CLFR / Harmful FN-Flip (BN vs EN) | Cohen's $\kappa$ | Missed/1k (EN / BN) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| *CLIP ViT-B/16 Zero-Shot (`R-005`)* | `0%` | — | `47.16%` [44.5, 49.8] | `51.74%` [49.2, 54.2] | `−4.58 pp` | `42.90%` / `45.26%` | `44.90%` / `9.78%` | `−0.059` | `439.0` / `295.0` |
| *FairCLIP-repro Full-FT (`R-003`, 3-seed)* | `100%` (`149.6M`) | `2–6` | `68.22 ± 3.90%` | *EN-only* | — | `66.29%` / — | — | — | `235.8` / — |
| **CLIP `plain_lora`** (`R-007`) | **`0.65%`** (`983k`) | `6/10` | **`70.33%`** [68.01, 72.61] | **`61.99%`** [59.60, 64.28] | `+8.34 pp` | `62.52%` / `55.40%` | `41.45%` / `33.92%` | `0.1416` | `200.5` / `308.0` |
| **CLIP `proposed` (OT+CL)** (`R-007`) | **`0.65%`** (`983k`) | `10/10` | **`69.74%`** [67.32, 71.88] | **`56.24%`** [53.51, 58.74] | `+13.50 pp` | `62.01%` / `52.91%` | `51.70%` / **`17.79%`** | `0.0041` | `204.0` / **`147.5`** |
| *M-CLIP XLM-R Zero-Shot (`R-005`)* | `0%` | — | `45.60%` [43.1, 48.0] | `40.81%` [38.2, 43.3] | `+4.79 pp` | `41.30%` / `37.96%` | `0.75%`* / `0.39%`* | `−0.004` | `2.5`* / `2.0`* |
| **M-CLIP `plain_lora`** (`R-007`) | **`0.36%`** (`1.33M`) | `10/10` | **`70.71%`** [68.41, 72.92] | `46.65%` [44.19, 49.20] | `+24.05 pp` | `66.24%` / `41.93%` | `51.75%` / `66.67%` | `0.0075` | `164.5` / `504.0` |
| **M-CLIP `proposed` (OT+CL)** (`R-007`) | **`0.36%`** (`1.33M`) | `7/10` | **`69.74%`** [67.41, 71.97] | **`54.20%`** [51.65, 56.55] | **`+15.54 pp`** | `61.89%` / **`50.01%`** | **`39.80%`** / **`22.87%`** | **`0.2067`** | `190.5` / **`226.0`** |

- **Paired DeLong Head-to-Head Tests ($n = 2,000$ same test patients):**
  - `M-CLIP proposed` vs `M-CLIP plain_lora`: **Bangla AUC `+7.55 pp`** ($z = +7.39$, **$p < 10^{-12}$**); English AUC `−0.97 pp` ($p = 0.0539$, n.s., **satisfies ADR-003 `1.0 pp` AUC floor**).
  - `M-CLIP proposed` vs `M-CLIP zero-shot`: **English `+24.14 pp`** ($p < 10^{-30}$), **Bangla `+13.39 pp`** ($z = +7.28$, **$p < 10^{-12}$**).
  - `CLIP proposed` vs `CLIP zero-shot`: **English `+22.58 pp`** ($p < 10^{-30}$), **Bangla `+4.50 pp`** ($z = +2.15$, $p = 0.0316$).
  - `CLIP proposed` vs `CLIP plain_lora`: English `−0.59 pp` ($p = 0.251$, n.s.); Bangla `−5.75 pp` ($p = 9.4 \times 10^{-5}$) — note `plain_lora` exhibited erratic single-epoch validation spikes (`ep 6 = 60.95%`, collapsing back to `37.9%–45.1%` in `ep 7–10`), whereas `proposed` climbed monotonically (`42.4% → 57.8%` through `ep 10`), cut `CL` loss `4.2×` (`0.3795 → 0.0901`), cut harmful FN-flips nearly in half (`33.92% → 17.79%`), and cut missed BN cases `>2×` (`308.0 → 147.5 / 1,000`).
- **Demographic Embedding Leakage Probes (`P6-T03`, image encoder):**
  - `CLIP plain_lora` → `CLIP proposed`: Race probe AUC **`87.63% → 86.31%`** (`−1.32 pp`), Gender `60.05% → 58.95%` (`−1.10 pp`), Language `61.23% → 59.05%` (`−2.18 pp`).
  - `M-CLIP plain_lora` → `M-CLIP proposed`: Language probe `57.58% → 56.91%`, Race `85.30% → 86.35%`, Gender `60.70% → 61.00%`.
- **Per-Race Subgroup AUCs (Asian / Black / White):**
  - `CLIP plain_lora` → `proposed`: EN `79.17/72.70/69.06%` → `75.98/74.08/67.87%` (Black EN **`+1.38 pp`**); BN `68.26/66.03/60.39%` → `60.68/56.74/57.57%`.
  - `M-CLIP plain_lora` → `proposed`: EN `75.97/70.92/69.43%` → `78.71/67.52/68.23%` (Asian EN `+2.74 pp`); **BN `42.16/51.68/44.91%` → `51.55/58.55/52.81%`** (every racial group gains `+6.9` to `+9.4 pp` in Bangla!).
- **Calibration / Compute Notes (`P5-T01`):** Proves `LoRA (0.36–0.65%)` matches full-FT English AUC (`~70%`) at `1.22 GB` VRAM on CLIP (`0.82 GPU-hrs/run`) and `13.9 GB` VRAM on M-CLIP (`1.24–1.33 GPU-hrs/run`). Both `proposed` Bangla validation curves are still rising cleanly at Epoch 10 under default `λ_OT=0.1, λ_CL=0.1`, directly motivating **`P5-T02` validation-only λ grid search** (`λ_OT × λ_CL ∈ {0.01, 0.1, 1.0}²`, `--no-test`). Artifacts: `docs/results/stage3_p5t01_summary.csv`, `figures/stage3_p5t01_comparison.png`.

---

### R-008 — Stage 2 Secondary Controls: Protocol P3 (Image+Note & Text-Only Leakage Ceiling) and Protocol P4 (Translate-Test `BT-EN`) Across 4 Backbones

- **Task:** `P4-T04`, `P4-T05`, `P4-T06`, `P4-T07` (manifest v1 per `ADR-018`; **explicitly labelled secondary** because notes are used at test time per `ADR-004`)
- **Date:** 2026-12-23
- **Status:** REAL (all 4 backbones evaluated on all `2,000` real Harvard-FairVLMed test patients with `10,000`-note manifest v1; `git_dirty: false`)
- **Run dirs:**
  - `outputs/stage2/clip_vit_b16_p1_image_prompt_en_p3_p4_seed42/`
  - `outputs/stage2/biomedclip_vit_b16_p1_image_prompt_en_p3_p4_seed42/`
  - `outputs/stage2/mclip_xlmr_vit_b32_p1_image_prompt_en_p3_p4_seed42/`
  - `outputs/stage2/siglip_i18n_vit_b16_p1_image_prompt_en_p3_p4_seed42/`
- **Git commit:** `44bc905` (`git_dirty: false`)
- **Manifest:** `data/processed/fairvlmed_paired_en_bn.csv` (v1, `SHA-256: 2448d0f9...`, `R-006`)
- **Hardware / Compute:** Google Colab Tesla T4 (`14.56 GB`), total `0.4767` GPU-hours across all 4 backbones (`0.0706` + `0.1412` + `0.1551` + `0.1098`), peak VRAM `986 MB` – `2,822 MB`.
- **Key numbers (Real test set, $n = 2,000$; *secondary protocols with test-time clinical notes*):**

| Backbone | P2 Image-Only (`R-005`) | P3 Text-Only Leakage Ceiling (EN → BN, ΔAUC) | P3 Image+Note Probe (EN → BN → BN-CM) | P3 Zero-Shot Note Fusion (EN → BN, ΔAUC) | P4 Translate-Test Probe (`BT-EN`, Δ vs EN) | P4 Translate-Test ZS (`BT-EN`, Δ vs EN) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **CLIP ViT-B/16** | `76.82%` | **`73.70%` → `51.50%`** (`−22.20 pp`*) | `80.93%` → `74.94%` (`−5.99 pp`*) → `74.93%` | `47.37%` → `52.32%` (`+4.95 pp`) | `78.56%` (`−2.38 pp`*, CLFR `14.5%`) | `50.83%` (`+3.46 pp`) |
| **BiomedCLIP** | `77.01%` | **`71.58%` → `52.70%`** (`−18.88 pp`*) | `80.36%` → `75.72%` (`−4.64 pp`*) → `75.01%` | **`61.08%` → `48.19%`** (**`−12.89 pp`***, FN-flip `68.4%`) | `78.19%` (`−2.17 pp`*, CLFR `16.2%`) | **`60.25%`** (`−0.82 pp`, $p=0.24$) |
| **M-CLIP XLM-R** | `74.70%` | **`75.67%` → `50.39%`** (**`−25.28 pp`***) | `81.65%` → **`66.17%`** (**`−15.48 pp`***) → **`71.74%`** | **`54.95%` → `44.13%`** (**`−10.82 pp`***) | `77.41%` (`−4.24 pp`*, CLFR `16.9%`) | `52.73%` (`−2.22 pp`) |
| **SigLIP-i18n** | `77.87%` | **`72.28%` → `53.01%`** (`−19.27 pp`*) | `80.18%` → **`68.57%`** (**`−11.61 pp`***) → **`71.18%`** | `48.21%` → `49.68%` (`+1.48 pp`) | `78.51%` (`−1.67 pp`*, CLFR `16.3%`) | `47.87%` (`−0.33 pp`) |

*\*Statistically significant under paired DeLong test ($p < 0.01$ after Holm–Bonferroni correction across protocol family).*

- **Key scientific findings (Gate G2):**
  1. **Severe Label Leakage in Notes (`ADR-004` validated):** Clinical notes ALONE (zero retinal image) achieve **`71.58%–75.67%` AUC** in English across all 4 text encoders — confirming why Protocol P1 (image + prompts, zero notes) MUST be the primary screening protocol.
  2. **Catastrophic Linear-Subspace Disconnect in Bangla — EVEN in Multilingual VLMs:** On the exact same patients, Bangla text-only probes collapse by **`−18.88` to `−25.28 pp`** straight down to near chance (`50.39%–53.01%`) — including on `M-CLIP XLM-R` (`75.67% → 50.39%`) and `SigLIP-i18n` (`72.28% → 53.01%`).
  3. **Adding Bangla Notes Hurts BELOW Image-Only (`P2`) on Every Backbone:** While English notes boost `P2` image probes by `+2.3` to `+7.0 pp` (`80.2%–81.7%`), feeding Bangla notes drops multimodal probes **below throwing notes away completely** (`74.94%`, `75.72%`, `66.17%`, `68.57%` — up to `−9.30 pp` below `P2` on `SigLIP-i18n` and `−8.53 pp` below `P2` on `M-CLIP XLM-R`). Banglish (`BN-CM`) recovers `+5.57 pp` on `M-CLIP` (`71.74%`) and `+2.61 pp` on `SigLIP-i18n` (`71.18%`).
  4. **Translate-Test (`P4`) Recovers Most — But Not All — of the Gap:** Back-translating Bangla notes to English (`BT-EN`) restores `P4` multimodal probes to `77.41%–78.56%` and rescues `BiomedCLIP` zero-shot fusion (`48.19% → 60.25%`), yet retains a statistically significant **`1.67–4.24 pp`** residual penalty, **`14.5%–16.9%` diagnosis flips**, and external MT infrastructure dependence.
- **Artifacts:** `docs/results/stage2_protocol_comparison.csv`, `docs/results/stage2_subgroup_diff_in_diff.csv`, `docs/results/stage2_subgroup_clfr.csv`, `figures/stage2_p1_to_p4_protocols.png`, `figures/stage2_flip_heatmap.png`, `docs/reports/stage2_audit.md`.

---

### R-009 — Stage 3 Validation-Only Hyperparameter Grid (`P5-T02`): `λ_OT × λ_CL ∈ {0.01, 0.1, 1.0}²` on CLIP ViT-B/16 (`--no-test`)

- **Task:** `P5-T02` (feeds `P5-T03` config freeze & `ADR-019`)
- **Date:** 2026-12-23
- **Status:** REAL — **VALIDATION-ONLY (`--no-test`; `test_report: null` verified on all 9 runs; held-out test split completely untouched!)**
- **Run dirs:** `outputs/stage3/grid_ot{0.01,0.1,1.0}_cl{0.01,0.1,1.0}_hf_clip_r8_both_seed42/` (9 run dirs, all with `run_meta.json`, `git_dirty: false`)
- **Git commits:** `8ce8a5a` (8 Kaggle runs) and `44bc905` (Colab `(0.1, 0.1)` run) — both `git_dirty: false`
- **Manifest:** `data/processed/fairvlmed_paired_en_bn.csv` (manifest v1, `SHA-256: 2448d0f9...`, `R-006`)
- **Config:** `CLIP ViT-B/16` (`hf_clip`), `method=proposed`, `r=8`, `alpha=16`, `placement=both`, `lr=1e-4`, `epochs=10`, `batch_size=32`, `grad_accum=2`, `stratified_sampler=true`, `--auc-floor-ref-val 0.6562` (from `plain_lora` `R-007` val AUC mean `65.62%` → floor `64.62%`), `--no-test`, `seed=42`.
- **Hardware / Compute:** Kaggle Private `T4 × 2` (`grid-a` + `grid-b`, 8 runs = `6.1136` GPU-hrs) + Google Colab `T4` (`s7-p3p4`, 1 run = `0.8470` GPU-hrs) = **`6.9606` total T4 GPU-hours** (`peak_vram = 1,219.5–1,221.8 MB` across all 9 runs).
- **Complete 9-Run Validation Table ($n = 1,000$ validation patients, Protocol P1, sorted by `ADR-003` criterion):**

| $\lambda_{\text{OT}}$ | $\lambda_{\text{CL}}$ | Best Ep | Val `ADR-003` ES-AUC | Val EN AUC | Val BN AUC | Val Mean AUC | `ADR-003` Floor ($\ge 64.62\%$) | Val FN-Flip | Val Missed BN/1k | Val $\kappa$ | Selected (`ADR-019`) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`0.10`** | **`0.01`** | `5` | **`58.25%`** | **`69.51%`** | **`62.90%`** | **`66.21%`** | **`True` ✓** | **`7.55%`** | **`116.0`** | `0.2841` | **★ WINNER** |
| `0.10` | `0.10` | `8` | `56.18%` | `68.67%` | `59.66%` | `64.17%` | `False` | `14.90%` | `145.0` | `0.1299` | — |
| `0.01` | `1.00` | `2` | `53.81%` | `64.90%` | `58.78%` | `61.84%` | `False` | `12.86%` | `195.0` | `0.3515` | — |
| `0.10` | `1.00` | `1` | `51.22%` | `59.22%` | `58.37%` | `58.79%` | `False` | `22.86%` | `235.0` | `0.3906` | — |
| `0.01` | `0.10` | `1` | `51.15%` | `59.80%` | `55.52%` | `57.66%` | `False` | `21.63%` | `273.0` | `0.1519` | — |
| `0.01` | `0.01` | `6` | `49.27%` | `70.16%` | `41.71%` | `55.94%` | `False` | `64.29%` | `465.0` | `−0.0755` | — |
| `1.00` | `0.10` | `9` | `49.04%` | `68.51%` | `40.54%` | `54.53%` | `False` | `0.00%`* | `1.0`* | `0.0053` | — |
| `1.00` | `0.01` | `9` | `48.39%` | `66.85%` | `45.34%` | `56.10%` | `False` | `60.41%` | `479.0` | `−0.0299` | — |
| `1.00` | `1.00` | `1` | `45.36%` | `51.64%` | `49.71%` | `50.68%` | `False` | `36.94%` | `264.0` | `0.2126` | — |

*\*Degenerate all-positive threshold collapse on validation (`κ = 0.0053`).*

- **Key scientific takeaway:** `(λ_OT = 0.1, λ_CL = 0.01)` is the **sole floor-passing configuration** and peaks simultaneously on `ADR-003` Val ES-AUC (`58.25%`, `+1.71 pp` over `plain_lora` `56.54%` and `+2.07 pp` over untuned `0.1/0.1`), Val Bangla AUC (`62.90%`), and Val Mean AUC (`66.21%`), while slashing harmful FN-flips to `7.55%` (`116.0` missed BN/1k). Frozen in `configs/final/*.yaml` (`ADR-019`) prior to `P5-T04`/`P5-T05` 3-seed test runs.
- **Artifacts:** `docs/results/p5t02_lambda_grid.csv`, `figures/p5t02_lambda_grid.png`, `configs/final/*.yaml`.

---

### Explicitly NOT registered
- `outputs/_smoke/stage3/proposed_hf_clip_r8_both_seed42/` (relocated from `outputs/stage3/` by P1-T09), `outputs/_smoke/stage1/translation_smoke/`, `outputs/_smoke/stage2/clip_vit_b16_p1_image_prompt_en_seed42/`, and `outputs/_smoke/stage3/proposed_hf_clip_r8_both_en_bn_seed42/`: **synthetic smoke tests** for pipeline/GPU verification only. Never report in tables, figures, or slides.
