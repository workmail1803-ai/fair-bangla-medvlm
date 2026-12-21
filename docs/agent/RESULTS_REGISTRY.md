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

### Explicitly NOT registered
- `outputs/_smoke/stage3/proposed_hf_clip_r8_both_seed42/` (relocated from `outputs/stage3/` by P1-T09), `outputs/_smoke/stage1/translation_smoke/`, `outputs/_smoke/stage2/clip_vit_b16_p1_image_prompt_en_seed42/`, and `outputs/_smoke/stage3/proposed_hf_clip_r8_both_en_bn_seed42/`: **synthetic smoke tests** for pipeline/GPU verification only. Never report in tables, figures, or slides.
