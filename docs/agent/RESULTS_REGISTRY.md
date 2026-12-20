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

### Explicitly NOT registered
- `outputs/_smoke/stage3/proposed_hf_clip_r8_both_seed42/` (relocated from `outputs/stage3/` by P1-T09), `outputs/_smoke/stage1/translation_smoke/`, `outputs/_smoke/stage2/clip_vit_b16_p1_image_prompt_en_seed42/`, and `outputs/_smoke/stage3/proposed_hf_clip_r8_both_en_bn_seed42/`: **synthetic smoke tests** for pipeline/GPU verification only. Never report in tables, figures, or slides.
