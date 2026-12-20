# Fair for Whom? Towards Language-Inclusive Fairness in Medical Vision-Language Models

**A Bangla Glaucoma Case Study with Parameter-Efficient Debiasing**  
B.Sc. Thesis — Department of Computer Science and Engineering, Brac University  
**Authors:** Apurbo Kumar Bhaket · Mehedi Zaman Sami · Nafis Hossain Momen · Tasmim Ratri  
**Supervisor:** Dr. Md. Ashraful Alam (Associate Professor & Director, CVIS Lab, CSE, Brac University)

---

## Overview & Motivation

Glaucoma is the leading cause of irreversible blindness worldwide, and over **98% of glaucoma patients in Bangladesh are undiagnosed** (predominantly normal-tension glaucoma, where fundus imaging is essential for screening). While Vision-Language Models (VLMs) such as CLIP and BLIP-2 offer scalable screening potential, existing medical VLM fairness benchmarks (e.g., **FairCLIP / Harvard-FairVLMed**) keep all clinical notes in English—treating language only as a patient demographic tag rather than evaluating real cross-lingual shifts.

This repository implements a reproducible **three-stage research pipeline** built to train efficiently on **single-GPU hardware (Google Colab T4 15 GB VRAM)** via `google-colab-cli`:

1. **RQ1 — Paired Bangla Benchmark (Stage 1):** Translate all 10,000 Harvard-FairVLMed English clinical notes into Bangla using an ophthalmology glossary, dual NMT systems (`BanglaNMT` + `NLLB-200`), back-translation screening, CLIP 77-token truncation analysis, and a stratified human-review protocol (Cohen's $\kappa$). Every patient shares the exact same SLO fundus image and label across paired English and Bangla notes.
2. **RQ1 & RQ2 — Language-Shift Fairness Audit (Stage 2):** Measure how accuracy and demographic fairness shift from English to Bangla across English CLIP (`ViT-B/16`) and Multilingual CLIP (`XLM-R + ViT-B/32`) in zero-shot and linear-probe settings, reporting **AUC, ES-AUC, DPD, DEOdds, group-wise FNR, cross-lingual agreement**, and rigorous statistical tests (**1,000-bootstrap 95% CIs, DeLong paired ROC test, McNemar test, Holm–Bonferroni correction**).
3. **RQ3 — Parameter-Efficient Debiasing (Stage 3):** Freeze the pretrained VLM backbone and train lightweight **LoRA adapters (<1% trainable parameters)** with a three-term objective:
   $$\mathcal{L} = \mathcal{L}_{\text{CLIP}} + \lambda_{\text{OT}} \sum_{g \in G} W_{\varepsilon}(P, P_g) + \lambda_{\text{CL}} \frac{1}{N} \sum_{i=1}^{N} \left(1 - \cos\left(\mathbf{t}_i^{\text{en}}, \mathbf{t}_i^{\text{bn}}\right)\right)$$
   combining symmetric image–text contrastive alignment, multi-attribute **Sinkhorn Optimal Transport** across demographic and language groups, and **cross-lingual embedding consistency**, selected strictly by validation **ES-AUC** and analyzed with demographic/language linear probes and ViT Grad-CAM.

---

## Repository Structure

```text
.
├── configs/
│   ├── base.yaml                      # Shared splits, sensitive attributes, FP16/AMP Colab T4 config
│   ├── stage1_translation.yaml        # Dual NMT (BanglaNMT + NLLB-200) & back-translation config
│   ├── stage2_eval.yaml               # Stage 2 backbones, EN/BN prompts, bootstrap & linear probe config
│   └── stage3_lora_ot.yaml            # Stage 3 LoRA, Sinkhorn OT, cross-lingual & baseline config
├── data/
│   ├── glossary/glaucoma_en_bn.json   # English–Bangla ophthalmology clinical glossary
│   ├── raw/                           # Place Harvard-FairVLMed locally (git-ignored)
│   └── processed/                     # Generated paired EN/BN manifest & review sheets (git-ignored)
├── src/fair_bangla_vlm/
│   ├── data/
│   │   ├── fairvlmed.py               # Harvard-FairVLMed (.npz/image) loader + PairedFairVLMedDataset
│   │   └── cleaning.py                # Missing checks, deduplication, unit normalization, PII scan
│   ├── translation/
│   │   ├── pipeline.py                # Glossary-guided BanglaNMT + NLLB-200 + back-translation + token stats
│   │   └── review.py                  # Stratified Appendix B.2 review exporter & Cohen's kappa scorer
│   ├── models/
│   │   ├── vlm_wrapper.py             # Unified HF CLIP (ViT-B/16) & OpenCLIP Multilingual wrapper
│   │   └── lora_adapter.py            # PEFT LoRA injection (rank 4/8/16/32; both / vision_only / text_only)
│   ├── losses/
│   │   ├── sinkhorn.py                # Differentiable Sinkhorn OT (GeomLoss + log-stabilized PyTorch)
│   │   └── objectives.py              # Eq. 4.1 proposed loss + all Table 6.2 baselines & ablations
│   ├── evaluation/
│   │   ├── metrics.py                 # AUC, ES-AUC (Eq. 2.1), DPD, DEOdds, group FNR, EN↔BN agreement
│   │   ├── stats.py                   # Bootstrap 95% CIs, DeLong ROC test, McNemar, Holm–Bonferroni
│   │   └── runner.py                  # Stage 2 zero-shot & multimodal linear-probe evaluator
│   ├── training/
│   │   └── trainer.py                 # FP16 AMP, grad accumulation, validation ES-AUC checkpointing
│   ├── explainability/
│   │   ├── probes.py                  # Frozen embedding demographic & note-language leakage probes
│   │   └── gradcam.py                 # ViT Grad-CAM visual attribution for SLO fundus images
│   └── utils/
│       ├── config.py                  # Hierarchical YAML config loader
│       ├── seed.py                    # Deterministic multi-seed setup
│       └── telemetry.py               # Trainable param %, peak VRAM (MB), and GPU-hours logger
├── scripts/
│   ├── download_fairvlmed.py          # Official Harvard-FairVLMed downloader (Hugging Face)
│   ├── run_stage1_translate.py        # Stage 1 CLI entrypoint
│   ├── run_stage2_eval.py             # Stage 2 CLI entrypoint
│   ├── run_stage3_train.py            # Stage 3 CLI entrypoint (proposed + baselines + ablations)
│   ├── colab_setup.py                 # Remote Colab GPU/VRAM bootstrapper
│   └── colab_launch.ps1               # One-command Windows → Google Colab GPU launcher
├── tests/
│   └── test_metrics_and_losses.py     # Unit tests for ES-AUC, Sinkhorn OT, DeLong, McNemar, Holm–Bonferroni
├── pyproject.toml
└── requirements-colab.txt
```

---

## Dataset Setup (Harvard-FairVLMed)

> **License Notice:** Raw Harvard-FairVLMed images and clinical notes are **not committed** to this repository. The dataset is distributed by the Harvard Ophthalmology AI Lab under **CC BY-NC-ND 4.0** (strictly non-commercial research only) via [`harvardairobotics/FairVLMed`](https://huggingface.co/datasets/harvardairobotics/FairVLMed).

### Download Locally (2.55 GB — 10,000 SLO fundus `.npz` files + CSV metadata)
```bash
python scripts/download_fairvlmed.py --out-dir data/raw/Harvard-FairVLMed
```

### Or Download Directly on Google Colab (~20–30 sec over Colab datacenter network)
Pass `-DownloadDataset` to `scripts/colab_launch.ps1` (see below), or mount Google Drive via `colab drivemount -s thesis` if you store a copy in `MyDrive/Harvard-FairVLMed`.

---

## Running on Google Colab GPU via `colab` CLI

### 1. Prerequisites
Install [`google-colab-cli`](https://github.com/googlecolab/google-colab-cli) and sign in once:
```bash
uv tool install --python 3.12 google-colab-cli
colab sessions   # Complete one-time browser OAuth2 sign-in
```

### 2. Stage 1 — Bangla Clinical Note Translation & Token Length Report
Run a 50-note pilot first on Colab `T4` GPU (remove `--limit 50` for all 10,000 notes):
```powershell
.\scripts\colab_launch.ps1 -Session thesis -Gpu T4 -DownloadDataset -Stage stage1 `
  -ExtraArgs "--data-dir /content/Harvard-FairVLMed --limit 50"
```
Outputs:
- `data/processed/fairvlmed_paired_en_bn.csv` — paired EN/BN benchmark manifest
- `data/processed/human_review_sample.csv` — stratified Appendix B.2 human review sheet
- `outputs/stage1/token_length_report.json` — CLIP 77-token vs XLM-R truncation statistics

### 3. Stage 2 — English → Bangla Language-Shift Fairness Audit
```powershell
.\scripts\colab_launch.ps1 -Session thesis -SkipProvision -SkipInstall -Stage stage2 `
  -ExtraArgs "--data-dir /content/Harvard-FairVLMed --manifest /content/thesis/data/processed/fairvlmed_paired_en_bn.csv --seed 42"
```

### 4. Stage 3 — Proposed LoRA + Sinkhorn OT + Cross-Lingual Consistency
**CLIP ViT-B/16 (`hf_clip`):**
```powershell
.\scripts\colab_launch.ps1 -Session thesis -SkipProvision -SkipInstall -Stage stage3 `
  -ExtraArgs "--data-dir /content/Harvard-FairVLMed --manifest /content/thesis/data/processed/fairvlmed_paired_en_bn.csv --method proposed --rank 8 --placement both --lambda-ot 0.1 --lambda-cl 0.1 --seed 42 --run-explainability"
```

**Multilingual CLIP (`open_clip` XLM-RoBERTa + ViT-B/32):**
```powershell
.\scripts\colab_launch.ps1 -Session thesis -SkipProvision -SkipInstall -Stage stage3 `
  -ExtraArgs "--data-dir /content/Harvard-FairVLMed --manifest /content/thesis/data/processed/fairvlmed_paired_en_bn.csv --backend open_clip --model-id xlm-roberta-base-ViT-B-32 --pretrained laion5b_s13b_b90k --method proposed --rank 8 --placement both --seed 42 --run-explainability"
```

**Fast Smoke Test (verifies LoRA, Sinkhorn OT, metrics, probes & Colab sync without dataset):**
```powershell
.\scripts\colab_launch.ps1 -Session thesis-verify -Gpu T4 -Stage stage3 `
  -ExtraArgs "--smoke-test --run-explainability" -StopAfter
```

### 5. Always Stop the Colab VM When Finished
```powershell
colab stop -s thesis
```

---

## Supported Stage 3 Methods & Ablations

| `--method` / Flag | Description | Reference |
| :--- | :--- | :--- |
| `proposed` | LoRA + $\mathcal{L}_{\text{CLIP}}$ + Multi-Attribute Sinkhorn OT + Cross-Lingual Consistency | Eq. 4.1 (Ours) |
| `plain_lora` | LoRA + standard $\mathcal{L}_{\text{CLIP}}$ only | Ding et al. (2024) |
| `full_ft` | Full fine-tuning Empirical Risk Minimization (ERM) | Zong et al. (2023) |
| `gr_lora` | Inverse-frequency group-reweighted LoRA | Gu et al. (2025) |
| `fair_lora` | Loss-variance fairness penalty LoRA | Sukumaran et al. (2024) |
| `mi_lora` | Gradient-reversal demographic/language MI penalty LoRA | Bhosale et al. (2026) |
| `no_ot` | Ablation: Proposed without Sinkhorn OT ($\lambda_{\text{OT}} = 0$) | Table 6.2 |
| `no_cl` | Ablation: Proposed without Cross-Lingual term ($\lambda_{\text{CL}} = 0$, FairCLIP+ style) | Table 6.2 |
| `--placement` | `both` · `vision_only` · `text_only` | Sec. 5.3 / Table 6.2 |
| `--rank` | `4` · `8` · `16` · `32` | Sec. 4.2 / Table 6.2 |

All experiments support multi-seed runs (`--seed 42`, `123`, `2026`) and log trainable parameter ratio (`0.65%` for ViT-B/16 LoRA $r=8$), peak GPU VRAM, and GPU-hours.

---

## Ethics & Responsible Use

- **Research Prototype Only:** Models produced by this codebase are strictly for academic fairness research. They are **not** medical devices and must never be used for clinical diagnosis or patient care.
- **Data Licensing:** Harvard-FairVLMed is governed by **CC BY-NC-ND 4.0**. Only translation/evaluation code and our original ophthalmology glossary are distributed here; confirm licence terms with dataset maintainers before sharing derivative translated notes.
- **Transparent Reporting:** All evaluation scripts report subgroup-level AUC, ES-AUC, DPD, DEOdds, and False Negative Rate (FNR) across every demographic and language group alongside 95% confidence intervals.
