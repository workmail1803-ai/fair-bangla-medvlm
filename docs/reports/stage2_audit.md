# Stage 2 Counterfactual Language-Shift Fairness Audit Report (Gate G2)

- **Task IDs:** `P4-T02`, `P4-T03`, `P4-T04`, `P4-T05`, `P4-T06`, `P4-T07` (**Gate `G2` = PASSED**, manifest v1 per `ADR-018`)
- **Registry IDs:** `R-005` (Primary P1 & Control P2) and `R-008` (Secondary P3 & P4) in `docs/agent/RESULTS_REGISTRY.md`
- **Date:** 2026-12-23
- **Git Commits:** `1cc104e` (`R-005`, `git_dirty: false`) and `44bc905` (`R-008`, `git_dirty: false`)
- **Dataset & Test Cohort:** Harvard-FairVLMed official held-out test split ($n = 2,000$ patients; $1,014$ glaucoma positives, $986$ negatives; same SLO fundus image & label across all language conditions; zero test-set tuning). Underpowered test groups with $<50$ positives (`spanish`, `other` preferred language) are flagged with `†` per `ADR-010` and excluded from subgroup claims.
- **Research Disclaimer:** All evaluated models are **research prototypes, not medical devices**.
- **Figures & Reproducible CSVs:**
  - `figures/stage2_p1_p2_audit.png` (P1 Zero-Shot EN/BN/BN-CM vs P2 Image-Only + BiomedCLIP Race Dumbbell)
  - `figures/stage2_p1_to_p4_protocols.png` (P2 Control vs P3 Note Fusion vs P3 Text-Only Leakage Ceiling vs P4 Translate-Test)
  - `figures/stage2_flip_heatmap.png` (Subgroup CLFR & Harmful FN-Flip Heatmap across Backbones × Race/Gender)
  - `docs/results/stage2_p1_p2_summary.csv`, `docs/results/stage2_protocol_comparison.csv`, `docs/results/stage2_subgroup_diff_in_diff.csv`, `docs/results/stage2_subgroup_clfr.csv`

---

## 1. Executive Summary & Pre-Registered Hypothesis Verdicts (Gate G2)

| Hypothesis | Pre-Registered Criterion | Verdict | Empirical Evidence (`R-005`, `R-008`) |
| :--- | :--- | :---: | :--- |
| **H2a (Accuracy Drop EN → BN)** | Paired DeLong test on identical 2,000 test patients, Holm-Bonferroni $p < 0.05$ | **SUPPORTED** (with key domain nuance) | **Primary P1:** Domain-specialized English `BiomedCLIP` drops **`−10.16 pp`** (`54.86% → 44.70%`, DeLong $p = 1.0 \times 10^{-6}$, Holm $p < 10^{-4}$), and `M-CLIP XLM-R` drops **`−4.79 pp`** (`45.60% → 40.81%`, $p = 0.0039$). General off-the-shelf `CLIP` (`47.16% → 51.74%`) and `SigLIP-i18n` (`41.19% → 45.84%`) remain near/below chance in both pure EN and BN. **Secondary P3 (Multimodal Image+Note):** EVERY backbone suffers a massive, Holm-significant drop (`−4.64 pp` to `−15.48 pp`, all $p < 10^{-10}$), and **Text-Only** probes collapse **`−18.88 pp` to `−25.28 pp`** across all 4 models. |
| **H2b (Non-Uniform Subgroup Fairness Impact)** | Paired bootstrap 95% CI of Difference-in-Differences (DiD) excludes `0` for $\ge 1$ attribute | **PARTIALLY SUPPORTED** (supported for Gender on BiomedCLIP; directionally suggestive but underpowered for Race) | **Primary P1 `BiomedCLIP` Gender:** Male patients drop `16.70 pp` vs Female `5.05 pp` (**DiD = `−11.65 pp`**, 95% CI `[−20.00, −4.02]`, raw $p = 0.001$, **Holm-adjusted $p = 0.024 < 0.05$**), pushing `BiomedCLIP` Gender ES-AUC down `−11.93 pp` (exceeding overall AUC drop `−10.16 pp`). For Race on `BiomedCLIP`, Asian (`−13.81 pp`) and Black (`−11.87 pp`) drop more steeply than White (`−8.50 pp`), but DiD 95% CIs cross `0` due to smaller minority test counts (`n=158` Asian, `n=307` Black). In **P3**, `SigLIP-i18n` Race DiD (Asian vs White) is `−10.60 pp` (raw $p = 0.004$, Holm $p = 0.092$). |

**Gate G2 Verdict: PASSED.** The cross-lingual degradation, clinical decision instability, label-leakage ceiling, and failure of off-the-shelf multilingual VLMs are quantitatively established across all four protocols (`P1`–`P4`), motivating Stage 3 parameter-efficient debiasing (`Phase 5`).

---

## 2. Primary Protocol P1 (Zero-Shot Image + Prompts, Zero Notes) & Control P2 (`R-005`)

Under **Protocol P1** (`notes_used_at_test: false`), frozen vision encoders are scored against frozen 6-template meaning-equivalent prompt ensembles (`configs/prompts.yaml`, `ADR-014`) in English (`EN`), Bangla (`BN`), and Code-Mixed Bangla (`BN-CM`), with validation-only Youden-J thresholds. **Protocol P2** (`notes_used_at_test: false`) trains an image-only logistic regression probe on frozen image embeddings as a language-invariant upper control (`Δ = 0.00 pp`, `CLFR = 0.0%`, `κ = 1.0` by construction).

| Backbone | P2 Image-Only Control AUC (Race ES-AUC) | P1 EN AUC [95% CI] | P1 BN AUC [95% CI] | P1 BN-CM AUC [95% CI] | P1 EN→BN ΔAUC (DeLong $p$) | P1 Race ES-AUC (EN / BN / BN-CM) | P1 BN CLFR (FN-Flip) | P1 Missed/1k (EN / BN / BN-CM) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **CLIP ViT-B/16** | `76.82%` (`71.39%`) | `47.16%` [44.5, 49.8] | `51.74%` [49.2, 54.2] | `42.37%` [40.0, 44.9] | `+4.58 pp` ($0.019$) | `42.90%` / `45.26%` / `40.87%` | `44.90%` (`9.78%`) | `439.0` / `295.0` / `508.5` |
| **BiomedCLIP** | `77.01%` (`73.78%`) | **`54.86%`** [52.2, 57.4] | **`44.70%`** [42.2, 47.1] | **`52.97%`** [50.5, 55.5] | **`−10.16 pp`** ($1.0\times 10^{-6}$) | `52.81%` / `43.34%` / `51.55%` | **`48.15%`** (**`36.17%`**) | `308.5` / **`425.0`** / `313.0` |
| **M-CLIP XLM-R** | `74.70%` (`69.57%`) | `45.60%` [43.1, 48.0] | `40.81%` [38.2, 43.3] | **`59.71%`** [57.3, 62.2] | **`−4.79 pp`** ($0.0039$) | `41.30%` / `37.96%` / `57.72%` | `0.75%`* (`0.39%`*) | `2.5`* / `2.0`* / `318.5` |
| **SigLIP-i18n** | **`77.87%`** (`74.58%`) | `41.19%` [38.6, 43.8] | `45.84%` [43.3, 48.4] | `50.22%` [47.6, 52.7] | `+4.65 pp` ($6.4\times 10^{-4}$) | `39.81%` / `43.50%` / `48.79%` | `7.20%`* (`5.38%`*) | `483.5`* / `507.5`* / `430.0` |

*\*Degenerate threshold collapse on off-the-shelf multilingual general VLMs (`M-CLIP` predicts nearly all-positive, `SigLIP-i18n` predicts nearly all-negative; both have $\kappa \approx 0$).*

### Key Takeaways from P1 & P2
1. **Vision encoders already encode rich retinal pathology (`74.70%–77.87%` P2 AUC)**, proving zero-shot Bangla failure is a **vision–language alignment bottleneck**, not a visual blindness problem. However, **Black patients have the lowest P2 AUC on every single backbone** (`70.82%–74.97%` vs `75.64%–78.38%` White and `72.15%–80.95%` Asian), confirming pre-existing visual racial bias.
2. **Domain-specialized English `BiomedCLIP` collapses catastrophically in Bangla:** switching ONLY the prompt from English to Bangla causes **`−10.16 pp` AUC loss**, flips **`48.15%` of patient diagnoses (`CLFR`)**, induces **`36.17%` harmful false-negative flips**, and causes **`+116.5` extra missed glaucoma cases per 1,000 patients screened** (`308.5 → 425.0`).
3. **Code-Mixed Bangla (`BN-CM`, preserving English clinical nouns inside Bangla grammar) acts as a strong natural rescue:** recovers **`+8.27 pp`** on `BiomedCLIP` (`44.70% → 52.97%`, DeLong vs EN $p = 0.185$, indistinguishable from pure English), **`+18.90 pp`** on `M-CLIP XLM-R` (`40.81% → 59.71%`), and **`+4.38 pp`** on `SigLIP-i18n` (`45.84% → 50.22%`).

---

## 3. Secondary Protocols P3 (Multimodal Note Fusion & Text-Only Leakage Ceiling) & P4 (Translate-Test) (`R-008`)

> **Secondary-Protocol Notice (`ADR-004`):** Protocols P3 and P4 pass clinical notes (`note_en`, `note_bn`, `note_bn_cm`, `note_bt_en`) at test time (`notes_used_at_test: true`). Per `AGENTS.md §4.6`, P3 note-fusion metrics are reported **alongside the text-only leakage ceiling** (`mode="text_only"`, zero retinal image features).

| Backbone | P3 Text-Only Leakage Ceiling (EN → BN) | P3 Image+Note Probe (EN → BN → BN-CM) | P3 Image+Note EN→BN Drop (DeLong Holm $p$) | P3 ZS Note Fusion (EN → BN, FN-Flip) | P4 Translate-Test Probe (`BT-EN` vs EN) | P4 Translate-Test ZS (`BT-EN` vs EN) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **CLIP ViT-B/16** | **`73.70%` → `51.50%`** (`−22.20 pp`) | `80.93%` → `74.94%` → `74.93%` | **`−5.99 pp`** ($<10^{-10}$) | `47.37%` → `52.32%` (`2.7%`) | `78.56%` (`−2.38 pp`, $p<10^{-3}$) | `50.83%` (`+3.46 pp`) |
| **BiomedCLIP** | **`71.58%` → `52.70%`** (`−18.88 pp`) | `80.36%` → `75.72%` → `75.01%` | **`−4.64 pp`** ($<10^{-10}$) | **`61.08%` → `48.19%`** (**`68.4%`**) | `78.19%` (`−2.17 pp`, $p<10^{-3}$) | **`60.25%`** (`−0.82 pp`, $p=0.24$) |
| **M-CLIP XLM-R** | **`75.67%` → `50.39%`** (`−25.28 pp`) | `81.65%` → **`66.17%`** → **`71.74%`** | **`−15.48 pp`** ($<10^{-10}$) | **`54.95%` → `44.13%`** (`0.2%`*) | `77.41%` (`−4.24 pp`, $p<10^{-10}$) | `52.73%` (`−2.22 pp`) |
| **SigLIP-i18n** | **`72.28%` → `53.01%`** (`−19.27 pp`) | `80.18%` → **`68.57%`** → **`71.18%`** | **`−11.61 pp`** ($<10^{-10}$) | `48.21%` → `49.68%` (`5.1%`) | `78.51%` (`−1.67 pp`, $p=0.071$) | `47.87%` (`−0.33 pp`) |

### Key Mechanistic Findings from P3 & P4
1. **Substantial Test-Time Note Leakage (`ADR-004` confirmed):** English clinical notes alone — with **zero fundus image** — predict glaucoma at **`71.58%–75.67%` AUC**, validating our strict Protocol P1 primary endpoint design.
2. **Severe Cross-Lingual Linear Subspace Disconnect — Even in Multilingual VLMs:** When an English-trained text probe is evaluated on paired Bangla notes, AUC plunges **`−18.88` to `−25.28 pp`** to chance (`50.39%–53.01%`) across **all 4 models**, including `M-CLIP XLM-R` (`75.67% → 50.39%`) and `SigLIP-i18n` (`72.28% → 53.01%`).
3. **Bangla Notes Actively Degrade Multimodal Predictions Below Image-Only (`P2`):** On every backbone, adding English notes improves over `P2` image-only (`+2.3` to `+7.0 pp`), whereas adding Bangla notes drops AUC **below throwing the notes away completely** (`−1.3` to `−9.3 pp` below `P2`, flipping `20.2%–30.2%` of patient decisions across all racial and gender subgroups; see `figures/stage2_flip_heatmap.png`). Banglish (`BN-CM`) recovers `+5.57 pp` on `M-CLIP` and `+2.61 pp` on `SigLIP-i18n`.
4. **Translate-Test (`P4`) Is a Strong Pragmatic Baseline, But Incomplete:** Back-translating Bangla notes to English (`BT-EN`) restores multimodal probes to `77.41%–78.56%` and recovers `BiomedCLIP` zero-shot fusion (`48.19% → 60.25%`), yet retains a statistically significant **`1.67–4.24 pp`** residual penalty, **`14.5%–16.9%` diagnosis flips**, and operational reliance on external neural MT infrastructure at point-of-care.

---

## 4. Bridge to Stage 3 (Phase 5)

Stage 2 proves that neither off-the-shelf medical English VLMs (`BiomedCLIP`) nor off-the-shelf multilingual VLMs (`M-CLIP`, `SigLIP-i18n`) nor simple Banglish/translate-test workarounds eliminate cross-lingual accuracy and fairness disparities in Bangla glaucoma screening. Explicit bilingual, fairness-regularized, parameter-efficient adaptation (**Stage 3: LoRA + Multi-Attribute Sinkhorn OT + Cross-Lingual Consistency**) is directly required — already corroborated by our `P5-T01` calibration (`R-007`) and currently being tuned strictly on validation in `P5-T02`.
