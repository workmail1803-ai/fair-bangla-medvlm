# DECISIONS.md: Methodology and Architecture Decision Records

> **Append only.** Never edit the substance of an accepted ADR. To change one, add a new ADR with `Supersedes: ADR-xxx` and set the old one's status to `SUPERSEDED by ADR-yyy`.
> Status values: `PROPOSED` (needs human approval) · `ACCEPTED` · `SUPERSEDED` · `REJECTED`.
> Agents: **do not re-argue ACCEPTED decisions.** Follow them.

Template:
```
## ADR-XXX: <title>
- Date: YYYY-MM-DD · Status: PROPOSED|ACCEPTED · Session: S-xxx · Related tasks: Px-Tyy
- Context: <why a decision was needed>
- Decision: <what we do>
- Consequences: <trade-offs, what it forbids or requires>
- Alternatives considered: <and why rejected>
```

---

## ADR-001: Paired counterfactual design
- Date: 2026-12-20 · Status: ACCEPTED · Session: S-002 · Related: all stages
- Context: we want to attribute changes in accuracy and fairness to **language alone**.
- Decision: every patient keeps the same SLO image, label, demographics and split across all language conditions. Only the text changes. All EN-vs-X comparisons are **paired** (same patients) and use paired tests (DeLong, McNemar, paired bootstrap).
- Consequences: we cannot study population shift (US images). This is stated as a scope limit.
- Alternatives: collecting Bangladeshi images (no public SLO data; out of scope for the timeline).

## ADR-002: The text field is the GPT-4 summary
- Date: 2026-12-20 · Status: ACCEPTED · Session: S-002 · Related: P3
- Context: raw notes average 146.6 words (p95 = 271); CLIP has a 77-token limit. FairCLIP trains on the GPT-4 summaries (mean 31.9 words).
- Decision: translate and train on `gpt4_summary`. Raw notes are not used, except in an optional appendix analysis.
- Consequences: comparable to FairCLIP; much less truncation; cheaper translation.

## ADR-003: Pre-registered primary endpoints and model-selection rule
- Date: 2026-12-20 · Status: **PROPOSED** (needs team + supervisor approval → P0-T04) · Session: S-002
- Decision:
  - **Primary endpoints:** test AUC and **race ES-AUC**, for EN and BN, under Protocol P1 (ADR-004). All other metrics, attributes and conditions are secondary.
  - **Model selection (validation only):** maximise the mean validation ES-AUC (over race, gender, ethnicity, language × EN/BN), subject to validation AUC ≥ plain_lora validation AUC − 1.0 point.
  - **Hypotheses H1–H4** and success criteria are as in `docs/THESIS_MASTER_PLAN.md` §3.
- Consequences: these may not change after any test-set evaluation of Stage 3 runs.

## ADR-004: Evaluation protocols. P1 (image-only zero-shot) is primary
- Date: 2026-12-20 · Status: ACCEPTED · Session: S-002 · Related: P1-T01, P4
- Context: our analysis (R-000) shows the notes carry label signal (negation phrases in 31.7% of negatives vs 15.2% of positives). The current code fuses the note into the test query (`fuse_note_weight=0.35`).
- Decision: **P1** image + prompt zero-shot (primary; no note at test time) · **P2** image-only linear probe (control) · **P3** image+note fusion/probe (secondary; always reported with a text-only leakage ceiling) · **P4** translate-test (baseline). Notes are allowed in **training** (contrastive supervision).
- Consequences: all previous evaluation code paths must default to P1 (P1-T01).

## ADR-005: FairCLIP reproduction protocol
- Date: 2026-12-20 · Status: ACCEPTED · Session: S-003 · Related tasks: P2-T01, P1-T04, P2-T03
- Context: Gate G0 requires reproducing FairCLIP (Luo et al., CVPR 2024) on Harvard-FairVLMed within ±2.0 points AUC and ES-AUC for CLIP ViT-B/16 before Stage 2/3 conclusions can be trusted.
- Sources verified directly:
  - Paper PDF: `https://openaccess.thecvf.com/content/CVPR2024/papers/Luo_FairCLIP_Harnessing_Fairness_in_Vision-Language_Learning_CVPR_2024_paper.pdf` (Sec. 4–5, pp. 12293–12295, Tables 2–3)
  - Official repo: `https://github.com/Harvard-Ophthalmology-AI-Lab/FairCLIP` (`FairCLIP/scripts/finetune_FairCLIP.sh`, `FairCLIP/scripts/finetune_CLIP.sh`, `FairCLIP/finetune_FairCLIP.py`, `FairCLIP/src/modules.py`)
- Decision (exact FairCLIP protocol & known code discrepancies):
  - **Backbone:** OpenAI CLIP `ViT-B/16` (also `ViT-L/14` in Table 3).
  - **Training text field:** GPT-4 summarized English notes (`gpt-4_summarized_notes.csv`, `gpt4_summary`), truncated to 77 CLIP tokens; **no glaucoma labels used in training** (image–note contrastive learning only).
  - **Zero-shot evaluation prompts (exact verbatim from `FairCLIP/src/modules.py`):**
    - Negative: `'A photo of non-glaucoma'`
    - Positive: `'A photo of glaucoma'`
    - Probabilities: `softmax(logits_per_image)` over `[neg, pos]`; **image + prompt only at test time** (matches our Protocol P1).
  - **Training hyperparameters (`finetune_FairCLIP.sh` / `finetune_FairCLIP.py`):**
    - `epochs = 10`, `batch_size = 32`, `lr = 1e-5`, `weight_decay = 6e-5`, optimizer `Adam(betas=(0.1, 0.1), eps=1e-6)` updating both vision and text encoders (`full_ft`).
    - Sinkhorn OT: `geomloss.SamplesLoss(loss="sinkhorn", p=2, blur=1e-6)`, `lambda_fairloss = 1e-6`, `batchsize_fairloss = 32` drawn from per-group endless dataloaders for **one attribute at a time** (`race` | `gender` | `ethnicity` | `language`), excluding `Unknown (-1)` groups (`groups_in_attrs = [3, 2, 2, 3]`).
  - **Metrics (`FairCLIP/src/modules.py`):** overall AUC, `ES-AUC = AUC / (1 + sum_g |AUC - AUC_g|)` (with `alpha=1`), group-wise AUC, DPD and DEOdds at threshold `0.5`.
  - **Critical official-code discrepancies (confirming Bakker et al., 2025):**
    1. Official `finetune_FairCLIP.py` evaluates `test_dataloader` every epoch and saves the checkpoint by `best_auc` on **test** (test-set selection leakage). **We forbid this** (ADR-003): our `fairclip_repro` selects strictly on **validation**.
    2. Official code computes `similarity = logits_per_image @ logits_per_text.T` (N×N logit-matrix product) and divides only `correlations_with_group` by its sum. Our `fairclip_repro` uses clean diagonal image–text similarities (matching paper Eq. 1–2, like AFairCLIP), and we will document any G0 delta in `docs/reports/G0_reproduction.md`.
    3. Notice in Table 3 that "CLIP (ViT-B/16)" is **medical-domain fine-tuned CLIP** (fine-tuned on image+GPT-4-note pairs without OT, 3 seeds), NOT unfine-tuned off-the-shelf OpenAI CLIP.
  - **Published Table 3 targets (CLIP ViT-B/16 & FairCLIP ViT-B/16, all 4 attributes):** registered in `RESULTS_REGISTRY.md` as `R-001` (`EXTERNAL`). G0 tolerance: ±2.0 points AUC and ES-AUC.
- Consequences: `P1-T04` (`fairclip_repro`) must train on EN notes only with single-attribute OT, `en_fairclip` prompts, and validation-only selection; P2-T03 compares 3-seed results against `R-001`.
- Alternatives considered: copying official test-set checkpoint selection (rejected: violates scientific integrity rule §4.4 and ADR-003).

## ADR-006: Fairness metric priorities
- Date: 2026-12-20 · Status: ACCEPTED · Session: S-002
- Context: glaucoma prevalence differs by race (Black 64.9%, White 47.9%, Asian 48.7%; R-000). Demographic parity would force equal positive rates despite different base rates.
- Decision: optimise and headline **ES-AUC**, **DEOdds**, and **group FNR** (missed glaucoma is the clinical harm). DPD is reported for completeness and comparability with FairCLIP, but it is **not** a target, and we argue against it in the thesis.

## ADR-007: The motivation statistic must be verified
- Date: 2026-12-20 · Status: ACCEPTED · Session: S-002 · Related: P1-T16, P8-T02
- Context: the README claims "over 98% of glaucoma patients in Bangladesh are undiagnosed" without a source.
- Decision: do not use "98%" unless its primary source is found and verified. Safe candidates: Rahman et al., *Br J Ophthalmol* 2004 (Dhaka division, age ≥40: definite glaucoma 2.1%, definite + probable 3.1%; POAG ≈ 75%), and the Bangladesh Glaucoma Society estimate (about 2M patients, about 200k under care). **Verify both before use (P8-T02).**

## ADR-008: Language conditions
- Date: 2026-12-20 · Status: ACCEPTED · Session: S-002 · Related: P1-T10, P3
- Decision: four text conditions per patient: **EN** (original), **BN** (glossary-guided dual NMT), **BN-CM** (BN with glossary terms kept in English, reflecting real Bangladeshi clinical writing), **BT-EN** (back-translation, used for translate-test). Optional: **BN-NATIVE** (100 human-written notes, P3-T10).

## ADR-009: Backbones
- Date: 2026-12-20 · Status: ACCEPTED · Session: S-002 · Related: P1-T13, P4, P5
- Decision: Stage 2 uses CLIP ViT-B/16 (OpenAI), BiomedCLIP, M-CLIP XLM-R + ViT-B/32 (LAION-5B), and SigLIP ViT-B/16 i18n. Stage 3 training uses **CLIP ViT-B/16 (primary)** and **M-CLIP XLM-R (secondary)** only, for compute reasons.

## ADR-010: Statistical conventions
- Date: 2026-12-20 · Status: ACCEPTED · Session: S-002
- Decision: seeds {42, 123, 2026} for every trained method (1 seed allowed for rank/placement sweeps and the λ grid); 1,000 bootstrap resamples, 95% percentile CIs; Holm–Bonferroni within each family of tests; thresholds by Youden's J on validation; groups with < 50 test positives marked `†`, with no claims made.

## ADR-011: Data licence handling
- Date: 2026-12-20 · Status: ACCEPTED · Session: S-002 · Related: P9-T03
- Decision: Harvard-FairVLMed (CC BY-NC-ND 4.0) and **all derived text (translations)** stay private: git-ignored, private Drive only. We release code, configs, glossary, and LoRA adapters only. Translated notes are released only with written permission from the dataset authors.

## ADR-012: Compute and agent workflow
- Date: 2026-12-20 · Status: ACCEPTED · Session: S-002
- Decision: GPU work runs on Google Colab via the `colab` CLI (`scripts/colab_launch.ps1`; T4 default). The local machine is for editing and stdlib scripts. State is carried between AI sessions by `AGENTS.md` + `docs/agent/*` + `scripts/thesis_status.py`. Budget: about 55–65 T4 GPU-hours (to be recalibrated in P5-T01).

## ADR-013: Cross-backbone LoRA placement and adapter capacity accounting
- Date: 2026-12-20 · Status: ACCEPTED · Session: S-003 · Related tasks: P1-T06, P5-T05, P6-T02
- Context: Hugging Face `CLIPModel` (`openai/clip-vit-base-patch16`) exposes separate `q_proj`, `k_proj`, `v_proj`, `out_proj` `nn.Linear` modules in both encoders (12 layers × 4 = 48 vision + 48 text = 96 targets; ~0.65% trainable at `r=8`). In contrast, `open_clip` `xlm-roberta-base-ViT-B-32` uses `visual.transformer.resblocks.*` with fused `nn.MultiheadAttention.in_proj_weight` (not an `nn.Linear`, leaving only `out_proj` in attention) on the vision side, and Hugging Face XLM-RoBERTa (`text.transformer.encoder.layer.*.attention.self.{query,key,value}`) on the text side. Previously, `"transformer."` in `visual.transformer.*` misclassified vision layers as text, breaking `vision_only` placement.
- Decision:
  1. `classify_encoder_module` checks vision prefixes (`vision_model`, `visual`, `visual_projection`) **strictly before** generic `transformer` tokens so `visual.transformer.*` is always classified as `vision`.
  2. When an encoder uses fused `MultiheadAttention` without explicit Q/K/V `nn.Linear` modules (OpenCLIP ViT), LoRA adapts `out_proj`, `c_fc`, and `c_proj` (`include_mlp_for_fused_attn=True`) so the vision adapter retains comparable representational capacity (~36 Linear targets across 12 blocks) rather than adapting only 12 `out_proj` layers.
  3. Every run logs exact `trainable_params_by_encoder` (`vision`, `text`, `other`) in `RunTelemetry` so cross-backbone comparisons in Chapter 6 transparently report exact parameter budgets.
- Consequences: `vision_only`, `text_only`, and `both` placements work reliably on both `hf_clip` and `open_clip`; capacity differences between ViT-B/16 and XLM-R-ViT-B/32 are explicitly reported rather than hidden.
- Alternatives considered: adapting only `out_proj` on OpenCLIP vision (rejected: 4× fewer adapted weights than HF CLIP vision, confounding backbone comparisons) or monkey-patching PyTorch `MultiheadAttention` (rejected: brittle across `open_clip` / `peft` upgrades).

## ADR-014: Native Bangla speaker sign-off on meaning-equivalent prompt ensembles (H3 / P1-T02)
- Date: 2026-12-20 · Status: ACCEPTED · Session: S-004 · Related tasks: P1-T02, P1-T15
- Context: `P1-T02` required a native Bangla speaker on the thesis team to verify semantic equivalence across all 6 paired EN / BN / BN-CM prompt templates in `configs/prompts.yaml` before freezing the prompts and passing Gate `G-P1`.
- Decision: All 6 positive/negative prompt pairs in `configs/prompts.yaml` (`en`, `bn`, `bn_cm`) plus the verbatim FairCLIP reproduction pair (`en_fairclip`) were reviewed and explicitly approved by a native Bangla speaker on the thesis team (2026-12-20, Session S-004). `configs/prompts.yaml` is now frozen for Stage 2 and Stage 3 Protocol P1 evaluations.
- Consequences: `P1-T02` and `P1-T15` are marked `DONE`, and Gate `G-P1` is `PASSED`, unblocking Phase 2 (`P2-T03` FairCLIP reproduction). Any future prompt modification requires a superseding ADR.
- Alternatives considered: leaving prompts unfrozen during evaluation (rejected: confounds cross-lingual comparisons).
