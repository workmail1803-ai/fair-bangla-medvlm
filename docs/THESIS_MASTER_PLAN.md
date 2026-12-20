# Thesis Master Plan — *Fair for Whom?*

> **For AI agents and teammates:** this is the *scientific* plan. The *execution* system lives in [AGENTS.md](../AGENTS.md) (rules), [docs/agent/STATE.md](agent/STATE.md) (current state), and [docs/agent/TASKS.md](agent/TASKS.md) (every task with its Definition of Done). Run `python scripts/thesis_status.py` to see where the project stands. Change this plan only through an ADR in [DECISIONS.md](agent/DECISIONS.md).
### Language-Inclusive Fairness in Medical Vision-Language Models: A Bangla Glaucoma Case Study

> **The one-line hook for the professors:**
> **"Same eye. Same disease. Same patient. Only the language of the note changes. Does the AI's diagnosis and its fairness change too?"**

Brac University CSE · Supervisor: Dr. Md. Ashraful Alam (CVIS Lab)
Apurbo Kumar Bhaket · Mehedi Zaman Sami · Nafis Hossain Momen · Tasmim Ratri

---

## 0. The 30-second pitch

Medical VLM fairness benchmarks such as **FairCLIP / Harvard-FairVLMed (CVPR 2024)** check fairness across race, gender, ethnicity and *preferred language*, but every clinical note is still in **English**. In their setup, language is just a **tag** on the patient, never a real change in the text. We build the first **paired counterfactual benchmark**: the same 10,000 SLO fundus images and labels, with notes in **English, Bangla, and code-mixed Bangla**. Language becomes the **only** variable that changes. We use it to:

1. **Measure** how much accuracy *and fairness* break when the language shifts (RQ1–RQ2).
2. **Fix it** with a debiasing method that trains **under 1% of the parameters** and runs on one free Colab T4 GPU: LoRA + multi-attribute Sinkhorn optimal transport + cross-lingual consistency (RQ3).

---

## 1. Where we stand today (status backed by files in the repo)

| Component | Status | Evidence in repo |
| :--- | :---: | :--- |
| Harvard-FairVLMed dataset (10,000 patients: 7,000 / 1,000 / 2,000 split) | ✅ Downloaded and checked | `data/raw/Harvard-FairVLMed/` (all 10,000 `.npz` files counted) |
| EN→BN ophthalmology glossary | ✅ 33 terms | [glaucoma_en_bn.json](file:///d:/Thesis/data/glossary/glaucoma_en_bn.json) |
| Stage 1 translation pipeline (BanglaT5 + NLLB-200 + back-translation + token report) | ✅ Code written · ⏳ not run on real data yet | [pipeline.py](file:///d:/Thesis/src/fair_bangla_vlm/translation/pipeline.py) |
| Stage 2 audit (zero-shot + linear probe + DeLong/McNemar/bootstrap/Holm) | ✅ Code written · ⏳ not run | [runner.py](file:///d:/Thesis/src/fair_bangla_vlm/evaluation/runner.py), [stats.py](file:///d:/Thesis/src/fair_bangla_vlm/evaluation/stats.py) |
| Stage 3 method + 5 baselines + 2 ablations | ✅ Code written · ✅ end-to-end smoke test passes | [objectives.py](file:///d:/Thesis/src/fair_bangla_vlm/losses/objectives.py), [results.json](file:///d:/Thesis/outputs/stage3/proposed_hf_clip_r8_both_seed42/results.json) |
| LoRA efficiency | ✅ **983,040 / 150.6M trainable = 0.65%** (measured) | same `results.json` → `telemetry` |
| One-command Colab GPU launcher, unit tests, configs | ✅ | [colab_launch.ps1](file:///d:/Thesis/scripts/colab_launch.ps1), [tests](file:///d:/Thesis/tests/test_metrics_and_losses.py) |

> [!CAUTION]
> The numbers in `outputs/stage3/.../results.json` come from a **CPU smoke test on synthetic images (64 train / 24 test)**. They only prove that the pipeline runs end to end. **Never put them on a slide as results.** A sharp examiner will see `n=24` and `device: CPU` right away. Slide 1 of the Q&A must not be "are these real?"

**Our real data analysis so far** (computed from `data_summary.csv`). These numbers are already presentable and they shape the whole design:

| Fact | Value | Why it matters |
| :--- | :--- | :--- |
| Glaucoma prevalence | 50.5% (5,048 / 10,000) | Balanced classes, so AUC is meaningful |
| Race | White 76.9% · Black 14.9% · Asian 8.2% | Strong imbalance, so group fairness matters |
| **Prevalence by race** | **Black 64.9%** vs White 47.9% vs Asian 48.7% | Base rates differ, so **demographic parity is the wrong target**. We prioritise equalized odds and FNR (see Q&A) |
| Test-set minority sizes | Asian 158 · Black 305 · Hispanic 76 · **Spanish 31 · Other-language 11** | Small groups get wide CIs. We report CIs and flag underpowered groups |
| Note length | Raw notes: 146.6 words on average (p95 = 271) · **GPT-4 summaries: 31.9 words** (p95 = 53) | We translate the **summaries**, as FairCLIP does, because CLIP has a 77-token limit |
| "glaucom" appears in summaries | **~99% of both classes** | A keyword alone does not leak the label… |
| Negation phrases ("no glaucoma", "ruled out", …) | **31.7% of negatives vs 15.2% of positives** | …but phrasing does, so **notes carry label signal**. This drives our leakage controls (§5.2) |
| De-identification placeholders | `PERSON` in 7,669 notes, `DATE_TIME` in 8,792, `LOCATION` in 3,590 | Already de-identified. The translator must keep the placeholders intact |

---

## 2. Problem, gap, and why it matters

```mermaid
flowchart LR
    A["Glaucoma: leading cause of irreversible blindness"] --> B["Bangladesh: about 2M patients, only about 10% treated (BGS)"]
    B --> C["Scalable screening needed: VLMs such as CLIP"]
    C --> D["Fairness benchmarks exist: FairCLIP / FairVLMed"]
    D --> E{"Gap: notes are only English. Language is just a demographic tag"}
    E --> F["Unknown: does a language shift break accuracy AND fairness?"]
    F --> G["Our thesis: paired EN / BN / code-mixed counterfactual audit + efficient fix"]
```

**Three gaps we close:**
1. **Benchmark gap:** no paired, quality-controlled Bangla medical vision-language fairness benchmark exists.
2. **Measurement gap:** fairness is measured *within* one language, never *across* a language shift on the **same patients**.
3. **Method gap:** FairCLIP-style OT debiasing has only been studied in English. Low-resource labs need methods that fit on one GPU.

> [!IMPORTANT]
> **Check the motivation statistic before presenting.** The README says *"over 98% of glaucoma patients in Bangladesh are undiagnosed."* Examiners **will** ask for the source. The safe, citable versions are: Rahman et al., *Br J Ophthalmol* 2004 (2.1% definite and 3.1% definite+probable glaucoma in people aged 40+, Dhaka division; POAG ≈ 75%), and the Bangladesh Glaucoma Society estimate of about 2M patients with about 200k under care (**about 90% untreated**). Use "98%" only if you have the exact primary paper and page in hand.

---

## 3. Research questions and pre-registered hypotheses

Pre-registering hypotheses and primary endpoints **before** the real runs is the best protection against the *"you cherry-picked metrics"* attack. Freeze this table in the thesis proposal.

| RQ | Hypothesis (falsifiable) | Primary test | Success criterion | If the result is null, the thesis still says… |
| :--- | :--- | :--- | :--- | :--- |
| **RQ1** Can we build a faithful paired Bangla benchmark? | H1: Glossary-guided dual NMT reaches acceptable clinical fidelity | Human MQM-lite review (n = 200, 2 raters) | Cohen's κ ≥ 0.60; critical-error rate (negation flip, wrong number, wrong laterality) < 5% | "Generic MT is unsafe for clinical text. Here is the error taxonomy" (still a contribution) |
| **RQ2a** Does a language shift hurt accuracy? | H2a: AUC(BN) < AUC(EN) for English CLIP; the gap is smaller but still present for multilingual encoders | Paired **DeLong** test on identical test patients | p < 0.05 after Holm correction | "Multilingual encoders are language-robust for this task" (a positive deployment finding) |
| **RQ2b** Does a language shift hurt **fairness** non-uniformly? | H2b: ES-AUC drops more than AUC, i.e. **minority groups lose more** | Bootstrap CI of the difference-in-differences ΔAUC(group) − ΔAUC(overall) | 95% CI excludes 0 for at least one attribute | "The language shift is demographically neutral" (also important to know) |
| **RQ3** Can parameter-efficient training reduce both gaps? | H3: The proposed method beats plain LoRA and a FairCLIP reproduction on **ES-AUC** and **flip rate**, losing at most 1.0 AUC point | Paired bootstrap of ΔES-AUC (method vs baseline) × 3 seeds | Mean ΔES-AUC > 0 with CI excluding 0; AUC non-inferior within a 1.0-point margin | Ablations show which term helps or hurts, so we can say *why* |
| **RQ3b** Does each loss term matter? | H4: Removing OT hurts demographic fairness; removing CL hurts the cross-lingual gap | Ablation table, 3 seeds | Directionally consistent across seeds | Honest negative ablation |

**Primary endpoints (fixed in advance):** test-set **AUC** and **race ES-AUC**, in EN and BN, using **image-only zero-shot (Protocol P1)**. Everything else is a secondary endpoint and is labelled as such.

---

## 4. Contributions (what goes on the "Our contributions" slide)

| # | Contribution | Why it is new |
| :--- | :--- | :--- |
| **C1** | **BanglaFairVLMed**: 10,000 paired EN / BN / code-mixed glaucoma notes with a QC funnel and a human-verified subset | First paired Bangla medical vision-language fairness benchmark |
| **C2** | **Counterfactual language audit** with two new patient-level metrics: the **Counterfactual Language Flip Rate (CLFR)** and the **Tokenization Tax** | Fairness measured *across* languages on the same patients, not *within* one |
| **C3** | **LoRA + multi-attribute Sinkhorn OT + cross-lingual consistency**, training 0.65% of the parameters | First to combine demographic **and** language invariance in one PEFT objective |
| **C4** | An **open toolkit that fits a student budget**: one T4 GPU, one command, a GPU-hours log | Reproducible fairness research for low-resource labs |

---

## 5. Study design

### 5.0 The core idea: a counterfactual paired design

```mermaid
flowchart TD
    P["Patient i: one SLO fundus image, label y, race, gender, ethnicity, language"] --> EN["English note (original GPT-4 summary)"]
    P --> BN["Bangla note (glossary-guided NMT)"]
    P --> CM["Code-mixed note (Bangla + English medical terms)"]
    BN --> BT["Back-translated English (translate-test baseline)"]
    EN --> M["Same model, same image"]
    BN --> M
    CM --> M
    BT --> M
    M --> O["Compare predictions per patient: AUC, ES-AUC, FNR, Flip Rate"]
```

> [!TIP]
> **Why this is the "WOW" point:** the image, label and demographics stay exactly the same, so **any** change in prediction is caused by language alone. That is a controlled experiment, not a correlation. It also lets us use **paired** statistics (DeLong, McNemar), which have far more power than unpaired comparisons.

### 5.1 Stage 1: building the benchmark (RQ1)

**What gets translated:** the **GPT-4 summaries** (about 32 words), the same text FairCLIP trains on. The raw notes (about 147 words) would be truncated anyway.

**Language conditions:**

| Condition | How it is built | Why examiners will like it |
| :--- | :--- | :--- |
| `EN` | Original | Reference |
| `BN` | BanglaT5-NMT vs NLLB-200, choosing per note the candidate with the higher glossary + number adherence | Pure Bangla, which stresses the encoder |
| `BN-CM` **(new)** | `BN` with glossary terms put back in English (e.g., "রোগীর **cup-to-disc ratio** ০.৮") | **This is how Bangladeshi clinicians actually write.** It answers "nobody writes pure Bangla in clinics" |
| `BT-EN` | Back-translation of `BN` into English | Free **translate-test** baseline, already produced by the pipeline |

**The QC funnel (each layer catches a different failure):**

```mermaid
flowchart LR
    A["10,000 EN summaries"] --> B["Placeholder protection: PERSON, DATE_TIME, numbers"]
    B --> C["Dual NMT + glossary selection"]
    C --> D["Automatic QC: chrF++ and LaBSE on back-translation, number match, NEGATION match, laterality match"]
    D --> E["Flagged notes: re-translate or fix by hand"]
    D --> F["Stratified human review: n=200, 2 bilingual raters, MQM-lite"]
    F --> G["Accept if kappa at least 0.6 and critical errors under 5%"]
```

- **Negation preservation check (critical, and a strong defence point):** count negation cues in EN (*no, not, without, denies, ruled out*) and in BN (*না, নেই, নয়, বিহীন, ছাড়া*). A dropped negation turns "no glaucoma" into "glaucoma", which is the worst possible clinical error. Report the mismatch rate.
- **Human review:** stratify by label × race × automatic-QC flag. Use at least one medically trained rater (an MBBS student or optometrist). Error categories: *Terminology · Number · Negation · Laterality (OD/OS) · Omission · Fluency*.
- **Tokenization Tax report:** tokens per word and the % of each note that fits inside 77 tokens, for each tokenizer (CLIP-BPE vs XLM-R vs SigLIP-i18n). *Expected finding:* CLIP's byte-level BPE breaks Bangla script into many more tokens, so English CLIP "sees" only a fraction of each Bangla note. **We measure this; we do not assume it.**

### 5.2 Stage 2: the language-shift fairness audit (RQ2)

**Backbones (a deliberate spread, not a random one):**

| Backbone | Text side | Role in the argument |
| :--- | :--- | :--- |
| CLIP ViT-B/16 (OpenAI) | English BPE | FairCLIP's backbone, the **reproduction anchor** |
| BiomedCLIP *(cheap add-on)* | English, medical | "Does medical pretraining help?" (EN-only reference) |
| M-CLIP XLM-R + ViT-B/32 (LAION-5B) | Multilingual, includes Bengali | "Does multilingual pretraining fix it?" |
| SigLIP ViT-B/16 i18n *(recommended add-on)* | Multilingual | A second multilingual family, so the conclusion does not rest on one model |

**Evaluation protocols. Separating these is the most important defence point:**

| Protocol | Input at test time | Language enters via | Status |
| :--- | :--- | :--- | :--- |
| **P1 Image + prompt zero-shot** | Image only, scored against EN/BN prompts | Prompts | **PRIMARY**: realistic screening, no note leakage |
| P2 Image-only linear probe | Image embedding | Nothing (control) | Control: should show **zero** language gap |
| P3 Image + note fusion / probe | Image + clinical note | Notes | Secondary, reported **with** a text-only leakage probe |
| P4 Translate-test | BN note back-translated to EN | Back-translation | Strong baseline examiners will ask for |

> [!WARNING]
> Our data analysis shows that notes carry label signal through phrasing (negations: 31.7% vs 15.2%). Any protocol that feeds the note at test time can partly "read the answer". So P1 is primary, and for P3 we always also report a **text-only probe AUC** as the leakage ceiling.

**Metrics:**
- Accuracy: AUC, sensitivity, **FNR** (missed glaucoma is the clinical harm).
- Group fairness: **ES-AUC** (FairCLIP's measure), **DEOdds**, group-wise FNR, and DPD *(reported but not optimised, because base rates differ)*.
- Cross-lingual (ours):
  - **CLFR (Counterfactual Language Flip Rate):** the % of patients whose binary decision changes when only the language changes, **broken down by race, gender, ethnicity and language**. Slide headline example: *"N of 2,000 patients would get a different diagnosis just because the note was in Bangla, and that rate is X× higher for Black patients."*
  - Cross-lingual κ, and the **missed-glaucoma cases per 1,000 screened** by language × race.

### 5.3 Stage 3: parameter-efficient debiasing (RQ3)

$$
\mathcal{L} = \underbrace{\mathcal{L}_{\text{CLIP}}^{\text{EN}+\text{BN}}}_{\text{alignment}} + \lambda_{\text{OT}} \underbrace{\sum_{a \in \mathcal{A}} \frac{1}{|G_a|}\sum_{g \in G_a} S_{\varepsilon}(P, P_g)}_{\text{distribution-level fairness}} + \lambda_{\text{CL}} \underbrace{\frac{1}{N}\sum_{i=1}^{N}\left(1-\cos(\mathbf{t}_i^{\text{en}}, \mathbf{t}_i^{\text{bn}})\right)}_{\text{instance-level language invariance}}
$$

**How to explain it in one sentence:** *the first term learns the task, the second makes score distributions match across demographic and language groups, and the third makes each patient's Bangla note mean the same thing as their English note.* That gives three levels of invariance: **task, group, and individual.**

**Baselines (each one answers a specific examiner question):**

| Method | Answers the question… |
| :--- | :--- |
| Zero-shot (no training) | "Is training needed at all?" |
| **Translate-test** (BN→EN→CLIP) | "Why not just translate at inference?" |
| `full_ft` (ERM) | "Is LoRA worse than full fine-tuning?" |
| `plain_lora` | "Is the gain from LoRA or from your loss?" |
| **`fairclip_repro`** *(to add)*: English-only, OT on one attribute | "Do you beat the published method you build on?" |
| `gr_lora` (group reweighting) | "Is simple reweighting enough?" |
| `fair_lora` (loss-variance penalty) | "Why OT and not a variance penalty?" |
| `mi_lora` (adversarial / gradient reversal) | "Why not adversarial debiasing?" |

**Ablations:** `no_ot`, `no_cl`, OT on demographics only, OT on language only, LoRA rank ∈ {4, 8, 16, 32}, placement ∈ {both, vision, text}.

**Hyperparameter protocol:** grid λ_OT × λ_CL ∈ {0.01, 0.1, 1.0}², selected **only on validation** (pre-registered criterion: mean ES-AUC, with AUC ≥ plain_lora − 1.0). The test set is touched **once** per final configuration and seed.

### 5.4 Statistics plan

| Comparison | Test | Correction |
| :--- | :--- | :--- |
| EN vs BN, same model (overall) | Paired DeLong (AUC), McNemar (decisions) | — |
| EN vs BN per subgroup | Paired DeLong | Holm–Bonferroni |
| **Method A vs method B** *(to add)* | Paired bootstrap of ΔAUC and ΔES-AUC (1,000 resamples) + DeLong | Holm across baselines |
| Seed variance | Mean ± SD over seeds {42, 123, 2026} | — |
| Underpowered groups (n < 50 positives) | Report the CI and mark with † | No claims made |

### 5.5 Explainability (to show *why*, not just *what*)
- **Embedding leakage probes:** can a linear classifier recover race or language from the embeddings? Goal: language-probe AUC falls after CL training while the glaucoma probe stays high.
- **ViT Grad-CAM:** does the model look at the **optic disc / cup** for both languages? Show side-by-side heatmaps for flip cases.
- **Error case gallery:** 6 patients whose diagnosis flipped EN→BN, with their translations. This is very persuasive in a defence.

---

## 6. Experiment matrix and compute budget

| Block | Runs | Approx. T4 time* |
| :--- | :--- | :--- |
| Stage 1: translate 10k × 2 NMT + back-translation | 1 | 2–3 h |
| Stage 2: 4 backbones × 4 language conditions × 4 protocols (embedding extraction + probes) | ~16 extractions | 3–5 h |
| Stage 3 core: 2 backbones × 7 trained methods × 3 seeds | 42 | ~30–35 h |
| Ablations (CLIP B/16, 3 seeds) | 12 | ~9 h |
| Rank / placement sweep (1 seed) | 7 | ~5 h |
| λ grid search (validation only) | 9 | ~6 h |
| **Total** | **~87 runs** | **~55–65 GPU-hours** |

\*These are estimates. **Calibrate them after the first real run** (the telemetry already logs GPU-hours). Plan for roughly one month of Colab Pro, or ask the CVIS lab for GPU time. Log everything for the "efficiency" slide.

---

## 7. Fixes from the code audit (must be done before any real run)

I reviewed the code against the claims in the README. These issues would **invalidate results or be caught by examiners**:

| # | Issue | Where | Impact | Fix |
| :--- | :--- | :--- | :--- | :--- |
| 1 | **The clinical note is mixed into the test-time query** (`fuse_note_weight = 0.35` by default, and the trainer never overrides it) | [runner.py L95](file:///d:/Thesis/src/fair_bangla_vlm/evaluation/runner.py#L95), [trainer.py](file:///d:/Thesis/src/fair_bangla_vlm/training/trainer.py) | 🔴 **Label leakage**. Every "zero-shot" number so far also reads the note | Default to `0.0` (P1); add P3 as a separate, labelled protocol |
| 2 | **EN and BN prompts mean different things**: "A photo of glaucoma" vs "fundus photo of an eye with glaucoma" | [stage2_eval.yaml L13-L19](file:///d:/Thesis/configs/stage2_eval.yaml#L13-L19), [stage3_lora_ot.yaml L45-L51](file:///d:/Thesis/configs/stage3_lora_ot.yaml#L45-L51) | 🔴 Confound: the gap could come from prompt content, not language | Use exact translation pairs + a prompt ensemble (5 templates per language, same meanings) |
| 3 | No **FairCLIP reproduction** baseline (`fairclip_plus` appears in the loss but not in the CLI choices) | [objectives.py L150](file:///d:/Thesis/src/fair_bangla_vlm/losses/objectives.py#L150), [run_stage3_train.py L39](file:///d:/Thesis/scripts/run_stage3_train.py#L39) | 🔴 Without it there is no anchor to published numbers (CLIP B/16 race: AUC ≈ 67.8, ES-AUC ≈ 61.7, to be checked against FairCLIP Table 3) | Add `fairclip_repro`; **Gate G0**: reproduce within ±2 AUC |
| 4 | OT is computed **per micro-batch**, so gradient accumulation does not enlarge the OT sample; Asian patients ≈ 2–3 per batch of 32 | [sinkhorn.py](file:///d:/Thesis/src/fair_bangla_vlm/losses/sinkhorn.py) + trainer | 🟠 Noisy or empty OT groups for minorities | Use a **group-stratified batch sampler** (at least k samples per race group per batch) |
| 5 | With `open_clip`, `vision_only` placement matches nothing, because `visual.transformer.*` also contains `"transformer."`; fused QKV means only `out_proj` gets an adapter | [lora_adapter.py L25-L33](file:///d:/Thesis/src/fair_bangla_vlm/models/lora_adapter.py#L25-L33) | 🟠 Placement ablation is broken for M-CLIP; adapter capacity differs between backbones | Fix the name matching; report trainable parameters per backbone |
| 6 | No **method-vs-method** significance tests (only EN vs BN) | [runner.py](file:///d:/Thesis/src/fair_bangla_vlm/evaluation/runner.py) | 🟠 "Is your gain significant?" has no answer | Add paired bootstrap + DeLong between methods |
| 7 | Back-translation QC uses only lexical token F1 | [pipeline.py L54-L67](file:///d:/Thesis/src/fair_bangla_vlm/translation/pipeline.py#L54-L67) | 🟡 A weak QC claim | Add chrF++, LaBSE cosine, and **negation / number / laterality checks** |
| 8 | Placeholders (`PERSON`, `DATE_TIME`) and numbers may get translated or garbled | Stage 1 | 🟡 Noise and possible PII artefacts | Protect them with sentinel tokens before MT and restore after |
| 9 | Smoke-test outputs sit in `outputs/` next to future real outputs | `outputs/stage3/` | 🟡 Risk of presenting synthetic numbers | Move them to `outputs/_smoke/` and keep them out of thesis tables |

---

## 8. Threats to validity and how we handle each one

| Threat | Mitigation |
| :--- | :--- |
| **Machine-translated text, not natively written Bangla** | Human-verified subset; code-mixed condition; *optional:* 100 notes rewritten by Bangladeshi medical students as a "native" test set |
| Images are US SLO scans, not Bangladeshi patients | Stated as a scope choice: we isolate **language** shift, keeping population constant. Population shift is future work |
| Notes leak the label | P1 is primary; text-only leakage probe; negation analysis |
| Tiny subgroups (Spanish n = 31) | Bootstrap CIs, † markers, no claims about underpowered groups |
| Multiple comparisons | Pre-registered primary endpoints + Holm–Bonferroni |
| Seed luck | 3 seeds, mean ± SD |
| Overfitting to validation | Test set touched once; selection criterion fixed in advance |
| Licence (CC BY-NC-ND 4.0: **No Derivatives**) | Release code + glossary + scripts so others can regenerate the translations; ask the Harvard lab before releasing translated notes |

---

## 9. Defence question bank (the "question-proof" section)

**On motivation and scope**
1. **"Clinicians in Bangladesh write notes in English. Why Bangla?"** → Screening at scale relies on community health workers, telemedicine and patient-facing tools that work in Bangla. Real clinic notes are **code-mixed**, which is exactly why we added the `BN-CM` condition. We also test Bangla *prompts*, which matter even with English notes.
2. **"Your images are American. How does this help Bangladesh?"** → On purpose. Keeping images fixed lets us isolate language as the only variable (a counterfactual design). Population shift is a separate question that we list as future work.
3. **"Where does the 98% undiagnosed figure come from?"** → Rahman et al. 2004 (BJO) and the BGS (about 2M patients, about 10% treated). *(Use the verified figure; see §2.)*

**On data and translation**
4. **"How do you know the translation is correct?"** → Four layers: glossary-guided dual NMT → automatic QC (chrF++, LaBSE, number / negation / laterality checks) → human MQM review with κ → critical-error rate reported.
5. **"What if the translation flips 'no glaucoma' into 'glaucoma'?"** → We check negation preservation automatically on all 10,000 notes and report the rate. Flagged notes are fixed.
6. **"Isn't your whole Bangla set just 'translationese'?"** → Partly, and we say so. The human-verified subset and the code-mixed condition limit this, and a natively written subset is a stretch goal.
7. **"Why translate GPT-4 summaries and not the raw notes?"** → FairCLIP trains on the summaries because of CLIP's 77-token limit. Raw notes average 147 words (p95 = 271) and would be truncated.

**On methodology**
8. **"Of course English CLIP fails on Bangla. Isn't that trivial?"** → The accuracy drop is expected. What we test is whether **fairness** degrades **unevenly** (H2b), and whether *multilingual* encoders, which should handle Bangla, still do. We also quantify *why* with the Tokenization Tax.
9. **"Can the model read the diagnosis from the note?"** → Yes, partly (negation phrasing). So our **primary** protocol is image-only zero-shot, and for note-based protocols we report a text-only leakage ceiling.
10. **"Why not translate Bangla into English at test time?"** → That is our Translate-test baseline (P4). We report it.
11. **"Why OT and not adversarial training or reweighting?"** → We compare against all three (`mi_lora`, `gr_lora`, `fair_lora`). OT matches whole score **distributions**, not just means, and it is what FairCLIP uses, so the comparison is fair.
12. **"Why is 'note language' an OT group when every patient appears in both languages?"** → OT on language matches the *distribution* of EN-view and BN-view scores, while the CL term matches each patient's two views (*instance level*). The ablation shows each adds something.
13. **"Why LoRA?"** → It trains 0.65% of the parameters (measured), fits on a T4, and keeps the pretrained knowledge. `full_ft` is our comparison point.
14. **"How did you pick λ?"** → A grid search on **validation only**, with the selection rule fixed in advance. The test set was used once.
15. **"Does gradient accumulation help OT?"** → No, and we know that. OT is computed per micro-batch, so we use a group-stratified sampler to guarantee minority samples in every batch.

**On metrics and statistics**
16. **"Why not demographic parity?"** → Glaucoma prevalence is 64.9% in Black patients vs 47.9% in White patients. Forcing equal positive rates would **under-diagnose Black patients**. We prioritise equalized odds and FNR.
17. **"Is the improvement significant?"** → Paired bootstrap + DeLong between methods, 3 seeds, Holm-corrected.
18. **"Your Spanish test group has 31 patients."** → Correct. We report its CI, mark it †, and make no claim about it.
19. **"What is ES-AUC?"** → FairCLIP's measure: AUC / (1 + Σ|AUC − AUC_g|). It penalises any group gap while rewarding accuracy.
20. **"Did you reproduce FairCLIP first?"** → Yes, Gate G0 (within ±2 AUC of the published values) comes before any new experiment.

**On impact and ethics**
21. **"Is this a medical device?"** → No. It is research only, with an explicit disclaimer.
22. **"Can you share the Bangla dataset?"** → The ND licence restricts derivatives. We release the pipeline so others can regenerate it, and we are asking the dataset authors for permission.
23. **"Why not GPT-4o / MedGemma / Qwen-VL?"** → Dual-encoder CLIP models are what screening-scale, edge-deployable systems use, and they are FairCLIP's setting. *Stretch:* zero-shot an open VLM on 500 patients in EN vs BN as an external check.
24. **"What if your method doesn't win?"** → Every hypothesis has a stated null-result meaning (§3). The benchmark (C1) and the audit (C2) stand regardless of the outcome of C3.

---

## 10. Timeline and milestone gates
*(Assumes work starts Mon 21 Dec 2026. Shift the dates to match the Brac thesis calendar.)*

| Week | Dates | Work | Gate / deliverable |
| :--- | :--- | :--- | :--- |
| W1 | 21–27 Dec | Code-audit fixes #1–#3, #9; prompt ensembles | — |
| W2 | 28 Dec–3 Jan | FairCLIP reproduction (EN, CLIP B/16) | 🚦 **G0: reproduce within ±2 AUC** |
| W3–W4 | 4–17 Jan | Stage 1 on all 10k + BN-CM + automatic QC; human review sheets out | Tokenization Tax report |
| W5 | 18–24 Jan | Human review done; fix flagged notes | 🚦 **G1: κ ≥ 0.6, critical errors < 5%** |
| W6–W7 | 25 Jan–7 Feb | Stage 2 audit (4 backbones × 4 conditions × 4 protocols) | 🚦 **G2: RQ2 answered** (gap confirmed or null documented) |
| W8 | 8–14 Feb | Fixes #4–#6; λ grid on validation | Frozen final configs |
| W9–W11 | 15 Feb–7 Mar | Stage 3 core: methods × 2 backbones × 3 seeds | Main results table |
| W12 | 8–14 Mar | Ablations, rank/placement, explainability | Ablation table, Grad-CAM gallery |
| W13 | 15–21 Mar | Statistics, figures, Pareto plots | All figures final |
| W14–W15 | 22 Mar–4 Apr | Writing + internal review with supervisor | Full draft |
| W16 | 5–11 Apr | Mock defence using the §9 question bank | 🎤 Ready |

> [!TIP]
> **Before the upcoming presentation:** get **one real number**. Run P1 zero-shot English CLIP on the real test set (no translation needed) plus a 500-note BN pilot translation. Showing real preliminary EN-vs-BN numbers, even early ones, makes the plan far more credible than a plan alone.

---

## 11. Team workstreams *(assign owners as you see fit)*

| Workstream | Scope | Owner |
| :--- | :--- | :--- |
| WS1 Benchmark | Stage 1, QC, human review coordination, glossary expansion | ___ |
| WS2 Audit and statistics | Stage 2, all statistical tests, CLFR / Tokenization Tax | ___ |
| WS3 Method | Stage 3, baselines, ablations, sampler, compute log | ___ |
| WS4 Explainability and writing | Probes, Grad-CAM, figures, thesis document, slides | ___ |

---

## 12. Presentation storyline (about 14 slides + backup)

| # | Slide | Visual |
| :--- | :--- | :--- |
| 1 | **"Same eye. Different language. Different diagnosis?"** | One fundus image with an EN note and a BN note giving two different predictions |
| 2 | Glaucoma: the silent thief of sight in Bangladesh | Verified statistics (§2) |
| 3 | The gap: fairness benchmarks speak only English | FairCLIP setup vs ours |
| 4 | Our idea: a counterfactual paired benchmark | §5.0 diagram |
| 5 | RQs + pre-registered hypotheses | §3 table (condensed) |
| 6 | Stage 1: building BanglaFairVLMed | QC funnel + **Tokenization Tax bar chart** |
| 7 | Stage 2: the audit | **EN vs BN AUC per group (dumbbell plot)** |
| 8 | The headline: Counterfactual Flip Rate | **"N of 2,000 patients flip", by race** |
| 9 | Stage 3: our method in one equation | Loss with the 3 invariance levels |
| 10 | Results vs 7 baselines | **Pareto plot: AUC vs ES-AUC, bubble size = trainable parameters** |
| 11 | Why it works | Ablation bars + Grad-CAM side by side |
| 12 | Built for a student budget | 0.65% parameters · 1× T4 · total GPU-hours |
| 13 | Limitations and ethics | §8 (honesty earns trust) |
| 14 | Contributions + status + timeline | C1–C4 + §10 |
| B1–B5 | Backup | Statistics details, full subgroup tables, translation error examples, licence, compute log |

**"WOW" figures to produce:**
1. **Tokenization Tax chart:** tokens per note for EN vs BN under each tokenizer, with the 77-token line.
2. **Dumbbell plot:** AUC_EN → AUC_BN for each demographic group (it shows non-uniform damage at a glance).
3. **Flip-rate heatmap:** language condition × race.
4. **Pareto frontier:** every method on AUC vs ES-AUC.
5. **Grad-CAM pairs:** optic-disc attention, EN-trained vs proposed.

---

## 13. Risk register

| Risk | Likelihood | Plan B |
| :--- | :---: | :--- |
| FairCLIP reproduction misses by more than 2 AUC | Medium | Use the official FairCLIP code for the baseline; report the gap honestly |
| Translation quality fails G1 | Medium | Switch the primary system to NLLB-1.3B / an LLM translator for flagged notes; expand the glossary |
| Colab quota runs out | High | Colab Pro, CVIS lab GPU, cut seeds to 2 for ablations only |
| Proposed method doesn't beat baselines | Medium | Thesis still stands on C1 + C2; ablations explain why (§3 null-meanings) |
| Multilingual CLIP shows no gap | Low–Medium | This is a deployment finding in itself: "use multilingual encoders" |
| Teammate unavailable | Medium | Workstreams are independent once Stage 1 is done |

---

## 14. Deliverables checklist
- [ ] Code-audit fixes #1–#9 merged
- [ ] G0 FairCLIP reproduction report
- [ ] BanglaFairVLMed manifest (EN / BN / BN-CM / BT-EN) + QC report + human-review κ
- [ ] Tokenization Tax report
- [ ] Stage 2 audit tables (4 backbones × 4 conditions × 4 protocols) with CIs
- [ ] Stage 3 main table (3 seeds, significance tests vs every baseline)
- [ ] Ablation + rank/placement tables
- [ ] Probes + Grad-CAM gallery + flip-case gallery
- [ ] Compute / GPU-hours log
- [ ] Thesis document + slides + defence Q&A rehearsal
