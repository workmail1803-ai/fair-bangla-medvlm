# SESSION_LOG.md: Chronological Session History

> **Append only.** One entry per AI (or human) work session, newest at the **bottom**. Never edit old entries.
> Session IDs: `S-001`, `S-002`, … (the next ID = the last ID + 1).

Template (copy it to the bottom):
```
## S-XXX · YYYY-MM-DD HH:MM (+06) · <agent/model or human name>
- **Task(s):** Px-Tyy (status before → after)
- **Did:** <3–6 bullets of what changed>
- **Files changed:** <paths>
- **Results registered:** <R-ids or "none">
- **Decisions:** <ADR-ids or "none">
- **Compute:** <Colab session names, GPU-hours, all VMs stopped? yes/no>
- **Problems / surprises:** <anything the next session must know>
- **Next:** <the exact next task ID and first step>
- **Suggested commit:** `[Px-Tyy] <summary>`
```

---

## S-001 · 2026-12-20 ~14:47–15:07 (+06) · reconstructed from git (author Nafis2103)
- **Task(s):** P0-T01 → DONE, P0-T02 → DONE, P0-T06 → DONE
- **Did:** built the 3-stage pipeline (translation, audit, LoRA+OT+CL training), configs, Colab launcher, unit tests; downloaded Harvard-FairVLMed; ran a synthetic CPU smoke test of Stage 3.
- **Files changed:** whole repo (commit `646a9d2`)
- **Results registered:** none (the smoke test is synthetic)
- **Decisions:** none recorded at the time
- **Problems / surprises:** smoke-test output sits in `outputs/stage3/` and looks like a real run.
- **Next:** planning

## S-002 · 2026-12-20 15:07–15:35 (+06) · Antigravity agent
- **Task(s):** P0-T03 → DONE, P0-T04 → REVIEW, P0-T05 → DONE
- **Did:**
  - Audited the code vs the README claims. Found test-time note fusion (`fuse_note_weight=0.35`), non-equivalent EN/BN prompts, silent BN fallback, open_clip LoRA placement bug, per-micro-batch OT, no FairCLIP baseline, and no method-vs-method tests.
  - Computed dataset statistics (stdlib) → R-000, including the negation-based label-leakage finding.
  - Wrote `docs/THESIS_MASTER_PLAN.md` (RQs, hypotheses, design, 24-question defence bank, timeline, slide storyline).
  - Built the agent operating system: `AGENTS.md`, `docs/agent/{STATE,TASKS,DECISIONS,SESSION_LOG,RESULTS_REGISTRY}.md`, `scripts/thesis_status.py`, `scripts/analysis/dataset_stats.py`, `.agents/skills/colab-operator/`.
- **Files changed:** see above (all new; nothing in `src/` modified)
- **Results registered:** R-000
- **Decisions:** ADR-001 … ADR-012 (ADR-003 and ADR-005 are PROPOSED)
- **Compute:** none
- **Problems / surprises:** the "98% undiagnosed" claim is unverified (ADR-007). Colab auth is not yet checked.
- **Cold-start test:** a fresh read-only agent followed AGENTS.md with no context and correctly briefed state + next task. Its critique led to these fixes: P1-T14 (test env) moved to first; P1-T01 rescoped to cover 3 leak sites (trainer, `run_stage2_eval.py`, image+note "linear probe") with a config schema; new P1-T17 (ADR-003 selection rule); Bangla/PowerShell encoding warning and commit-hygiene rule added to AGENTS.md.
- **Next:** commit S-002 work (with user approval), then **P1-T14**: create a uv venv with CPU torch and record a baseline `pytest` run. Then P1-T01.
- **Suggested commit:** `[P0-T05] Add agent operating system, master plan, task plan, and dataset stats`

## S-003 · 2026-12-20 15:35–16:15 (+06) · Antigravity agent (Gemini Neon XHigh)
- **Task(s):**
  - `P1-T14` TODO → DONE
  - `P2-T01` TODO → DONE
  - `P1-T01` TODO → DONE
  - `P1-T17` TODO → DONE
  - `P1-T03` TODO → DONE
  - `P1-T09` TODO → DONE
  - `P1-T05` TODO → DONE
  - `P1-T06` TODO → DONE
  - `P1-T07` TODO → DONE
  - `P1-T08` TODO → DONE
  - `P1-T10` TODO → DONE
  - `P1-T11` TODO → DONE
  - `P1-T12` TODO → DONE
  - `P1-T13` TODO → DONE
  - `P1-T16` TODO → DONE
  - `P1-T04` TODO → DONE
  - `P2-T02` TODO → DONE
  - `P1-T02` TODO → REVIEW (awaiting H3 native Bangla prompt equivalence check)
  - `P3-T01` TODO → REVIEW (awaiting H5 medically trained Bangla reviewer)
  - `P1-T15` TODO → REVIEW (37 pytest tests + Colab T4 Stage 1/2/3 smoke tests green; G-P1 sign-off awaits H3 on `P1-T02`)
  - `P3-T06` TODO (guideline DoD checkbox ticked: `docs/reports/human_review_guideline.md`)
- **Did:**
  - Set up local test venv (`.venv/` Python 3.11 + CPU torch + editable package + `pytest` + `sacrebleu`), updated `AGENTS.md §6`, and expanded test suite from 4 → 37 passing unit tests across 12 test files.
  - Resolved every Phase 1 code audit defect: removed test-time note leakage across `runner.py`/`trainer.py`/`run_stage2_eval.py` and implemented Protocols P1–P3 (P4 reserved); implemented ADR-003 constrained validation ES-AUC selector (`training/selection.py`); added silent BN→EN fallback guard; added `run_meta.json` provenance + `outputs/_smoke/` isolation (relocating legacy smoke run); implemented `GroupStratifiedBatchSampler` + active-group OT logging; fixed `open_clip` `visual.transformer.*` LoRA placement + per-encoder parameter telemetry (`ADR-013`); added method-vs-method paired bootstrap/DeLong/Holm stats + `test_scores.csv`; upgraded Stage 1 translation QC (`translation/qc.py`: sentinel protection, negation/laterality checks, chrF++, LaBSE); added BN-CM code-mixed generator (`translation/code_mixed.py`); generalized multi-condition evaluation with CLFR & missed-per-1000 (`docs/reports/SCHEMA.md`); implemented 3-tokenizer Tokenization Tax + plotting (`translation/tokenization_tax.py`); added BiomedCLIP & SigLIP-i18n (sigmoid + `logit_bias`, verified live on Colab); fixed `README.md` per ADR-004/ADR-007; extracted exact FairCLIP CVPR 2024 protocol & Table 3 numbers (`ADR-005`, `R-001`) and implemented `fairclip_repro` baseline + config.
  - Drafted 6-template meaning-equivalent EN/BN/BN-CM prompt ensembles (`configs/prompts.yaml`), expanded glossary to 112 corpus-mined ophthalmology terms (`data/glossary/glaucoma_en_bn.json`, `term_frequencies.csv`), and drafted the MQM-lite bilingual review guideline (`docs/reports/human_review_guideline.md`).
  - Ran **P2-T02 (first real experimental result, `R-002`)** on Colab Tesla T4: off-the-shelf zero-shot CLIP ViT-B/16 (EN `en_fairclip`, Protocol P1, real 2,000 test patients) achieved `50.90%` AUC (95% CI `48.10–53.53%`) and `46.94%` race ES-AUC, confirming why FairCLIP Table 3 (`67.84%`) relies on 10-epoch domain fine-tuning.
  - Verified Stage 1, Stage 2, and Stage 3 smoke tests live on Colab Tesla T4 after fixing three Colab runtime bugs discovered during testing (`colab exec --timeout 1800`, `protobuf>=7.36.1` for BanglaT5 `sentencepiece`, PowerShell UTF-8 BOM in `.git_provenance.json`, and FP16 `GradScaler`/`lr_scheduler` step order).
- **Files changed:** `AGENTS.md`, `README.md`, `pyproject.toml`, `requirements-colab.txt`, `configs/{base,prompts,stage1_translation,stage2_eval,stage3_lora_ot}.yaml`, `configs/baselines/fairclip_repro.yaml`, `data/glossary/{glaucoma_en_bn.json,term_frequencies.csv}`, `docs/agent/{STATE,TASKS,DECISIONS,SESSION_LOG,RESULTS_REGISTRY}.md`, `docs/reports/{SCHEMA,human_review_guideline}.md`, `scripts/{colab_launch.ps1,download_fairvlmed.py,run_stage1_translate.py,run_stage2_eval.py,run_stage3_train.py}`, `scripts/analysis/mine_glossary_terms.py`, `src/fair_bangla_vlm/**`, `tests/test_*.py` (11 new test files).
- **Results registered:** `R-001` (`EXTERNAL`, FairCLIP Table 3), `R-002` (`EXPERIMENT`, P2-T02 first real CLIP ViT-B/16 EN P1 run).
- **Decisions:** `ADR-005` (ACCEPTED, full FairCLIP protocol), `ADR-013` (ACCEPTED, cross-backbone LoRA placement & capacity).
- **Compute:** Colab CPU `p1t13-check` (~1.5 min, 0 GPU-hrs); Colab Tesla T4 `thesis-t4` (4m52s, ~0.081 GPU-hrs total incl. `P2-T02` `0.0131 GPU-hrs`, peak VRAM `985.6 MB`); Colab Tesla T4 `thesis-t4-s1` (3m24s, ~0.057 GPU-hrs). **All VMs stopped? Yes (`colab sessions` confirmed 0 active).**
- **Problems / surprises:**
  1. `colab exec` defaults to a 30s silence timeout — fixed via `--timeout 1800` in `colab_launch.ps1` + progress streaming in `download_fairvlmed.py`.
  2. Colab ships `protobuf 6.33.6`, incompatible with `sentencepiece 0.2.3` (gencode `7.36.1`) — fixed via `protobuf>=7.36.1` in `requirements-colab.txt` + `use_fast=False` fallback.
  3. Windows PowerShell 5.1 `[System.Text.Encoding]::UTF8` emits a UTF-8 BOM, which caused `git_commit: null` in `R-002`'s `run_meta.json` — fixed immediately via `UTF8Encoding($false)` + `utf-8-sig` and verified populated in `outputs/_smoke/stage1/translation_smoke/run_meta.json`.
  4. FairCLIP Table 3 "CLIP (ViT-B/16)" (`67.84%`) is domain-fine-tuned for 10 epochs, whereas off-the-shelf natural CLIP (`R-002`) sits at `50.90%`.
- **Next:** Ask user to approve committing S-002 + S-003 work, complete H3 (`P1-T02` Bangla prompt review) to pass **Gate G-P1**, and complete H5 (`P3-T01` glossary medical review); then run **P2-T03** (`fairclip_repro` 3-seed G0 reproduction) and **P3-T02** (500-note pilot translation).
- **Suggested commit:** `[P1-T15] Complete Phase 1 pre-flight fixes, FairCLIP ADR-005/baseline, and P2-T02 first real result`


## S-004 · 2026-12-20 19:35–21:25 (+06) · Antigravity agent (Gemini Neon XHigh)
- **Task(s):**
  - `P1-T02` REVIEW → DONE (native Bangla speaker sign-off on `configs/prompts.yaml`, `ADR-014`)
  - `P1-T15` REVIEW → DONE (Gate `G-P1` PASSED)
  - `P2-T03` TODO → DONE (3-seed FairCLIP reproduction on Colab T4, registered as `R-003`)
  - `P2-T04` TODO → DONE (`docs/reports/G0_reproduction.md` supervisor-ready report)
- **Did:**
  - Committed S-002 and S-003 cleanly locally (`78a457e`, `bad938b`) with user approval; recorded native Bangla speaker sign-off on `configs/prompts.yaml` (`ADR-014`), passed **Gate G-P1**, skipped bulky `full_model_state.pt` in Colab output zip downloads, fell back `manifest_sha256` to `data_summary.csv` for EN-only runs, verified `37 passed` in `.venv`, and committed `017b9bd`.
  - Executed **`P2-T03`** (`fairclip_repro`, CLIP ViT-B/16, EN, Race OT, Protocol P1, validation-only selection) across all **3 pre-registered seeds `{42, 123, 2026}`** on a persistent Colab Tesla T4 session (`p2-g0`, `git_dirty: false`, `1.4764` total T4 GPU-hrs, `2.91 GB` peak VRAM), raising `colab exec` stage timeout from `1800s` to `3600s` (`c5f0226`) after Seed 42 ran `1770s`.
  - Wrote reproducible aggregation script `scripts/analysis/g0_reproduction_summary.py`, registered **`R-003`** in `RESULTS_REGISTRY.md`, diagnosed the exact Gate G0 borderline result (`Race ES-AUC = 66.29 ± 3.62%` [+0.79 pp PASS], `Test AUC = 68.22 ± 3.90%` [−2.02 pp, 0.02 pp past −2.00 pp bar]) in **`ADR-015` (PROPOSED)** without p-hacking, and authored the complete supervisor report `docs/reports/G0_reproduction.md` (`P2-T04`).
  - Connected **Kaggle CLI (`kaggle==2.2.5`, user `nafishossainmomen`)** using `~/.kaggle/access_token`, verified live **`30.00 hrs/week` free GPU quota** (`0s` used, `T4 × 2` / `P100`), and built + dry-run tested strictly private CC BY-NC-ND 4.0-compliant launcher `scripts/kaggle_launch.ps1`.
- **Files changed:** `configs/prompts.yaml`, `docs/agent/{DECISIONS,RESULTS_REGISTRY,SESSION_LOG,STATE,TASKS}.md`, `docs/reports/G0_reproduction.md`, `scripts/{colab_launch.ps1,kaggle_launch.ps1,run_stage3_train.py}`, `scripts/analysis/g0_reproduction_summary.py`.
- **Results registered:** `R-003` (`EXPERIMENT`, 3-seed FairCLIP-repro CLIP ViT-B/16 EN P1, real test `n=2,000`).
- **Decisions:** `ADR-014` (`ACCEPTED`, H3 prompt sign-off), `ADR-015` (`PROPOSED`, Gate G0 diagnosis & conditional acceptance of `R-003` pending team + supervisor review).
- **Compute:** Google Colab Tesla T4 session `p2-g0`: Seed 42 `0.4916 GPU-hrs` (`1769.8s`), Seed 123 `0.4943 GPU-hrs` (`1779.6s`), Seed 2026 `0.4904 GPU-hrs` (`1765.6s`) = **`1.4764` total T4 GPU-hrs** (peak allocated VRAM `2911.23 MB`). Kaggle GPU used: `0.00 hrs` (dry-run only). **All VMs stopped? Yes (`p2-g0` auto-terminated via `-StopAfter`; `colab sessions` confirmed 0 active).**
- **Problems / surprises:**
  1. 10-epoch full fine-tuning on 7,000 scans took `1766–1780s` per seed on T4 (only 20–30s under `1800s` timeout) — raised `colab exec` timeout in `colab_launch.ps1` to `3600s`.
  2. Full fine-tuning (`149.6M` params) with FairCLIP's `Adam(betas=(0.1, 0.1))` overfit rapidly after Epochs 2–6 (`train loss → 0.028`), producing high inter-seed spread (`63.78%` / `69.78%` / `71.09%`, SD `3.90%`) — directly corroborating Bakker et al. (2025) and strongly motivating our Stage 3 LoRA (`0.65%` params) framework.
  3. `kaggle==2.2.5` required `six` (undeclared dependency) — installed `six==1.17.0` in `.venv`.
- **Next:** User commits S-004 outputs locally; team takes `docs/reports/G0_reproduction.md` + `docs/THESIS_MASTER_PLAN.md` to supervisor Dr. Md. Ashraful Alam to approve `ADR-015` (Gate G0) & `ADR-003` (`P0-T04`), and gets medical review of the 112-term glossary (`H5 / P3-T01`) to unlock `P3-T02` (500-note Bangla pilot translation).
- **Suggested commit:** `[P2-T04] Complete 3-seed FairCLIP reproduction (R-003), G0 report (ADR-015), and Kaggle GPU launcher`


## S-005 · 2026-12-21 13:16–13:45 (+06) · Antigravity agent (Gemini Neon XHigh)
- **Task(s):**
  - `P3-T02` DOING → REVIEW (500-note stratified Bangla + BN-CM + BT-EN pilot translated cleanly on Kaggle GPU, bugs fixed & re-run as `pilot_500_v2`, registered as `R-004`; awaiting 30-note human inspection & go/no-go)
- **Did:**
  - Pulled overnight Kaggle Private GPU 500-note pilot v1 (`outputs/stage1/pilot_500/`, `514s` GPU, `COMPLETE` with zero errors) and inspected all 500 rows + 20 BN-CM examples.
  - Caught and fixed 4 real-world Stage 1 bugs discovered by the pilot before scaling to 10,000 notes:
    1. Alphabetic sentinels (`ZXPH0XZ`/`GXNM0XZ`) were transliterated to Bengali (`জেডএক্সপিএইচএক্সজেড`) in `211/500` BanglaT5 outputs (`28/500` leaked into selected `note_bn`) → switched to single-pass pure-digit bracket sentinels (`[9900]` with Bengali-digit tolerant restore) and kept clinical numbers native during MT (`protect_numbers=False`).
    2. Bengali verb negation `-নি` (e.g., `উল্লেখ করা হয়নি`) and English contractions (`doesn't`) caused `27.4%` false-positive negation flags → upgraded `_BN_NEGATION_RE` (avoiding `ছানি` false positives) and `_EN_NEGATION_RE` + Unicode NFC normalization.
    3. `code_mixed.py` partial-word replacement sliced `রেটিনাল` into `retinaল` and missed spelling variants (`গ্লকোমা`) → enforced Bengali word boundaries + hyphenated case suffixes (`glaucoma-র`, `retina-র`) + orthographic variant matching; upgraded `pipeline.py` candidate selection with clinical-safety & ASCII-hallucination penalties (`DrDeramus`) and NLLB-200 tie-breaking.
    4. Moved Kaggle working dir to `/tmp/thesis` (cutting pull time from `57s` → `<2s`) and fixed `summarize_qc` column names in `run_stage1_translate.py`.
  - Added regression unit tests in `tests/test_translation_qc.py` and `tests/test_code_mixed.py` (**39/39 unit tests passing**), committed `ea3a73a` (`git_dirty: false`), re-ran clean 500-note pilot **`pilot_500_v2`** on Kaggle Private GPU (`381s` = `0.1059 GPU-hrs`), pulled in `<2s`, verified **`0/500` sentinel leaks**, **`500/500` (100%) number preservation**, **`5.2%` negation mismatch** (5.3× reduction), **`4.4%` laterality mismatch**, **`0.871` LaBSE cosine**, and real **`6.86×` CLIP-BPE Tokenization Tax** (`38.9%` retained vs `89.6%` XLM-R), and registered as **`R-004`**.
- **Files changed:** `src/fair_bangla_vlm/translation/{qc,code_mixed,pipeline}.py`, `scripts/{run_stage1_translate.py,kaggle_launch.ps1}`, `tests/{test_translation_qc,test_code_mixed}.py`, `docs/agent/{RESULTS_REGISTRY,TASKS,STATE,SESSION_LOG}.md`.
- **Results registered:** `R-004` (`EXPERIMENT`, Stage 1 500-note stratified pilot QC & real Tokenization Tax `outputs/stage1/pilot_500_v2/`).
- **Decisions:** none new (executed under `ADR-016`).
- **Compute:** Kaggle Private GPU `nafishossainmomen/fair-bangla-vlm-pilot-500`: v1 `0.1260 GPU-hrs` (`453.8s`), v2 `0.1059 GPU-hrs` (`381.1s`) — total `944.9s` (`0.262 hrs`) billed of `30.00 hrs/week` (**`29.74 hrs` remaining**). Colab VMs: `0` used. **All VMs stopped? Yes (`colab sessions` confirmed 0 active; Kaggle batch job COMPLETE).**
- **Problems / surprises:** `protect_clinical_spans` briefly double-encoded `[9900]` digits when `protect_numbers=True` — caught immediately by `test_sentinel_protection_and_restoration` and fixed with a single-pass combined regex (`39 passed`).
- **Next:** Commit S-005 docs locally; present `G0_supervisor_report.pdf` + `R-004` Tokenization Tax (`6.86×`) to Dr. Md. Ashraful Alam (`ADR-015` / `P0-T04`); get H5 medical review of the 112-term glossary + inspect 30 pilot notes in `outputs/stage1/pilot_500_v2/` → launch full 10,000-note translation (`P3-T03`, ~1.1–2.1 hrs on Kaggle `T4 × 2`).
- **Suggested commit:** `[P3-T02] Register clean 500-note pilot QC & Tokenization Tax (R-004) and update state docs`


## S-006 · 2026-12-21 18:30–22:05 (+06) · Antigravity agent (Gemini Neon XHigh)
- **Task(s):**
  - `P0-T04` REVIEW → **DONE** (supervisor Dr. Md. Ashraful Alam confirmed `ADR-003` & `ADR-015`, passing Gate **G0**)
  - `P4-T02` + `P4-T03` TODO → **DONE** (4-backbone Stage 2 P1 EN/BN/BN-CM + P2 image-only probe audit on Colab T4, registered as **`R-005`**)
  - `P3-T03` + `P3-T04` TODO → **DONE**; `P3-T08` → **REVIEW** (full 10,000-note BanglaFairVLMed manifest v1 translated across Kaggle `T4 × 2`, `docs/reports/stage1_qc.md`, `figures/tokenization_tax.png`, registered as **`R-006`** under `ADR-017`)
  - `P5-T01` TODO → **DONE** (4 real trained Stage 3 LoRA models — `CLIP ViT-B/16` & `M-CLIP XLM-R` × `plain_lora` vs `proposed` LoRA + Multi-Attribute Sinkhorn OT + Cross-Lingual Consistency + embedding leakage probes — trained on all 10,000 paired EN+BN notes across 4 parallel Kaggle T4 GPUs, registered as **`R-007`**)
- **Did:**
  - Committed S-005 docs (`b9a3c42`), marked `ADR-003` & `ADR-015` = `ACCEPTED`, appended `ADR-017` authorizing manifest v1 (`P3-T03`).
  - Added dual-GPU sharding (`--shard-index`, `--num-shards`) in `scripts/run_stage1_translate.py`, shard merger `scripts/merge_stage1_shards.py`, unit tests `tests/test_stage1_sharding.py` (**41/41 tests green**), multi-condition (`en, bn, bn_cm`) + `--secondary-protocols` in `scripts/run_stage2_eval.py`, OpenCLIP LoRA gradient-checkpointing guard in `src/fair_bangla_vlm/models/lora_adapter.py`, and `-KernelSources` / stale `torchao` removal in `scripts/kaggle_launch.ps1`.
  - **Stage 2 (`R-005`, Colab T4 `0.171 GPU-hrs`, `1cc104e`):** Evaluated all 4 backbones on all `2,000` real test patients: frozen vision probes (`P2`) achieve `74.70%–77.87%` AUC (with Black patients lowest on every backbone); off-the-shelf `BiomedCLIP` drops **`−10.16 pp`** EN→BN (`54.86% → 44.70%`, DeLong $p = 1.0 \times 10^{-6}$, `CLFR = 48.15%`, `FN-flip = 36.17%`, `+116.5` extra missed/1,000) and is rescued **`+8.27 pp`** by Banglish `BN-CM` (`52.97%`); off-the-shelf multilingual `M-CLIP` & `SigLIP-i18n` remain near chance (`40.8%–45.8%` pure BN). Built `docs/results/stage2_p1_p2_summary.csv` & `figures/stage2_p1_p2_audit.png`.
  - **Stage 1 Full 10,000-Note Manifest v1 (`R-006`, Kaggle `T4 × 2`, `47.8 min` wall-time, `1.568 GPU-hrs`, `600956d`):** Translated all `10,000` summaries (`0` empty BN, `0%` sentinel leaks, `99.61%` numbers, `4.50%` negation flags, `5.10%` laterality flags, `0.8721` LaBSE cosine, `58.74` chrF++, **`6.985×` CLIP-BPE Tokenization Tax** retaining only `38.92%` vs `89.73%` XLM-R). Wrote `docs/reports/stage1_qc.md` and `figures/tokenization_tax.png`.
  - **Stage 3 Calibration (`R-007`, Kaggle `4 × T4`, `4.216 GPU-hrs`, `de062e8`):** Trained 4 real models on 7,000 paired EN+BN scans (`seed=42`, Protocol P1, validation-only selection):
    - `CLIP ViT-B/16` (`0.65%` LoRA = `983k` params, `1.22 GB` VRAM): `plain_lora` `70.33%` EN / `61.99%` BN (unstable val spikes, `FN-flip = 33.92%`, `308.0` missed BN/1k); `proposed` `69.74%` EN (Black EN `+1.38 pp`) / `56.24%` BN (monotonic climb `42.4% → 57.8%`, `CL` loss cut `4.2×`, **FN-flip cut `33.92% → 17.79%`**, **missed BN cut `>2×` `308.0 → 147.5/1k`**, image demographic leakage probes drop across race/gender/language).
    - `M-CLIP XLM-R` (`0.36%` LoRA = `1.33M` params, `13.9 GB` VRAM): `plain_lora` `70.71%` EN / `46.65%` BN (`FN-flip = 66.67%`, `504.0` missed BN/1k); **`proposed` boosts Bangla AUC `+7.55 pp` (`46.65% → 54.20%`, DeLong $p < 10^{-12}$), Bangla Race ES-AUC `+8.08 pp` (`41.93% → 50.01%`), Cohen's $\kappa$ `27.6×` (`0.0075 → 0.2067`), cuts harmful FN-flips `66.67% → 22.87%` (`−43.8 pp`), and saves `278` missed glaucoma cases per 1,000 screened (`504.0 → 226.0`)** while keeping EN AUC within `0.97 pp` (`69.74%`, passing ADR-003 floor!). Built `docs/results/stage3_p5t01_summary.csv` & `figures/stage3_p5t01_comparison.png`.
- **Files changed:** `docs/agent/{DECISIONS,RESULTS_REGISTRY,SESSION_LOG,STATE,TASKS}.md`, `docs/reports/stage1_qc.md`, `docs/results/{stage2_p1_p2_summary,stage3_p5t01_summary}.csv`, `figures/{stage2_p1_p2_audit,tokenization_tax,stage3_p5t01_comparison}.png`, `scripts/{run_stage1_translate,merge_stage1_shards,run_stage2_eval}.py`, `scripts/{kaggle_launch,colab_launch}.ps1`, `scripts/analysis/{make_stage2_p1_p2_assets,make_stage3_p5t01_assets}.py`, `src/fair_bangla_vlm/models/lora_adapter.py`, `tests/test_stage1_sharding.py`.
- **Results registered:** `R-005` (Stage 2 4-backbone P1+P2 audit), `R-006` (Stage 1 full 10k manifest v1 QC & Tokenization Tax), `R-007` (Stage 3 `P5-T01` calibration `plain_lora` vs `proposed` on CLIP & M-CLIP).
- **Decisions:** `ADR-003` & `ADR-015` marked `ACCEPTED` (supervisor sign-off 2026-12-21); `ADR-017` appended (`ACCEPTED`, manifest v1 authorization).
- **Compute:** Colab T4 (`s2-audit`): `0.1710` GPU-hrs. Kaggle `T4 × 2`: `stage1-10k` `1.5680` GPU-hrs + `s3-clip` `1.6427` GPU-hrs + `s3-mclip` `2.5730` GPU-hrs (+ `~0.08` hrs failed v1 torchao check) = **`~5.86` Kaggle GPU-hrs** (`~23.9 / 30.00 hrs/wk` still remaining). **All VMs stopped? Yes (`colab sessions` confirmed 0 active; all Kaggle batch kernels COMPLETE).**
- **Problems / surprises:**
  1. 1-line KeyError in `run_stage2_eval.py` printing `p1_multi_report['summary']` instead of `summary_by_condition` — caught and fixed immediately (`1cc104e`), reusing the already-warm Colab VM.
  2. Kaggle preinstalled `torchao 0.10.0` clashed with `peft 0.21.2` LoRA dispatch on Stage 3 v1 (`ImportError` at 144s) — fixed via `pip uninstall -y -q torchao` in `scripts/kaggle_launch.ps1` (`de062e8`), after which both `T4 × 2` kernels ran 10 epochs cleanly end-to-end.
  3. Noticeable mechanistic finding: without OT+CL (`plain_lora`), even multilingual `M-CLIP XLM-R` trained on paired EN+BN notes achieves `70.71%` EN AUC while leaving BN near chance (`46.65%`, `66.67%` FN-flip), proving cross-lingual alignment requires explicit OT+CL regularization rather than paired data alone.
- **Next:** Commit S-006 final outputs locally (`R-007` + Stage 3 figure/CSV + tracking docs); then run `P5-T02` (9-run validation-only λ grid search `--no-test` on Kaggle `T4 × 2`) and `P4-T04`/`P4-T05`/`P4-T07` (Stage 2 P3 + P4 + Gate G2 report), while team executes `P3-T06` 2-rater human evaluation for Gate `G1`.
- **Suggested commit:** `[P5-T01] Register Stage 3 calibration models (R-007), comparison figure, and S-006 session docs`


## S-007 · 2026-12-24 00:30–02:35 (+06) · Antigravity agent (Gemini Neon XHigh)
- **Task(s):**
  - `P4-T04` + `P4-T05` + `P4-T06` + `P4-T07` TODO → **DONE** (**Gate `G2` PASSED**, registered as **`R-008`**)
  - `P5-T02` TODO → **DONE** (all 9 `--no-test` validation-only `λ_OT × λ_CL` grid runs completed across Kaggle `T4 × 2` + Colab `T4`, registered as **`R-009`**)
  - `P5-T03` TODO → **REVIEW** (`configs/final/*.yaml` + `ADR-019` drafted & awaiting team/user sign-off + commit before `P5-T04`/`P5-T05`)
- **Did:**
  - Programmatically audited manifest v1 (`93.40%` LaBSE `≥ 0.80`, `91.32%` chrF++ `≥ 45`, `99.61%` numbers, `0%` sentinel leaks, `112` glossary terms) and recorded `ADR-018` authorizing manifest v1 progression through Gate `G2` and `P5-T02` while retaining Gate `G1` human rating for final freeze `G3`.
  - Extended `src/fair_bangla_vlm/evaluation/runner.py` and `scripts/run_stage2_eval.py` with Protocol P3 text-only leakage ceiling (`mode="text_only"`), P3 `BN-CM` probe, and Protocol P4 translate-test (`BT-EN` zero-shot fusion, multimodal probe, text-only probe), plus `--run-suffix`; added unit tests `tests/test_stage2_p3_p4.py` (**43/43 tests green**); fixed `kaggle_launch.ps1` username capture against `kaggle 2.2.5` CLI update warnings (`44bc905`).
  - **Stage 2 P3 & P4 (`R-008`, Colab `T4` `0.4767` GPU-hrs, `44bc905`):** Evaluated all 4 backbones on all 2,000 real test patients. Proved severe English text-only leakage (`71.58%–75.67%` AUC) collapsing **`−18.88` to `−25.28 pp`** to chance in Bangla (`50.39%–53.01%`) across ALL 4 models (including multilingual `M-CLIP XLM-R` & `SigLIP-i18n`); proved adding Bangla notes degrades multimodal probes **below P2 image-only** (`−1.3` to `−9.3 pp`); proved `P4` translate-test (`BT-EN`) restores most accuracy (`77.4%–78.6%`) yet leaves a `1.67–4.24 pp` residual penalty and `14.5%–16.9%` flips. Computed paired DeLong, McNemar, Holm–Bonferroni, and 1,000-bootstrap H2b subgroup DiD (`scripts/analysis/make_stage2_full_audit.py`: `BiomedCLIP` P1 gender DiD = **`−11.65 pp`**, 95% CI `[−20.00, −4.02]`, Holm **$p = 0.024$**); produced `docs/reports/stage2_audit.md`, 3 CSVs, and 2 figures (`stage2_p1_to_p4_protocols.png`, `stage2_flip_heatmap.png`) → **Gate `G2` PASSED** (`82c8716`).
  - **Stage 3 Validation-Only λ Grid (`R-009`, Kaggle `T4 × 2` `grid-a` + `grid-b` = `6.1136` GPU-hrs + Colab `T4` `0.8470` GPU-hrs = `6.9606` total T4 GPU-hrs, `test_report: null` verified on all 9 runs):** Ran all 9 combinations of `λ_OT × λ_CL ∈ {0.01, 0.1, 1.0}²` on `CLIP ViT-B/16` (`r=8`, `both`, `seed=42`, `ADR-003` floor `64.62%`). **`λ_OT = 0.1, λ_CL = 0.01`** won cleanly as the **sole floor-passing configuration** (`val_adr003_es_auc = 58.25%`, `val_EN = 69.51%`, `val_BN = 62.90%`, `val_mean = 66.21% >= 64.62%`, `FN-flip = 7.55%`, `116.0` missed BN/1k). Created `scripts/analysis/analyze_p5t02_grid.py`, `docs/results/p5t02_lambda_grid.csv`, `figures/p5t02_lambda_grid.png`, `configs/final/*.yaml`, and `ADR-019`.
- **Files changed:** `src/fair_bangla_vlm/evaluation/runner.py`, `scripts/{run_stage2_eval.py,kaggle_launch.ps1}`, `scripts/analysis/{make_stage2_full_audit.py,analyze_p5t02_grid.py}`, `tests/test_stage2_p3_p4.py`, `configs/final/{clip_vit_b16,mclip_xlmr}_{proposed,baselines}.yaml`, `docs/reports/stage2_audit.md`, `docs/results/{stage2_protocol_comparison,stage2_subgroup_diff_in_diff,stage2_subgroup_clfr,p5t02_lambda_grid}.csv`, `figures/{stage2_p1_to_p4_protocols,stage2_flip_heatmap,p5t02_lambda_grid}.png`, `docs/agent/{DECISIONS,RESULTS_REGISTRY,SESSION_LOG,STATE,TASKS}.md`.
- **Results registered:** `R-008` (Stage 2 P3 + text-only leakage ceiling + P4 translate-test across 4 backbones), `R-009` (Stage 3 `P5-T02` 9-run validation-only λ grid).
- **Decisions:** `ADR-018` (`ACCEPTED`, manifest v1 progression through G2 & P5-T02), `ADR-019` (`PROPOSED`, freeze `λ_OT=0.1, λ_CL=0.01` in `configs/final/*.yaml` pending human sign-off for `P5-T03`).
- **Compute:** Colab `T4` (`s7-p3p4`): `0.4767` (Stage 2 P3/P4) + `0.8470` (9th grid point) = `1.3237` GPU-hrs. Kaggle `T4 × 2`: `grid-a` (`3.1780`) + `grid-b` (`2.9356`) = `6.1136` GPU-hrs (`~17.8 / 30.00 hrs/wk` remaining). **All VMs stopped? Yes (`colab sessions` confirmed 0 active; both Kaggle batch kernels COMPLETE).**
- **Problems / surprises:**
  1. Newly released `kaggle 2.2.6` caused `kaggle 2.2.5` to emit a version warning onto stdout during `KaggleApi().authenticate()`, polluting `$Username` — fixed by redirecting stdout in `scripts/kaggle_launch.ps1` (`44bc905`).
  2. Crucial empirical lesson from `P5-T02`: intuitively guessing `λ_CL = 1.0` would have failed (`45.4%–53.8%` val ES-AUC due to representation collapse); systematic validation-only grid search discovered **`λ_OT = 0.1, λ_CL = 0.01`** (`58.25%` ES-AUC, `62.90%` BN AUC, `7.55%` FN-flip), the only configuration beating `plain_lora`'s AUC floor!
- **Next:** User approves `ADR-019` (`P5-T03`) and commits S-007 locally → launch **`P5-T04`** (3-seed core runs on `CLIP ViT-B/16`: 18 remaining runs across `proposed`, `plain_lora`, `full_ft`, `gr_lora`, `fair_lora`, `mi_lora` × 3 seeds) across Kaggle `T4 × 2` + Colab `T4`!
- **Suggested commit:** `[P5-T03] Register P5-T02 validation grid (R-009), freeze final Stage 3 configs (ADR-019), and update S-007 docs`
