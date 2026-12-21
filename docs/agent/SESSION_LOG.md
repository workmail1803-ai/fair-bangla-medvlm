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
