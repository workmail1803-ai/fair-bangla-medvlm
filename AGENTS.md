---
description: Operating rules for every AI agent working in the "Fair for Whom?" thesis repository. Always on.
---

# AGENTS.md: Thesis Operating System

You are working on a **B.Sc. thesis at Brac University CSE**:
**"Fair for Whom? Towards Language-Inclusive Fairness in Medical Vision-Language Models: A Bangla Glaucoma Case Study with Parameter-Efficient Debiasing."**
Authors: Apurbo Kumar Bhaket, Mehedi Zaman Sami, Nafis Hossain Momen, Tasmim Ratri. Supervisor: Dr. Md. Ashraful Alam (CVIS Lab).

The thesis is built **with AI agents across many sessions**. You have **no memory** of earlier sessions.
The files listed below **are** your memory. Follow this protocol exactly.

---

## 1. Session start protocol (MANDATORY, before doing anything else)

1. Run `python scripts/thesis_status.py` (stdlib only, works locally). It reports the real state of the filesystem and git, and the task counts.
2. Read [`docs/agent/STATE.md`](docs/agent/STATE.md): the current phase, active task, next-up queue, blockers, and gates.
3. Read the matching task card in [`docs/agent/TASKS.md`](docs/agent/TASKS.md), including its dependencies and Definition of Done.
4. Skim the last 2 entries of [`docs/agent/SESSION_LOG.md`](docs/agent/SESSION_LOG.md).
5. If the task touches methodology, read [`docs/agent/DECISIONS.md`](docs/agent/DECISIONS.md). **Do not re-argue a decision that is already recorded.** To change one, add a new ADR that supersedes it.
6. Tell the user in 3–5 lines: *where we are, what you will do now, and anything blocked on a human*. If the user said "continue", "next", or similar, start the top **Next up** task whose dependencies are all `DONE`.

If STATE.md and `thesis_status.py` disagree, **the filesystem and git win**. Fix STATE.md and note the discrepancy in the session log.

## 2. Session end protocol (MANDATORY, before your final reply)

1. Update the task card status in `TASKS.md` (`TODO → DOING → REVIEW → DONE`, or `BLOCKED`), and tick its DoD checkboxes.
2. Rewrite the snapshot sections of `STATE.md`: phase, active task, next-up (top 3–5), blockers, gates, last-updated timestamp.
3. **Append** one entry to `SESSION_LOG.md` using the template there. Never edit old entries.
4. If you produced a real experimental number, register it in [`docs/agent/RESULTS_REGISTRY.md`](docs/agent/RESULTS_REGISTRY.md) with full provenance.
5. If you made a methodological choice, add an ADR to `DECISIONS.md`.
6. Suggest a git commit message in the form `[<TASK-ID>] <imperative summary>`. Commit locally only if the user agrees. **Never `git push`** unless the user explicitly asks.
7. Always run `colab sessions` and `colab stop -s <name>` for any VM you started.

## 3. Map of the source-of-truth files

| File | Purpose | Who edits it |
| :--- | :--- | :--- |
| `docs/THESIS_MASTER_PLAN.md` | The scientific plan: RQs, hypotheses, design, defence Q&A | Change only via an ADR |
| `docs/agent/TASKS.md` | Every task: IDs, dependencies, owners, DoD | Status and DoD ticks each session; new tasks appended |
| `docs/agent/STATE.md` | **Current snapshot.** Read first, update last | Every session |
| `docs/agent/DECISIONS.md` | Architecture / Methodology Decision Records (ADRs) | Append only |
| `docs/agent/SESSION_LOG.md` | Chronological session history | Append only |
| `docs/agent/RESULTS_REGISTRY.md` | **The only allowed source of numbers for the thesis and slides** | Append when a real result exists |
| `docs/reports/` | Stage and gate reports (G0–G3, QC, audit) | Created by tasks |
| `scripts/thesis_status.py` | Machine check of the repo state | Extend when you add new artefacts |

## 4. Scientific integrity rules (non-negotiable)

1. **Never fabricate, estimate, or "fill in" a result, statistic, citation, or quote.** If a number does not exist yet, write `TBD (<TASK-ID>)`.
2. **Every number in the thesis, slides, or paper must trace to a `RESULTS_REGISTRY.md` entry** (run dir + git commit + config + seed).
3. **Smoke-test or synthetic results are never results.** They live in `outputs/_smoke/` and must never appear in tables, figures, or slides.
4. **The test split is touched only for final, frozen configurations.** All tuning, model selection, threshold choice, and early stopping use **validation only**. Looking at test results and then changing the method is p-hacking. If it ever happens, record it in DECISIONS.md and tell the user.
5. **Pre-registered endpoints** (ADR-003) are: test AUC and race ES-AUC, in EN and BN, under **Protocol P1 (image-only zero-shot with prompts)**. Everything else is secondary and must be labelled that way.
6. **No test-time note leakage.** Clinical notes may be used for *training*. At test time, the primary protocol uses only the image + prompts. Note-fusion protocols (P3) are secondary and must be reported together with a text-only leakage ceiling.
7. **Paired design:** EN/BN comparisons always use the same patients, same images, and same thresholds selected on validation.
8. **Report uncertainty:** 95% bootstrap CIs, ≥3 seeds for trained methods, Holm–Bonferroni for families of tests. Mark groups with fewer than 50 positives in test with `†` and make no claims about them.
9. **Citations must be verified** (DOI, arXiv ID, or official URL) before they enter `thesis/` or slides. Otherwise write `[CITATION NEEDED]`. The README's "98% undiagnosed" claim is **unverified** (see ADR-007).
10. **Null results are results.** Never tweak until "it works". Report honestly and use the null-result meanings in master plan §3.

## 5. Data, licence, and privacy rules

- Harvard-FairVLMed is **CC BY-NC-ND 4.0**. Never commit raw data, images, notes, or translated notes to git. Never upload them to public locations (HF Hub, public Drive links, GitHub releases).
- `data/raw/`, `data/processed/`, and `outputs/` are git-ignored. **Keep it that way.**
- Notes contain de-identification placeholders (`PERSON`, `DATE_TIME`, `LOCATION`). Preserve them through translation. Never try to re-identify anyone.
- Models are **research prototypes, not medical devices**. Say so wherever predictions are shown.

## 6. Environment facts

- **Local machine (Windows, PowerShell 5.1):** A local test venv is configured at `.venv/` (Python 3.11 + CPU PyTorch + editable `fair-bangla-vlm` + `pytest`, set up in P1-T14). Run unit tests locally via `.venv\Scripts\pytest.exe -q` and Python scripts via `.venv\Scripts\python.exe ...`. To recreate the venv from scratch: `uv venv .venv --python 3.11; uv pip install --python .venv\Scripts\python.exe torch torchvision --index-url https://download.pytorch.org/whl/cpu; uv pip install --python .venv\Scripts\python.exe -e . pytest`. Keep GPU training on Colab; local `.venv` is for unit tests and fast CPU scripts. In PowerShell, use `;` instead of `&&`.
- **Bangla text encoding:** PowerShell 5.1 garbles Bangla unless you pass `-Encoding UTF8` to `Get-Content` / `Set-Content`. Prefer the file-reading tool, or Python with `encoding="utf-8"`. Always write files as UTF-8.
- **GPU compute: Google Colab via the `colab` CLI** (installed at `~/.local/bin/colab.exe`). Use `scripts/colab_launch.ps1`. The operating guide is the `colab-operator` skill (`.agents/skills/colab-operator/SKILL.md`). Never run `colab repl`, `colab auth`, `colab drivemount`, or bare `colab ssh` from an agent; they need a human at a TTY.
- If Colab authentication fails, **stop and ask the user** to sign in. Do not try workarounds.
- Dataset (local): `data/raw/Harvard-FairVLMed/` with `Training/`, `Validation/`, `Test/` (10,000 `.npz`), `data_summary.csv`, `gpt-4_summarized_notes.csv`. On Colab, pass `-DownloadDataset` to the launcher.
- Default text field = **GPT-4 summaries** (`gpt4_summary` column; mean 31.9 words). See ADR-002.
- Log GPU-hours for every real run (telemetry is built in). Compute budget: about 55–65 T4 GPU-hours in total (master plan §6).

## 7. Engineering rules

- Package code lives in `src/fair_bangla_vlm/`, CLIs in `scripts/`, configs in `configs/`. **No hard-coded hyperparameters in code.** Put them in YAML.
- Every real run must write to its run dir: the resolved config, CLI args, git commit hash, seed, library versions, and a timestamp (task P1-T09). If provenance is missing, the run is unregistrable.
- Run directory naming: `outputs/<stage>/<method>_<backbone>_r<rank>_<placement>_<lang-cond>_seed<seed>/`.
- Add or extend unit tests in `tests/` for every metric, loss, or data-logic change. Tests must pass (`pytest -q`, on Colab CPU or a local venv) before a code task can be `DONE`.
- Never silently fall back (for example, using an EN note when the BN note is missing). Raise an error unless an explicit `--smoke-test` / `--allow-*` flag is given.
- Keep changes small and scoped to the active task. If you discover new work, **append a new task card**; do not do it quietly.

## 8. Task workflow conventions

- Task IDs: `P<phase>-T<nn>` (for example `P1-T03`). Status values: `TODO`, `DOING`, `BLOCKED`, `REVIEW`, `DONE`, `DROPPED`.
- Owner types: `AI` (an agent can finish it alone), `HUMAN` (needs a person: ratings, emails, sign-ins, supervisor meetings), `AI+HR` (an agent does it, then a human reviews it before `DONE`).
- Work on **one task at a time**. Mark it `DOING` in TASKS.md and STATE.md when you start.
- A task is `DONE` only when **every** DoD checkbox is ticked and its outputs exist on disk (or in Colab/Drive, with the path recorded). If a DoD item cannot be checked yet (for example, no test environment), set the task to `REVIEW` with a note. Never mark it `DONE`.
- **Commit hygiene:** commit the previous session's work before starting a new task, so that each commit maps to one task ID.
- Phase gates (G-P1, G0, G1, G2, G3) block later phases. Do not start a gated phase until the gate passes or the user explicitly overrides it (record the override in an ADR).

## 9. How to talk to the user

- The user is a student team presenting to professors. Be concise and honest, and flag risks early.
- When blocked on a human task, put it under **Waiting on human** in STATE.md and state it clearly in your reply.
- Keep the master plan's framing: *"Same eye, same disease, only the language changes."*
