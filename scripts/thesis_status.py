#!/usr/bin/env python
"""Thesis status check: the first command every AI session runs.

Stdlib only (runs on the local Windows machine without torch/pandas).
Reports the *real* state of git, data, manifests, run outputs, gates and tasks,
then lists the tasks that are ready to start (all dependencies DONE / gates PASSED).

Usage:
    python scripts/thesis_status.py           # human-readable report
    python scripts/thesis_status.py --json    # machine-readable
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw" / "Harvard-FairVLMed"
MANIFEST = ROOT / "data" / "processed" / "fairvlmed_paired_en_bn.csv"
OUTPUTS = ROOT / "outputs"
TASKS_MD = ROOT / "docs" / "agent" / "TASKS.md"
STATE_MD = ROOT / "docs" / "agent" / "STATE.md"
REGISTRY_MD = ROOT / "docs" / "agent" / "RESULTS_REGISTRY.md"
REPORTS_DIR = ROOT / "docs" / "reports"

TASK_ID_RE = re.compile(r"P(\d)-T(\d{2})")
RANGE_RE = re.compile(r"P(\d)-T(\d{2})\.\.T?(\d{2})")
GATE_RE = re.compile(r"\b(G-P1|G[0-3])\b")


def _git(*args: str) -> str:
    try:
        out = subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, timeout=20)
        return out.stdout.strip()
    except Exception as exc:  # noqa: BLE001
        return f"<git error: {exc}>"


def git_info() -> dict:
    status = _git("status", "--porcelain")
    lines = [ln for ln in status.splitlines() if ln.strip()]
    return {
        "branch": _git("branch", "--show-current"),
        "head": _git("log", "-1", "--format=%h %ad %s", "--date=short"),
        "n_commits": _git("rev-list", "--count", "HEAD"),
        "uncommitted_entries": len(lines),
        "uncommitted_preview": lines[:10],
        "tags": _git("tag", "--list").splitlines(),
    }


def data_info() -> dict:
    info: dict = {"root_exists": DATA_RAW.exists()}
    for split in ("Training", "Validation", "Test"):
        d = DATA_RAW / split
        info[split] = sum(1 for _ in d.glob("*.npz")) if d.exists() else 0
    for f in ("data_summary.csv", "gpt-4_summarized_notes.csv"):
        info[f] = (DATA_RAW / f).exists()
    return info


def manifest_info() -> dict:
    if not MANIFEST.exists():
        return {"exists": False}
    csv.field_size_limit(10**9)
    with MANIFEST.open(encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        cols = reader.fieldnames or []
        n = 0
        empty: dict[str, int] = {c: 0 for c in ("note_bn", "note_bn_cm", "note_bt_en") if c in cols}
        for row in reader:
            n += 1
            for c in empty:
                if not (row.get(c) or "").strip():
                    empty[c] += 1
    return {"exists": True, "rows": n, "columns": cols, "empty_counts": empty}


def runs_info() -> list[dict]:
    runs = []
    if not OUTPUTS.exists():
        return runs
    for res in OUTPUTS.rglob("results.json"):
        run_dir = res.parent
        rel = run_dir.relative_to(ROOT).as_posix()
        meta = run_dir / "run_meta.json"
        smoke_like = "_smoke" in rel
        device = None
        try:
            payload = json.loads(res.read_text(encoding="utf-8").replace("NaN", "null"))
            device = payload.get("telemetry", {}).get("device_name")
        except Exception:  # noqa: BLE001
            pass
        flag = "ok"
        if smoke_like:
            flag = "smoke (never report)"
        elif not meta.exists():
            flag = "NO run_meta.json: unregistrable (likely smoke/legacy)"
        runs.append({"run_dir": rel, "has_run_meta": meta.exists(), "device": device, "flag": flag})
    return sorted(runs, key=lambda r: r["run_dir"])


def parse_gates() -> dict[str, str]:
    gates: dict[str, str] = {}
    if not STATE_MD.exists():
        return gates
    for line in STATE_MD.read_text(encoding="utf-8").splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) >= 3 and re.fullmatch(r"G-P1|G[0-3]", cells[0]):
            gates[cells[0]] = cells[-1].upper()
    return gates


def parse_tasks() -> list[dict]:
    tasks = []
    if not TASKS_MD.exists():
        return tasks
    for line in TASKS_MD.read_text(encoding="utf-8").splitlines():
        if not line.startswith("| P"):
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) < 6 or not TASK_ID_RE.fullmatch(cells[0]):
            continue
        tasks.append(
            {
                "id": cells[0],
                "title": cells[1],
                "owner": cells[2].strip("`"),
                "deps_raw": cells[3],
                "week": cells[4],
                "status": cells[5].upper(),
            }
        )
    return tasks


def expand_deps(raw: str) -> tuple[list[str], list[str]]:
    task_deps: list[str] = []
    for m in RANGE_RE.finditer(raw):
        phase, lo, hi = m.group(1), int(m.group(2)), int(m.group(3))
        task_deps += [f"P{phase}-T{i:02d}" for i in range(lo, hi + 1)]
    stripped = RANGE_RE.sub("", raw)
    task_deps += [f"P{a}-T{b}" for a, b in TASK_ID_RE.findall(stripped)]
    gate_deps = GATE_RE.findall(raw)
    return sorted(set(task_deps)), sorted(set(gate_deps))


def ready_tasks(tasks: list[dict], gates: dict[str, str]) -> list[dict]:
    status = {t["id"]: t["status"] for t in tasks}
    ready = []
    for t in tasks:
        if t["status"] not in ("TODO",):
            continue
        tdeps, gdeps = expand_deps(t["deps_raw"])
        unmet = [d for d in tdeps if status.get(d) != "DONE"]
        unmet += [g for g in gdeps if "PASS" not in gates.get(g, "")]
        if not unmet:
            ready.append(t)
    return ready


def state_header() -> dict:
    out: dict = {}
    if not STATE_MD.exists():
        return {"missing": True}
    text = STATE_MD.read_text(encoding="utf-8")
    for key, pat in (
        ("last_updated", r"\*\*Last updated:\*\*\s*(.+)"),
        ("phase", r"\*\*Phase:\*\*\s*(.+)"),
        ("active_task", r"\*\*Active task:\*\*\s*(.+)"),
    ):
        m = re.search(pat, text)
        out[key] = m.group(1).strip() if m else None
    return out


def registry_ids() -> list[str]:
    if not REGISTRY_MD.exists():
        return []
    return re.findall(r"^### (R-\d{3})", REGISTRY_MD.read_text(encoding="utf-8"), flags=re.M)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    tasks = parse_tasks()
    gates = parse_gates()
    counts: dict[str, int] = {}
    for t in tasks:
        counts[t["status"]] = counts.get(t["status"], 0) + 1
    ready = ready_tasks(tasks, gates)

    report = {
        "state": state_header(),
        "git": git_info(),
        "data": data_info(),
        "manifest": manifest_info(),
        "runs": runs_info(),
        "gates": gates,
        "task_counts": counts,
        "doing": [t["id"] for t in tasks if t["status"] == "DOING"],
        "blocked": [t["id"] for t in tasks if t["status"] == "BLOCKED"],
        "review": [t["id"] for t in tasks if t["status"] == "REVIEW"],
        "ready_ai": [f'{t["id"]} {t["title"]}' for t in ready if t["owner"] != "HUMAN"],
        "ready_human": [f'{t["id"]} {t["title"]}' for t in ready if t["owner"] == "HUMAN"],
        "registered_results": registry_ids(),
        "reports": sorted(p.name for p in REPORTS_DIR.glob("*.md")) if REPORTS_DIR.exists() else [],
        "tools": {k: bool(shutil.which(k)) for k in ("colab", "uv", "git", "gcloud")},
    }

    if args.json:
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return 0

    p = print
    s = report["state"]
    p("=" * 72)
    p(" THESIS STATUS: Fair for Whom? (Bangla glaucoma VLM fairness)")
    p("=" * 72)
    p(f" STATE.md last updated : {s.get('last_updated')}")
    p(f" Phase                 : {s.get('phase')}")
    p(f" Active task           : {s.get('active_task')}")
    g = report["git"]
    p(f"\n[git] branch={g['branch']} commits={g['n_commits']} head={g['head']}")
    p(f"      uncommitted entries={g['uncommitted_entries']} tags={g['tags'] or '-'}")
    for ln in g["uncommitted_preview"]:
        p(f"        {ln}")
    d = report["data"]
    p(f"\n[data] Training={d['Training']} Validation={d['Validation']} Test={d['Test']} "
      f"summary_csv={d['data_summary.csv']} notes_csv={d['gpt-4_summarized_notes.csv']}")
    m = report["manifest"]
    if m.get("exists"):
        p(f"[manifest] rows={m['rows']} empty={m['empty_counts']}")
    else:
        p("[manifest] NOT CREATED (Stage 1 / P3-T03)")
    p("\n[runs]")
    if not report["runs"]:
        p("  none")
    for r in report["runs"]:
        p(f"  - {r['run_dir']}  device={r['device']}  -> {r['flag']}")
    p("\n[gates] " + ", ".join(f"{k}={v}" for k, v in gates.items()))
    p("[tasks] " + ", ".join(f"{k}={v}" for k, v in sorted(counts.items())))
    if report["doing"]:
        p(f"  DOING   : {', '.join(report['doing'])}")
    if report["blocked"]:
        p(f"  BLOCKED : {', '.join(report['blocked'])}")
    if report["review"]:
        p(f"  REVIEW  : {', '.join(report['review'])} (needs human sign-off)")
    p("\n[ready to start: AI] (dependencies met; follow STATE.md 'Next up' for priority)")
    for t in report["ready_ai"][:12]:
        p(f"  * {t}")
    if report["ready_human"]:
        p("[ready to start: HUMAN]")
        for t in report["ready_human"]:
            p(f"  * {t}")
    p(f"\n[results registry] {', '.join(report['registered_results']) or 'empty'}")
    p(f"[reports] {', '.join(report['reports']) or 'none'}")
    p(f"[tools] {report['tools']}")
    p("=" * 72)
    p(" Next: read docs/agent/STATE.md, then the task card in docs/agent/TASKS.md")
    p("=" * 72)
    return 0


if __name__ == "__main__":
    sys.exit(main())
