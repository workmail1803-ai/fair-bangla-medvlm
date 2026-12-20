#!/usr/bin/env python
"""Mine glossary term & alias frequencies across all 10,000 Harvard-FairVLMed GPT-4 summaries (P3-T01).

Stdlib only. Writes `data/glossary/term_frequencies.csv`.
"""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SUMMARY_CSV = ROOT / "data" / "raw" / "Harvard-FairVLMed" / "data_summary.csv"
GLOSSARY_JSON = ROOT / "data" / "glossary" / "glaucoma_en_bn.json"
OUT_CSV = ROOT / "data" / "glossary" / "term_frequencies.csv"


def main() -> None:
    glossary = json.loads(GLOSSARY_JSON.read_text(encoding="utf-8"))["terms"]
    csv.field_size_limit(10**9)
    with SUMMARY_CSV.open("r", encoding="utf-8") as fh:
        notes = [row["gpt4_summary"] for row in csv.DictReader(fh)]

    rows_out = []
    for entry in glossary:
        triggers = [entry["en"]] + list(entry.get("aliases", []))
        pat = re.compile(
            "|".join(rf"\b{re.escape(t)}\b" for t in triggers),
            flags=re.IGNORECASE,
        )
        doc_hits = 0
        total_mentions = 0
        for note in notes:
            matches = pat.findall(note)
            if matches:
                doc_hits += 1
                total_mentions += len(matches)
        rows_out.append(
            {
                "en": entry["en"],
                "bn": entry["bn"],
                "aliases": "; ".join(entry.get("aliases", [])),
                "category": entry.get("category", ""),
                "critical": entry.get("critical", False),
                "keep_in_en_for_cm": entry.get("keep_in_en_for_cm", True),
                "notes_with_term": doc_hits,
                "total_mentions": total_mentions,
                "pct_of_notes": round(100.0 * doc_hits / max(1, len(notes)), 2),
            }
        )

    rows_out.sort(key=lambda r: r["notes_with_term"], reverse=True)
    with OUT_CSV.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows_out[0].keys()))
        writer.writeheader()
        writer.writerows(rows_out)

    print(f"Glossary terms: {len(rows_out)} | Saved frequency table -> {OUT_CSV}")
    print("Top 15 terms in Harvard-FairVLMed gpt4_summary:")
    for r in rows_out[:15]:
        print(f"  {r['en']:32s} | notes={r['notes_with_term']:5d} ({r['pct_of_notes']:5.2f}%)")


if __name__ == "__main__":
    main()
