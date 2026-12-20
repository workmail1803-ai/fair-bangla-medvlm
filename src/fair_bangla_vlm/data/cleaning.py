"""Stage 1.1 Data Cleaning: missing checks, deduplication, normalization, and PII screening (Sec. 4.3.1)."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from typing import Any

import pandas as pd

PII_PATTERNS = {
    "email": re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
    "phone": re.compile(r"\b(?:\+?\d{1,3}[-.\s]?)?(?:\(?\d{3}\)?[-.\s]?)\d{3}[-.\s]?\d{4}\b"),
    "ssn": re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
    "mrn": re.compile(r"\b(?:MRN|Medical Record(?:\s+Number)?)[:#\s]*\d{5,}\b", re.IGNORECASE),
}

ABBREVIATION_NORMALIZATION = [
    (re.compile(r"\bmm\s*hg\b", re.IGNORECASE), "mmHg"),
    (re.compile(r"\bc\s*/\s*d\b", re.IGNORECASE), "C/D"),
    (re.compile(r"\biop\b", re.IGNORECASE), "IOP"),
    (re.compile(r"\brnfl\b", re.IGNORECASE), "RNFL"),
    (re.compile(r"\boct\b", re.IGNORECASE), "OCT"),
    (re.compile(r"\bslo\b", re.IGNORECASE), "SLO"),
]


@dataclass
class CleaningReport:
    initial_rows: int
    dropped_missing: int
    dropped_duplicates: int
    normalized_notes: int
    pii_flagged_rows: int
    final_rows: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def normalize_clinical_text(text: str) -> str:
    """Normalize whitespace, linebreaks, and common ophthalmology units/abbreviations."""
    cleaned = re.sub(r"\s+", " ", str(text)).strip()
    for pattern, repl in ABBREVIATION_NORMALIZATION:
        cleaned = pattern.sub(repl, cleaned)
    return cleaned


def detect_pii_flags(text: str) -> list[str]:
    flags = []
    for name, pat in PII_PATTERNS.items():
        if pat.search(text):
            flags.append(name)
    return flags


def clean_fairvlmed_dataframe(df: pd.DataFrame) -> tuple[pd.DataFrame, CleaningReport]:
    """Run all four Section 4.3.1 cleaning checks while preserving official split alignment."""
    initial_rows = len(df)
    work = df.copy()

    # 1. Remove rows with blank notes or missing labels
    valid_mask = (
        work["note_en"].fillna("").astype(str).str.strip().ne("")
        & work["glaucoma"].notna()
        & work["filename"].fillna("").astype(str).str.strip().ne("")
    )
    dropped_missing = int((~valid_mask).sum())
    work = work[valid_mask].copy()

    # 2. Drop exact duplicates on patient_id + filename + note_en
    before_dedup = len(work)
    work = work.drop_duplicates(subset=["patient_id", "filename", "note_en"]).reset_index(drop=True)
    dropped_duplicates = before_dedup - len(work)

    # 3. Normalize English clinical note formatting & units
    original_notes = work["note_en"].astype(str)
    normalized = original_notes.map(normalize_clinical_text)
    normalized_count = int((normalized != original_notes).sum())
    work["note_en"] = normalized

    # 4. Scan for any residual PII markers
    pii_hits = work["note_en"].map(lambda t: ",".join(detect_pii_flags(t)))
    work["pii_flag"] = pii_hits
    pii_flagged_rows = int(pii_hits.ne("").sum())

    report = CleaningReport(
        initial_rows=initial_rows,
        dropped_missing=dropped_missing,
        dropped_duplicates=dropped_duplicates,
        normalized_notes=normalized_count,
        pii_flagged_rows=pii_flagged_rows,
        final_rows=len(work),
    )
    return work, report
