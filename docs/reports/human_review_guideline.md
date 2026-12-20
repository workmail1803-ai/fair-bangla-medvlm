# Human Translation Review Guideline (MQM-Lite Protocol)

**Project:** *Fair for Whom? Towards Language-Inclusive Fairness in Medical Vision-Language Models* (BanglaFairVLMed, Stage 1 / Task `P3-T06`)  
**Gate Criterion (`G1`):** Inter-rater Cohen's $\kappa \ge 0.60$ and critical-error rate $< 5\%$ on the 200-note stratified sample.

---

## 1. Purpose & Ethics
- You are reviewing **200 de-identified glaucoma clinical note summaries** translated from English (`note_en`) into Bangla (`note_bn`) from the Harvard-FairVLMed dataset (CC BY-NC-ND 4.0).
- **Privacy:** All notes have already been de-identified (`PERSON`, `DATE_TIME`, `LOCATION`). Keep those placeholders intact. Do not share the review spreadsheet outside the thesis team.
- **Independence:** Rate each note independently **without** seeing model predictions or the other rater's scores.

---

## 2. Rating Scale (Fill in `data/processed/human_review_sample.csv`)

For each row, compare `note_en` against `note_bn` (using the approved ophthalmology glossary in `data/glossary/glaucoma_en_bn.json`) and complete six columns:

### A. Overall Adequacy (`adequacy_1_5`: integer `1`–`5`)
How faithfully does `note_bn` preserve the clinical meaning of `note_en`?
- **5 — Complete:** All clinical facts, findings, negation, laterality, and measurements are accurately preserved.
- **4 — Minor loss:** Core diagnosis and facts intact; minor non-clinical nuance or wording slightly shifted.
- **3 — Partial:** Noticeable omission or ambiguity that weakens clinical precision, but does not reverse diagnosis or eye side. *(Triggers mandatory correction.)*
- **2 — Major distortion:** Important clinical finding omitted, altered, or confusing. *(Triggers mandatory correction.)*
- **1 — Incorrect / Unusable:** Opposite meaning, hallucinated diagnosis, or unreadable. *(Triggers mandatory correction.)*

### B. Overall Fluency (`fluency_1_5`: integer `1`–`5`)
How natural and grammatically clear does the Bangla text read for a Bangladeshi clinician?
- **5 — Native clinical Bangla:** Natural grammar, clear phrasing, standard ophthalmic usage.
- **4 — Good:** Easily understandable; slight machine-translation stiffness.
- **3 — Acceptable:** Grammatically awkward in places, but clinical meaning is clear.
- **2 — Poor:** Broken syntax; requires effort to understand.
- **1 — Incomprehensible:** Garbled or nonsensical Bangla.

### C. Clinical Terminology (`clinical_terms_correct`: `yes` | `no`)
- Mark **`yes`** if ophthalmic terms appearing in the note match the approved Bangla clinical glossary (or an equally standard Bangladeshi ophthalmology term).
- Mark **`no`** if a medical term is mistranslated (e.g., translating *cupping* literally as "কাপ তৈরি" or mistranslating *normal-tension glaucoma* / *intraocular pressure*).

### D. Critical Error (`critical_error_yn`: `yes` | `no`)
Mark **`yes`** if **ANY** error could change a clinical screening decision. Critical errors include:
1. **Negation flip:** e.g., *"No evidence of glaucoma"* translated as *"গ্লুকোমা রয়েছে"* (or vice versa).
2. **Laterality error:** swapping or dropping **right eye (`OD` / ডান চোখ)**, **left eye (`OS` / বাম চোখ)**, or **both eyes (`OU` / উভয় চোখ)**.
3. **Numeric / measurement error:** altered or omitted **IOP** (e.g., `24 mmHg` → `14 mmHg`), **C/D ratio** (e.g., `0.8` → `0.3`), **CCT**, **MD**, or patient **age**.
4. **Placeholder corruption:** deleting or mangling `PERSON`, `DATE_TIME`, or `LOCATION` in a way that alters meaning.

---

## 3. MQM-Lite Error Taxonomy (record codes in `reviewer_notes`)

When an error is present, tag it using `CATEGORY:SEVERITY` (separated by `;`, e.g., `NEGATION:critical; FLUENCY:minor`):

| Category | What to flag | Typical Severity |
| :--- | :--- | :--- |
| `NEGATION` | Reversed, dropped, or added negation (`no`, `denies`, `ruled out`, `without`) | **Critical** |
| `LATERALITY` | Wrong or dropped eye side (`OD`/`OS`/`OU`, right/left/both) | **Critical** |
| `NUMBER` | Altered, swapped, or dropped measurement (IOP, CDR, CCT, MD, age, dosage) | **Critical** |
| `TERMINOLOGY` | Incorrect ophthalmic term, drug name, procedure, or glossary violation | Major (or Critical if changes diagnosis) |
| `OMISSION` | Important clinical finding or history dropped from translation | Major (or Critical if diagnostic) |
| `FLUENCY` | Unnatural phrasing, literal calque, or Bangla grammar/spelling issue | Minor |

Severity definitions:
- **Critical:** Could alter a glaucoma screening or clinical triage decision.
- **Major:** Degrades clinical clarity or terminology accuracy without reversing triage.
- **Minor:** Awkward phrasing or harmless typo; clinical meaning completely intact.

---

## 4. Correction & Inter-Rater Adjudication Rules
1. Any note with **`adequacy_1_5 <= 3`** OR **`critical_error_yn == yes`** MUST have a corrected Bangla translation entered in `corrected_note_bn`.
2. Both raters annotate the **exact same 200 stratified notes** independently.
3. Inter-rater agreement is computed automatically via `src/fair_bangla_vlm/translation/review.py::compute_review_agreement`:
   - Quadratic-weighted Cohen's $\kappa$ for `adequacy_1_5` and `fluency_1_5`
   - Unweighted Cohen's $\kappa$ for `clinical_terms_correct` and `critical_error_yn`
4. Disagreements on any `critical_error_yn` row are resolved jointly by the two raters (with the clinically trained rater arbitrating terminology/clinical ambiguity) before freezing manifest v2 (`P3-T05`).
