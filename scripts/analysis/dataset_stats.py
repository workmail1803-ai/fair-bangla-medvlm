"""Descriptive statistics + label-leakage heuristics for Harvard-FairVLMed (task P0-T03, registry R-000).

Stdlib only. Usage: python scripts/analysis/dataset_stats.py [path/to/data_summary.csv]
"""
import csv, re, sys, statistics
from collections import Counter, defaultdict
csv.field_size_limit(10**9)
from pathlib import Path
p = sys.argv[1] if len(sys.argv) > 1 else str(Path(__file__).resolve().parents[2] / "data" / "raw" / "Harvard-FairVLMed" / "data_summary.csv")
rows = list(csv.DictReader(open(p, encoding="utf-8")))
print("N =", len(rows))
for col in ["use", "glaucoma", "race", "gender", "ethnicity", "language", "maritalstatus"]:
    print(col, Counter(r[col] for r in rows).most_common())

# Prevalence by group
for col in ["race", "gender", "ethnicity", "language"]:
    d = defaultdict(lambda: [0, 0])
    for r in rows:
        d[r[col]][0] += 1
        d[r[col]][1] += r["glaucoma"] == "yes"
    print("prevalence by", col, {k: (v[0], round(v[1] / v[0], 3)) for k, v in d.items()})

# Test split group counts
test = [r for r in rows if r["use"] == "test"]
for col in ["race", "gender", "ethnicity", "language"]:
    print("TEST", col, Counter(r[col] for r in test).most_common())

ages = [float(r["age"]) for r in rows if r["age"]]
print("age mean/sd", round(statistics.mean(ages), 1), round(statistics.stdev(ages), 1))

# Lengths
def wc(s): return len(s.split())
for col in ["note", "gpt4_summary"]:
    L = sorted(wc(r[col]) for r in rows)
    print(col, "words mean", round(statistics.mean(L), 1), "median", L[len(L)//2], "p95", L[int(.95*len(L))])

# Label leakage in GPT-4 summaries
kw = re.compile(r"glaucom|poag|ntg|pacg|ocular hypertension|pigment dispersion|cup[- ]to[- ]disc|c/d", re.I)
gl = re.compile(r"glaucom", re.I)
neg = re.compile(r"no (evidence of |signs of |history of )?glaucoma|not glaucoma|non-?glaucom|without glaucoma|no glaucoma|glaucoma suspect|ruled out", re.I)
for col in ["gpt4_summary", "note"]:
    c = Counter()
    for r in rows:
        y = r["glaucoma"]
        c[(y, "mentions_glaucoma")] += bool(gl.search(r[col]))
        c[(y, "any_kw")] += bool(kw.search(r[col]))
        c[(y, "negated")] += bool(neg.search(r[col]))
        c[(y, "n")] += 1
    for y in ["yes", "no"]:
        n = c[(y, "n")]
        print(col, "label", y, "n", n, "mention 'glaucom' %", round(100 * c[(y, 'mentions_glaucoma')] / n, 1),
              "any glaucoma kw %", round(100 * c[(y, 'any_kw')] / n, 1), "negation %", round(100 * c[(y, 'negated')] / n, 1))

# PII placeholders
pii = Counter()
for r in rows:
    for t in ["PERSON", "DATE_TIME", "LOCATION"]:
        pii[t] += t in r["note"]
print("PII placeholders in raw notes", pii)

