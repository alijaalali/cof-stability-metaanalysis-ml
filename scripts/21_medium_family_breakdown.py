"""
Stability rate by linkage family x test medium, ALL media (not just acid/base). The
cross-paper descriptive, multivariate, and survival analyses all restrict to
acid/base only (the only medium with a defined severity_tier); this leaves ~48% of
the 539-record dataset (water, organic solvent, humidity, reducing/oxidizing agents,
etc.) out of every family-level view elsewhere in this project. Explicitly
descriptive/correlational; small-n cells flagged, not treated as a ranking.
"""
import csv
from collections import defaultdict, Counter

PATH = "data/cof_stability_clean.csv"
rows = list(csv.DictReader(open(PATH, encoding="utf-8")))

MEDIA = ["acid", "base", "water", "organic_solvent", "humidity",
         "reducing_agent", "oxidizing_agent", "water_vapor"]

medium_counts = Counter(r["test_medium"] for r in rows)
print("medium counts (full dataset):")
for m, c in medium_counts.most_common():
    print(f"  {m}: {c}")

fam_counts = Counter(r["linkage_family"] for r in rows)
families = [f for f, c in fam_counts.most_common() if c >= 10]
print(f"\nfamilies with >=10 total records: {families}")

cells = {}
for fam in families:
    cells[fam] = {}
    for med in MEDIA:
        sub = [r for r in rows if r["linkage_family"] == fam and r["test_medium"] == med]
        if not sub:
            continue
        stable_score = {"stable": 1.0, "partially_stable": 0.5, "unstable": 0.0}
        rate = sum(stable_score[r["outcome_qualitative"]] for r in sub) / len(sub)
        n_papers = len(set(r["doi"] for r in sub))
        cells[fam][med] = {"n_records": len(sub), "n_papers": n_papers, "stable_rate": rate}

print("\nfamily x medium stability-rate cells (n_records, n_papers, rate):")
for fam, d in cells.items():
    for med, v in d.items():
        print(f"  {fam} / {med}: n={v['n_records']} papers={v['n_papers']} rate={v['stable_rate']:.2f}")

# non-acid/base coverage check -- how much of the dataset this recovers
non_ab = [r for r in rows if r["test_medium"] not in ("acid", "base")]
print(f"\nnon-acid/base records recovered by this breakdown: {len(non_ab)} / {len(rows)} "
      f"({100*len(non_ab)/len(rows):.1f}%)")

import json
out = {
    "medium_counts": dict(medium_counts),
    "families_shown": families,
    "cells": cells,
    "non_acid_base_records": len(non_ab),
    "total_records": len(rows),
}
with open("data/medium_family_breakdown.json", "w") as f:
    json.dump(out, f, indent=2)
print("wrote data/medium_family_breakdown.json")
