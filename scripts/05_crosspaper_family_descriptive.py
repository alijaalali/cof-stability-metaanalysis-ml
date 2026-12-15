"""
Secondary, explicitly correlational: cross-paper descriptive stability
rate by linkage_family, stratified by severity_tier (acid/base only,
where a severity call is defined). This is NOT a causal claim -- it
is confounded by which groups chose to test which severities, and by
ordinary publication-selection bias (a paper is more likely to exist
because its COF survived). Reported as a secondary, hypothesis-generating
table alongside the much stronger same-study paired result in script 03.
"""
import csv
from collections import defaultdict

PATH = "data/cof_stability_clean.csv"
rows = list(csv.DictReader(open(PATH, encoding="utf-8")))

acidbase = [r for r in rows if r["test_medium"] in ("acid", "base") and r["binary_stable"] != ""]

print(f"Acid/base records with a defined binary outcome: {len(acidbase)}")

tab = defaultdict(lambda: defaultdict(list))
for r in acidbase:
    tab[r["linkage_family"]][r["severity_tier"]].append(float(r["binary_stable"]))

tiers = ["mild", "moderate", "harsh", "unspecified"]
print(f"\n{'linkage_family':30s} " + "".join(f"{t:>18s}" for t in tiers) + f"{'  n_total':>10s}")
for fam in sorted(tab.keys(), key=lambda f: -sum(len(v) for v in tab[f].values())):
    cells = []
    ntotal = 0
    for t in tiers:
        vals = tab[fam].get(t, [])
        ntotal += len(vals)
        if vals:
            rate = 100 * sum(vals) / len(vals)
            cells.append(f"{rate:5.0f}% (n={len(vals):2d})")
        else:
            cells.append("        --      ")
    print(f"{fam:30s} " + "".join(f"{c:>18s}" for c in cells) + f"{ntotal:>10d}")

# also: per-paper count contributing to each family at harsh tier, to flag thin cells
print("\n--- independent-paper count behind each family's 'harsh' tier cell (thin-cluster check) ---")
harsh_by_fam = defaultdict(set)
for r in acidbase:
    if r["severity_tier"] == "harsh":
        harsh_by_fam[r["linkage_family"]].add((r["first_author"], r["year"], r["doi"]))
for fam, papers in sorted(harsh_by_fam.items(), key=lambda x: -len(x[1])):
    print(f"  {fam:30s} {len(papers):2d} independent papers")
