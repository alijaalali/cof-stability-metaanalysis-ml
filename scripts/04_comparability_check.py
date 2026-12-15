"""
Comparability-across-independent-papers check.

Does the same (or a near-identical) COF get tested under the same/similar
condition by TWO OR MORE INDEPENDENT papers (different DOI, not a
same-study conversion pair, not two papers from the exact same group
reusing the exact same material)? If so, how reproducible is the
stable/unstable call across them. If not, say so honestly rather than
forcing it.
"""
import csv
from collections import defaultdict

PATH = "data/cof_stability_clean.csv"
rows = list(csv.DictReader(open(PATH, encoding="utf-8")))

# group by (normalized cof_name, test_medium, test_reagent, concentration_value, concentration_unit)
def norm_name(n):
    return n.strip().lower().replace(" ", "").replace("-", "").replace("(membrane)", "").replace("membraneform", "")

key_groups = defaultdict(list)
for r in rows:
    k = (norm_name(r["cof_name"]), r["test_medium"], r["test_reagent"], r["concentration_value"], r["concentration_unit"])
    key_groups[k].append(r)

cross_paper_overlap = []
for k, grows in key_groups.items():
    dois = set(r["doi"] for r in grows)
    if len(dois) > 1:
        cross_paper_overlap.append((k, grows, dois))

print(f"Distinct (COF, condition) keys: {len(key_groups)}")
print(f"Keys where the SAME-NAMED COF under the SAME condition appears under >1 distinct DOI: {len(cross_paper_overlap)}")

for k, grows, dois in cross_paper_overlap:
    print(f"\n{k}")
    for r in grows:
        print(f"    {r['first_author']} {r['year']} ({r['doi']}) -> {r['outcome_qualitative']}  [{r['cof_name']}]")

if not cross_paper_overlap:
    print("\nNo genuine cross-paper same-COF-same-condition overlap found in this dataset.")
    print("This means a direct comparability/ICC analysis across independent groups is")
    print("NOT SUPPORTED by this dataset as extracted -- COF papers in this literature")
    print("essentially never have two independent groups testing the identical named")
    print("material under the identical condition; each paper tests its own newly")
    print("synthesized framework. Report this as a real, documented finding (the field")
    print("lacks the kind of repeated-measurement structure that such a comparison")
    print("would require), not as a failure of this extraction effort.")
