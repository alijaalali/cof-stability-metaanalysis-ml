"""
Quantify the dataset's survivorship-bias structure as an actual table. Splits all
539 records into the two structural categories cleanly derivable from the
extraction schema: "standalone" claims (no same_study_conversion_group) versus
same-study conversion-trial records, further split into "before" (the precursor the
same authors report failing) and "after" (the new linkage they are showcasing). The
"before" half of a conversion pair is about as close to an unbiased negative result
as this literature produces, since it is reported by the authors promoting the new
linkage, not by a group whose whole paper is at stake on a positive result.
"""
import csv, json
from collections import Counter

PATH = "data/cof_stability_clean.csv"
rows = list(csv.DictReader(open(PATH, encoding="utf-8")))

def rate_table(group):
    c = Counter(r["outcome_qualitative"] for r in group)
    n = len(group)
    return {"n": n, "n_papers": len(set(r["doi"] for r in group)),
            "stable_rate": c["stable"] / n, "partial_rate": c["partially_stable"] / n,
            "unstable_rate": c["unstable"] / n}

standalone = [r for r in rows if not r["same_study_conversion_group"]]
before = [r for r in rows if r["conversion_role"] == "before"]
after = [r for r in rows if r["conversion_role"] == "after"]

assert len(standalone) + len(before) + len(after) == len(rows)

table = {
    "standalone_claims": rate_table(standalone),
    "same_study_before_precursor": rate_table(before),
    "same_study_after_new_linkage": rate_table(after),
}
for k, v in table.items():
    print(k, v)

print(f"\ntotal: {len(rows)}; standalone share: {100*len(standalone)/len(rows):.1f}%; "
      f"same-study share: {100*(len(before)+len(after))/len(rows):.1f}%")

with open("data/survivorship_structure.json", "w") as f:
    json.dump(table, f, indent=2)
print("wrote data/survivorship_structure.json")
