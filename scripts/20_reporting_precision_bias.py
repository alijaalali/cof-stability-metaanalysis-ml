"""
Does reporting precision itself correlate with the reported outcome?

Tests whether records that give only a qualitative stability call ("stable"/
"unstable"/"partially_stable", no number) report "stable" at a different rate
than records that also give a quantitative retention value. If qualitative-only
claims are systematically more favorable, that is a real reporting-bias signal
sharpening the reporting-completeness audit's result, not merely restating it.

Paper-level cluster bootstrap (not record-level), since many records per paper
are not independent draws of the same underlying reporting practice.
"""
import csv, random
from collections import defaultdict

PATH = "data/cof_stability_clean.csv"
rows = list(csv.DictReader(open(PATH, encoding="utf-8")))

def is_quant(r):
    return r["outcome_value"] not in (None, "", "NA")

def stable_score(r):
    return {"stable": 1.0, "partially_stable": 0.5, "unstable": 0.0}[r["outcome_qualitative"]]

quant = [r for r in rows if is_quant(r)]
qual = [r for r in rows if not is_quant(r)]
print(f"quantitative records: {len(quant)}  qualitative-only records: {len(qual)}")

def rate(group):
    from collections import Counter
    c = Counter(r["outcome_qualitative"] for r in group)
    n = len(group)
    return {"stable": c["stable"] / n, "partially_stable": c["partially_stable"] / n,
            "unstable": c["unstable"] / n, "n": n}

rate_quant = rate(quant)
rate_qual = rate(qual)
print("quantitative:", rate_quant)
print("qualitative-only:", rate_qual)
obs_gap = rate_qual["stable"] - rate_quant["stable"]
print(f"observed gap (qual_stable_rate - quant_stable_rate) = {obs_gap:.4f}")

by_paper = defaultdict(list)
for r in rows:
    by_paper[r["doi"]].append(r)
papers = list(by_paper.keys())
print(f"papers contributing to this test: {len(papers)}")

random.seed(26102026)
N_BOOT = 2000
boot_gaps = []
for _ in range(N_BOOT):
    sample_papers = [random.choice(papers) for _ in range(len(papers))]
    sample_rows = [r for p in sample_papers for r in by_paper[p]]
    sq = [r for r in sample_rows if not is_quant(r)]
    qt = [r for r in sample_rows if is_quant(r)]
    if len(sq) < 5 or len(qt) < 5:
        continue
    import collections
    csq = collections.Counter(r["outcome_qualitative"] for r in sq)
    cqt = collections.Counter(r["outcome_qualitative"] for r in qt)
    gap = (csq["stable"] / len(sq)) - (cqt["stable"] / len(qt))
    boot_gaps.append(gap)

boot_gaps.sort()
lo = boot_gaps[int(0.025 * len(boot_gaps))]
hi = boot_gaps[int(0.975 * len(boot_gaps))]
print(f"paper-level cluster bootstrap 95% CI on the gap: [{lo:.4f}, {hi:.4f}] ({len(boot_gaps)} valid resamples)")
excludes_zero = (lo > 0) or (hi < 0)
print(f"CI excludes zero: {excludes_zero}")

# per-family breakdown (descriptive; only families with >=15 records in each
# reporting-precision group are shown, to avoid thin-cell cherry-picking)
fam_rows = defaultdict(lambda: {"quant": [], "qual": []})
for r in rows:
    fam_rows[r["linkage_family"]]["quant" if is_quant(r) else "qual"].append(r)

fam_table = {}
for fam, d in fam_rows.items():
    if len(d["quant"]) >= 15 and len(d["qual"]) >= 15:
        fam_table[fam] = {
            "n_quant": len(d["quant"]), "quant_stable_rate": rate(d["quant"])["stable"],
            "n_qual": len(d["qual"]), "qual_stable_rate": rate(d["qual"])["stable"],
        }
print("families with >=15 records in both reporting-precision groups:")
for fam, v in fam_table.items():
    print(f"  {fam}: {v}")

import json
out = {
    "n_quant": len(quant), "n_qual": len(qual),
    "rate_quant": rate_quant, "rate_qual": rate_qual,
    "observed_gap_qual_minus_quant": obs_gap,
    "bootstrap_ci_95": [lo, hi], "ci_excludes_zero": excludes_zero,
    "n_papers": len(papers), "n_boot_valid": len(boot_gaps),
    "family_breakdown_n_ge_15_both": fam_table,
}
with open("data/reporting_precision_bias.json", "w") as f:
    json.dump(out, f, indent=2)
print("wrote data/reporting_precision_bias.json")
