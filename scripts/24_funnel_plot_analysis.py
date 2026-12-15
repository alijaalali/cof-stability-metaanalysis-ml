"""
Funnel-plot / small-study-effect diagnostic, the standard meta-analysis check for
publication/selection bias. Restricted to "standalone" claims (no
same_study_conversion_group -- a conversion pair's "before" half is a different kind
of record, already analyzed on its own terms in 23_survivorship_structure.py).

Per paper, treats the number of stability-test records it reports as a precision
proxy and its mean stability score (1=stable, 0.5=partial, 0=unstable) as the effect.
Uses the standard arcsine-square-root transform for proportions (variance 1/(4n)) and
Egger's regression test (effect/SE on 1/SE; a non-zero intercept flags asymmetry).
"""
import csv, json, math
from collections import defaultdict
import numpy as np
import statsmodels.api as sm

PATH = "data/cof_stability_clean.csv"
rows = list(csv.DictReader(open(PATH, encoding="utf-8")))
standalone = [r for r in rows if not r["same_study_conversion_group"]]

by_paper = defaultdict(list)
for r in standalone:
    by_paper[r["doi"]].append(r)

stable_score = {"stable": 1.0, "partially_stable": 0.5, "unstable": 0.0}
points = []
for doi, recs in by_paper.items():
    n = len(recs)
    p = sum(stable_score[r["outcome_qualitative"]] for r in recs) / n
    p_clamped = min(max(p, 1.0 / (4 * n)), 1 - 1.0 / (4 * n))  # avoid asin(0 or 1) degeneracy
    eff = 2 * math.asin(math.sqrt(p_clamped))
    se = 1.0 / math.sqrt(4 * n)
    points.append({"doi": doi, "n_records": n, "mean_stable_score": p,
                    "arcsine_effect": eff, "se": se, "precision": 1.0 / se})

print(f"standalone papers (points on the funnel): {len(points)}")

eff = np.array([pt["arcsine_effect"] for pt in points])
se = np.array([pt["se"] for pt in points])
prec = 1.0 / se
y = eff / se
X = sm.add_constant(prec)
model = sm.OLS(y, X).fit()
intercept = model.params[0]
intercept_se = model.bse[0]
intercept_p = model.pvalues[0]
print(f"Egger's regression intercept = {intercept:.4f} (SE {intercept_se:.4f}, p={intercept_p:.4f})")
print("intercept significantly different from zero:", intercept_p < 0.05)

overall_mean = np.mean([pt["mean_stable_score"] for pt in points])
small = [pt for pt in points if pt["n_records"] <= 2]
large = [pt for pt in points if pt["n_records"] >= 4]
print(f"small studies (<=2 records, n={len(small)}): mean stable score "
      f"{np.mean([p['mean_stable_score'] for p in small]):.3f}")
print(f"large studies (>=4 records, n={len(large)}): mean stable score "
      f"{np.mean([p['mean_stable_score'] for p in large]):.3f}")

out = {
    "n_papers": len(points), "points": points,
    "egger_intercept": float(intercept), "egger_intercept_se": float(intercept_se),
    "egger_intercept_p": float(intercept_p),
    "overall_mean_stable_score": float(overall_mean),
    "small_study_mean": float(np.mean([p["mean_stable_score"] for p in small])) if small else None,
    "n_small": len(small),
    "large_study_mean": float(np.mean([p["mean_stable_score"] for p in large])) if large else None,
    "n_large": len(large),
}
with open("data/funnel_plot_analysis.json", "w") as f:
    json.dump(out, f, indent=2)
print("wrote data/funnel_plot_analysis.json")
