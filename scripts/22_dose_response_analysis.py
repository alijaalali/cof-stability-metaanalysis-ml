"""
Dose-response -- does P(stable) fall off with concentration as a real continuous
quantity, rather than the 3-tier mild/moderate/harsh bin the cross-paper descriptive
and multivariate analyses use? Restricted to acid/base records with
concentration_unit == "M" (238/279 acid+base records; the remaining units -- N, pH,
wt%, etc. -- are not directly comparable on one molarity axis and are excluded here,
not silently merged). Logistic regression of binary outcome on log10(concentration),
separately for acid and base, with paper-level cluster-robust SE via statsmodels GEE
(same clustering unit as the multivariate chemistry-dependence test).
"""
import csv
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf

PATH = "data/cof_stability_clean.csv"
df = pd.read_csv(PATH)

sub = df[(df.test_medium.isin(["acid", "base"])) & (df.concentration_unit == "M")].copy()
sub["concentration_value"] = pd.to_numeric(sub["concentration_value"], errors="coerce")
sub = sub[sub.concentration_value.notna() & (sub.concentration_value > 0)]
sub["log10_conc"] = np.log10(sub.concentration_value.astype(float))
sub["stable01"] = sub.outcome_qualitative.map({"stable": 1, "unstable": 0, "partially_stable": 0.5})
sub = sub[sub.stable01.notna()]
print(f"usable records (acid+base, M units, stability numeric): {len(sub)}")
print(sub.test_medium.value_counts())

results = {}
for med in ["acid", "base"]:
    d = sub[sub.test_medium == med].copy()
    if len(d) < 20 or d.doi.nunique() < 5:
        print(f"{med}: too few records/papers ({len(d)} rows, {d.doi.nunique()} papers), skipping formal fit")
        continue
    d["paper_id"] = d.doi.astype("category").cat.codes
    try:
        fam = sm.families.Gaussian()
        mod = smf.gee("stable01 ~ log10_conc", groups="paper_id", data=d, family=fam,
                       cov_struct=sm.cov_struct.Exchangeable())
        res = mod.fit()
        coef = res.params["log10_conc"]
        se = res.bse["log10_conc"]
        pval = res.pvalues["log10_conc"]
        print(f"{med}: n={len(d)} papers={d.doi.nunique()} "
              f"coef(log10 conc)={coef:.4f} se={se:.4f} p={pval:.4f}")
        results[med] = {"n": len(d), "n_papers": int(d.doi.nunique()),
                         "coef_log10_conc": float(coef), "se": float(se), "p": float(pval)}
    except Exception as e:
        print(f"{med}: GEE fit failed ({e})")
        results[med] = {"n": len(d), "n_papers": int(d.doi.nunique()), "fit_failed": str(e)}

# binned curve for the figure: mean P(stable) per half-decade concentration bin, by medium
bins = np.arange(-2.5, 1.76, 0.5)  # log10 M from ~0.003 to ~50
binned = {}
for med in ["acid", "base"]:
    d = sub[sub.test_medium == med].copy()
    d["bin"] = pd.cut(d.log10_conc, bins)
    g = d.groupby("bin", observed=True).agg(mean_stable=("stable01", "mean"),
                                              n=("stable01", "size"),
                                              n_papers=("doi", "nunique"),
                                              mean_log10=("log10_conc", "mean")).reset_index()
    g = g[g.n >= 3]
    binned[med] = g[["mean_log10", "mean_stable", "n", "n_papers"]].to_dict(orient="records")

import json
out = {"n_total_usable": len(sub), "gee_fits": results, "binned_curve": binned}
with open("data/dose_response_analysis.json", "w") as f:
    json.dump(out, f, indent=2)
print("wrote data/dose_response_analysis.json")
