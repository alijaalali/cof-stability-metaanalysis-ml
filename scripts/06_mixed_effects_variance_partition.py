"""
Multivariate chemistry-dependence test and between-paper variance share.

04_comparability_check.py showed that an ICC analysis based on the SAME material
tested by independent groups is not supported by this literature (independent
replication essentially does not happen here). This script asks a related question
a different way, one that does not require exact material overlap: once linkage
chemistry, test severity, and medium are controlled for simultaneously in one model
(not the separate bivariate cross-tab of 05_crosspaper_family_descriptive.py), does
linkage family still predict reported stability outcome -- and how much of the
remaining variance in that outcome is "between-paper" (lab practice, writing/reporting
threshold, unmodeled protocol detail) versus residual noise.

Scope: acid/base records only, severity_tier in {mild, moderate, harsh}, matching
05_crosspaper_family_descriptive.py's own scope exactly. Model: Generalized
Estimating Equations (GEE),
Gaussian family, exchangeable working correlation, clustered by paper (DOI) --
chosen over a mixed-effects (MixedLM) model because several linkage-family levels
here come from a single contributing paper, which makes that family's fixed effect
and that paper's own random intercept perfectly collinear in a true mixed model
(confirmed: MixedLM raises a singular-matrix error on this data for exactly that
reason). GEE's exchangeable correlation parameter plays the same role an ICC would --
the estimated within-paper correlation of the (0/0.5/1) stability outcome after the
fixed effects are accounted for -- without requiring that collinearity-free structure,
and its coefficient standard errors are already cluster-robust by construction.

Outcome variable: binary_stable (0 = unstable, 0.5 = partially stable, 1 = stable)
used as a continuous pseudo-probability outcome -- an approximation, not a true
binomial GEE, flagged explicitly, chosen for consistency with every other script in
this project that already uses the same 0/0.5/1 coding.
"""
import json
import warnings

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf

warnings.filterwarnings("ignore")

RNG = np.random.default_rng(26260)
N_BOOT = 1000

df = pd.read_csv("data/cof_stability_clean.csv")

sub = df[
    df.test_medium.isin(["acid", "base"])
    & df.severity_tier.isin(["mild", "moderate", "harsh"])
].copy()

MINOR = {"hydrazide", "other_N_heterocycle", "other_functionalized", "unspecified"}
sub["family_grp0"] = sub.linkage_family.apply(lambda x: "other_minor" if x in MINOR else x)

# A linkage-family level contributed by only 1 paper would be perfectly collinear with
# that paper's own random effect in a true mixed model (confirmed -- see docstring);
# GEE does not have this specific failure mode, but the point still stands
# scientifically: that family's effect and "being from that one paper" cannot be told
# apart from this data no matter which model is used, so it is pooled and flagged.
papers_per_family = sub.groupby("family_grp0")["doi"].nunique()
single_paper_families = sorted(papers_per_family[papers_per_family < 2].index.tolist())
if single_paper_families:
    print(
        f"Pooling into 'other_minor' (only 1 contributing paper each -- chemistry effect "
        f"is not separable from paper identity for these, regardless of model): "
        f"{single_paper_families}"
    )
sub["family_grp"] = sub.family_grp0.apply(
    lambda x: "other_minor" if x in single_paper_families else x
)
sub["family_grp"] = pd.Categorical(sub.family_grp)
sub["severity_tier"] = pd.Categorical(sub.severity_tier, categories=["mild", "moderate", "harsh"])
sub["test_medium"] = pd.Categorical(sub.test_medium)
sub = sub.sort_values("doi").reset_index(drop=True)

print(f"n records = {len(sub)}, n papers = {sub.doi.nunique()}")
print(sub.family_grp.value_counts())
print()

FORMULA = (
    "binary_stable ~ C(family_grp, Treatment(reference='imine'))"
    " + C(severity_tier) + C(test_medium)"
)


def fit_gee(data):
    mod = smf.gee(
        FORMULA,
        groups="doi",
        data=data,
        cov_struct=sm.cov_struct.Exchangeable(),
        family=sm.families.Gaussian(),
    )
    return mod, mod.fit(maxiter=200)


model, fit = fit_gee(sub)
print(fit.summary())
icc = float(model.cov_struct.dep_params)
print(f"\nExchangeable within-paper correlation (ICC analog) = {icc:.3f}")

# ---------------------------------------------------------------------------
# Paper-level cluster bootstrap (resample papers with replacement, not
# individual records) for the ICC analog and the family coefficients.
# ---------------------------------------------------------------------------
papers = sub.doi.unique()
family_levels = [c for c in sub.family_grp.cat.categories if c != "imine"]
boot_icc = []
boot_fe = {k: [] for k in family_levels}
n_fail = 0
for b in range(N_BOOT):
    samp_papers = RNG.choice(papers, size=len(papers), replace=True)
    frames = []
    for i, p in enumerate(samp_papers):
        chunk = sub[sub.doi == p].copy()
        chunk["doi"] = f"{p}__boot{i}"
        frames.append(chunk)
    boot_df = pd.concat(frames, ignore_index=True).sort_values("doi").reset_index(drop=True)
    try:
        bmod, bfit = fit_gee(boot_df)
        boot_icc.append(float(bmod.cov_struct.dep_params))
        for k in family_levels:
            key = f"C(family_grp, Treatment(reference='imine'))[T.{k}]"
            if key in bfit.params.index:
                boot_fe[k].append(bfit.params[key])
    except Exception:
        n_fail += 1
        continue

boot_icc = np.array(boot_icc)
icc_ci = (
    tuple(np.percentile(boot_icc, [2.5, 97.5])) if len(boot_icc) > 50 else (np.nan, np.nan)
)
print(f"\nBootstrap: {len(boot_icc)}/{N_BOOT} resamples converged ({n_fail} failed to fit).")
print(f"ICC-analog 95% CI (paper-level cluster bootstrap) = [{icc_ci[0]:.3f}, {icc_ci[1]:.3f}]")

print("\nFixed-effect coefficients for linkage family (relative to imine), GEE point")
print("estimate + cluster-robust p-value, with paper-level bootstrap 95% CIs:")
fe_table = []
for k in family_levels:
    key = f"C(family_grp, Treatment(reference='imine'))[T.{k}]"
    point = fit.params.get(key, np.nan)
    pval = fit.pvalues.get(key, np.nan)
    vals = boot_fe[k]
    if len(vals) > 50:
        lo, hi = np.percentile(vals, [2.5, 97.5])
    else:
        lo, hi = np.nan, np.nan
    excl_zero = bool(not (lo <= 0 <= hi)) if not np.isnan(lo) else False
    n_k = int((sub.family_grp == k).sum())
    n_papers_k = int(sub[sub.family_grp == k].doi.nunique())
    fe_table.append(
        {
            "family": k,
            "n_records": n_k,
            "n_papers": n_papers_k,
            "coef_vs_imine": round(float(point), 4),
            "gee_pvalue": round(float(pval), 4) if not np.isnan(pval) else None,
            "boot_ci_lo": round(float(lo), 4) if not np.isnan(lo) else None,
            "boot_ci_hi": round(float(hi), 4) if not np.isnan(hi) else None,
            "boot_ci_excludes_zero": excl_zero,
        }
    )
    print(
        f"  {k:30s} n={n_k:3d} ({n_papers_k:2d} papers)  coef={point:+.3f}  "
        f"p={pval:.3f}  boot CI=[{lo:+.3f}, {hi:+.3f}]  excl.0={excl_zero}"
    )

out = {
    "n_records": int(len(sub)),
    "n_papers": int(sub.doi.nunique()),
    "icc_analog_point": round(icc, 4),
    "icc_analog_boot_ci": [round(float(icc_ci[0]), 4), round(float(icc_ci[1]), 4)],
    "n_boot_converged": int(len(boot_icc)),
    "n_boot_total": N_BOOT,
    "pooled_single_paper_families": single_paper_families,
    "family_fixed_effects_vs_imine": fe_table,
    "notes": (
        "GEE (Gaussian, exchangeable working correlation, clustered by paper/DOI), "
        "binary_stable (0/0.5/1) as a continuous pseudo-probability outcome -- not a "
        "true binomial model, flagged explicitly. Scope restricted to acid/base records "
        "with a defined severity tier, matching the cross-paper descriptive table's scope "
        "exactly, so the two results are directly comparable: that table is the raw "
        "bivariate cross-tab, this is the same question asked with severity and medium "
        "held constant in one multivariate model. The exchangeable correlation parameter "
        "is an ICC analog: "
        "the share of residual (post-fixed-effects) variance in reported stability that "
        "is shared within a paper, i.e. paper-level idiosyncrasy (lab practice, "
        "reporting threshold for calling something 'stable', unmodeled protocol detail) "
        "rather than true row-to-row noise. boronate_ester and ether linkage families "
        "are pooled into 'other_minor' here because each comes from only one "
        "contributing paper in this acid/base/defined-severity subset -- their own "
        "chemistry effect cannot be told apart from that single paper's own practice, "
        "regardless of which model is used; this is a data limitation, not a modeling "
        "choice, and should be stated as such when reporting the result."
    ),
}
with open("data/mixed_effects_variance_partition.json", "w") as f:
    json.dump(out, f, indent=2)
print("\nSaved data/mixed_effects_variance_partition.json")
