"""
Pooled-literature time-to-reported-failure analysis (Kaplan-Meier-style), by
linkage-chemistry family, for acid/base exposure.

Every other analysis in this project treats "stable/unstable" at a single tested
duration as the outcome. This script instead uses the one piece of information those
analyses leave on the table: the actual exposure DURATION each record was tested for.
A record reporting "stable after 7 days" is right-censored at 7 days (the framework is
known to have survived at least that long; whether it would eventually fail at some
longer, untested duration is unknown). A record reporting "unstable/partially stable
after N days" is an observed failure event at day N. Pooling these across many
different papers' own chosen test durations and treating each record as one
independent exposure trial is a standard device in literature-synthesis work (the same
logic survival meta-analyses use when pooling study-level time-to-event data) -- but it
is an approximation with real limitations, stated explicitly below, not a true
longitudinal cohort (each record is typically a DIFFERENT specific framework, not the
same material followed over time; concentration/temperature vary within a family and
are not stratified here; the censoring mechanism is "the paper's own choice of test
duration," not random).

Scope: acid/base records with a defined severity tier and a known duration (the
same scope used by the multivariate and cross-paper descriptive analyses, intersected
with having real duration data). Three families
have enough FAILURE events to support a real curve (imine, keto-enamine, hydrazone);
the rest are reported descriptively as "100% censored at every tested duration within
this subset" -- itself a real, reportable pattern (these chemistries were never pushed
to failure within the durations the field actually tested them at), not a result to be
silently dropped for lack of events.
"""
import json
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
RNG = np.random.default_rng(26260)
N_BOOT = 1000


def kaplan_meier(durations, events):
    """Product-limit estimator. Returns (times, survival) step-function arrays."""
    order = np.argsort(durations)
    d = np.asarray(durations)[order]
    e = np.asarray(events)[order]
    uniq_times = np.unique(d)
    s = 1.0
    times, surv = [0.0], [1.0]
    n_at_risk = len(d)
    for t in uniq_times:
        at_t = d == t
        n_event = int(e[at_t].sum())
        n_t = int(at_t.sum())
        if n_event > 0:
            s *= 1.0 - n_event / n_at_risk
        times.append(float(t))
        surv.append(s)
        n_at_risk -= n_t
    return np.array(times), np.array(surv)


def median_survival(times, surv):
    below = np.where(surv <= 0.5)[0]
    if len(below) == 0:
        return np.nan  # median not reached -- more than half never fail
    return float(times[below[0]])


def logrank_test(groups_durations, groups_events):
    """k-sample log-rank test (observed vs expected events at each unique event time)."""
    all_times = np.concatenate(groups_durations)
    all_events = np.concatenate(groups_events)
    group_id = np.concatenate(
        [np.full(len(d), i) for i, d in enumerate(groups_durations)]
    )
    event_times = np.unique(all_times[all_events == 1])
    k = len(groups_durations)
    O = np.zeros(k)
    E = np.zeros(k)
    V = np.zeros((k, k))
    for t in event_times:
        at_risk = all_times >= t
        n_total = int(at_risk.sum())
        d_total = int(((all_times == t) & (all_events == 1)).sum())
        if n_total <= 1 or d_total == 0:
            continue
        n_g = np.array([int((at_risk & (group_id == g)).sum()) for g in range(k)])
        d_g = np.array(
            [int(((all_times == t) & (all_events == 1) & (group_id == g)).sum()) for g in range(k)]
        )
        O += d_g
        e_g = n_g * (d_total / n_total)
        E += e_g
        factor = d_total * (n_total - d_total) / (n_total - 1) / (n_total ** 2) if n_total > 1 else 0
        for a in range(k):
            for b in range(k):
                delta = 1.0 if a == b else 0.0
                V[a, b] += factor * n_g[a] * (n_total * delta - n_g[b])
    diff = (O - E)[:-1]
    Vred = V[:-1, :-1]
    try:
        stat = float(diff @ np.linalg.pinv(Vred) @ diff)
    except Exception:
        stat = np.nan
    from scipy.stats import chi2

    dof = k - 1
    pval = float(1 - chi2.cdf(stat, dof)) if not np.isnan(stat) else np.nan
    return stat, dof, pval, O, E


df = pd.read_csv("data/cof_stability_clean.csv")
sub = df[
    df.test_medium.isin(["acid", "base"])
    & df.severity_tier.isin(["mild", "moderate", "harsh"])
    & df.duration_days.notna()
].copy()
sub["event"] = (sub.binary_stable < 1.0).astype(int)

print(f"n records = {len(sub)}, n papers = {sub.doi.nunique()}")
fam_summary = sub.groupby("linkage_family").agg(
    n=("record_id", "count"), n_papers=("doi", "nunique"), n_events=("event", "sum")
)
print(fam_summary)

RICH_FAMILIES = fam_summary[fam_summary.n_events >= 3].index.tolist()
print(f"\nFamilies with >=3 failure events (eligible for a real KM curve): {RICH_FAMILIES}")

curves = {}
for fam in RICH_FAMILIES:
    g = sub[sub.linkage_family == fam]
    times, surv = kaplan_meier(g.duration_days.values, g.event.values)
    med = median_survival(times, surv)
    curves[fam] = {
        "times": [round(float(t), 4) for t in times],
        "survival": [round(float(s), 4) for s in surv],
        "n": int(len(g)),
        "n_papers": int(g.doi.nunique()),
        "n_events": int(g.event.sum()),
        "median_survival_days": med,
    }
    print(
        f"\n{fam}: n={len(g)}, n_papers={g.doi.nunique()}, events={int(g.event.sum())}, "
        f"median survival (days, NaN = not reached) = {med}"
    )

# ---------------------------------------------------------------------------
# Log-rank test across the rich families (are the curves genuinely different).
# ---------------------------------------------------------------------------
if len(RICH_FAMILIES) >= 2:
    gd = [sub[sub.linkage_family == f].duration_days.values for f in RICH_FAMILIES]
    ge = [sub[sub.linkage_family == f].event.values for f in RICH_FAMILIES]
    stat, dof, pval, O, E = logrank_test(gd, ge)
    print(f"\nk-sample log-rank test across {RICH_FAMILIES}: "
          f"chi2={stat:.3f}, dof={dof}, p={pval:.4f}")
    print(f"Observed events: {dict(zip(RICH_FAMILIES, O.tolist()))}")
    print(f"Expected events under 'no family difference': {dict(zip(RICH_FAMILIES, np.round(E,2).tolist()))}")
else:
    stat, dof, pval = np.nan, np.nan, np.nan

# ---------------------------------------------------------------------------
# Paper-level cluster bootstrap on median survival time per rich family.
# ---------------------------------------------------------------------------
boot_medians = {f: [] for f in RICH_FAMILIES}
for fam in RICH_FAMILIES:
    g = sub[sub.linkage_family == fam]
    papers = g.doi.unique()
    for b in range(N_BOOT):
        samp = RNG.choice(papers, size=len(papers), replace=True)
        rows = pd.concat([g[g.doi == p] for p in samp], ignore_index=True)
        t, s = kaplan_meier(rows.duration_days.values, rows.event.values)
        boot_medians[fam].append(median_survival(t, s))

boot_ci = {}
for fam, vals in boot_medians.items():
    finite = [v for v in vals if not np.isnan(v)]
    frac_not_reached = 1 - len(finite) / len(vals)
    if len(finite) > 50:
        lo, hi = np.percentile(finite, [2.5, 97.5])
    else:
        lo, hi = np.nan, np.nan
    boot_ci[fam] = {
        "median_lo": round(float(lo), 3) if not np.isnan(lo) else None,
        "median_hi": round(float(hi), 3) if not np.isnan(hi) else None,
        "frac_bootstrap_resamples_median_not_reached": round(float(frac_not_reached), 3),
    }
    print(
        f"{fam}: bootstrap median-survival 95% CI = [{lo}, {hi}] days "
        f"({100*frac_not_reached:.0f}% of resamples never reach 50% failure)"
    )

thin_families = fam_summary[~fam_summary.index.isin(RICH_FAMILIES)]
print("\nFamilies with <3 events in this subset (reported descriptively, no KM curve):")
print(thin_families)

out = {
    "n_records": int(len(sub)),
    "n_papers": int(sub.doi.nunique()),
    "family_summary": fam_summary.reset_index().to_dict(orient="records"),
    "rich_families": RICH_FAMILIES,
    "km_curves": curves,
    "logrank_chi2": float(stat) if not np.isnan(stat) else None,
    "logrank_dof": int(dof) if not np.isnan(dof) else None,
    "logrank_pvalue": float(pval) if not np.isnan(pval) else None,
    "median_survival_boot_ci": boot_ci,
    "notes": (
        "Pooled-literature time-to-reported-failure analysis: each record is one "
        "independent exposure trial (a specific framework tested for a specific "
        "duration under acid/base conditions), not a repeated-measures follow-up of the "
        "same material over time -- a standard but approximate device in literature-"
        "synthesis work, explicitly not a true survival cohort. Concentration and "
        "temperature are not stratified here (only medium/severity-tier-matched, "
        "matching the same scope as the cross-paper descriptive and multivariate "
        "analyses) -- a real residual confound to state when reporting this result. "
        "Families with fewer than 3 observed failure events in this subset "
        "are reported descriptively only (olefin, thiazole/oxazole/thiadiazole, "
        "quinoline, imide/amide, ether, boronate_ester -- several of these are the exact "
        "chemistries the field already calls 'irreversible/locked', so their complete "
        "absence of observed failure within the durations actually tested is itself a "
        "meaningful, reportable pattern, not a null/thin result to hide)."
    ),
}
with open("data/survival_time_to_failure.json", "w") as f:
    json.dump(out, f, indent=2, default=str)
print("\nSaved data/survival_time_to_failure.json")
