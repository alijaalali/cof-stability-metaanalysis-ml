"""
Same-study linkage-conversion chemistry-dependence test.

For each same_study_conversion_group, match "before" and "after" records
tested under the IDENTICAL condition (test_medium, test_reagent,
concentration_value, concentration_unit) and classify each matched pair:
  - support:   before=unstable/partially_stable AND after=stable
               (the new linkage's claimed improvement holds up)
  - reversal:  before=stable AND after=unstable/partially_stable
               (the conversion made things WORSE under this condition)
  - no_diff_both_stable / no_diff_both_unstable: no differential signal

Then (a) report the raw counts/proportions, and (b) do a GROUP-level
cluster bootstrap (resample same_study_conversion_group with replacement,
not individual condition-pairs) to get an honest 95% CI on the "support
rate", since multiple matched conditions within one group are not
independent observations of the underlying chemistry effect.
"""
import csv, random
from collections import defaultdict

PATH = "data/cof_stability_clean.csv"
rows = list(csv.DictReader(open(PATH, encoding="utf-8")))

groups = defaultdict(list)
for r in rows:
    g = r["same_study_conversion_group"]
    if g:
        groups[g].append(r)

print(f"Same-study conversion groups with data: {len(groups)}")

def cond_key(r):
    return (r["test_medium"], r["test_reagent"], r["concentration_value"], r["concentration_unit"])

pair_records = []  # one row per matched (group, condition) pair
for g, grows in groups.items():
    before = [r for r in grows if r["conversion_role"] == "before"]
    after = [r for r in grows if r["conversion_role"] == "after"]
    before_by_cond = defaultdict(list)
    after_by_cond = defaultdict(list)
    for r in before:
        before_by_cond[cond_key(r)].append(r)
    for r in after:
        after_by_cond[cond_key(r)].append(r)
    shared_conds = set(before_by_cond) & set(after_by_cond)
    for ck in shared_conds:
        for rb in before_by_cond[ck]:
            for ra in after_by_cond[ck]:
                pair_records.append({
                    "group": g, "condition": ck,
                    "before_qual": rb["outcome_qualitative"],
                    "after_qual": ra["outcome_qualitative"],
                    "before_cof": rb["cof_name"], "after_cof": ra["cof_name"],
                })

print(f"Matched (before, after, identical-condition) pairs found: {len(pair_records)}")

def classify(p):
    b, a = p["before_qual"], p["after_qual"]
    b_ok = b == "stable"
    a_ok = a == "stable"
    if (not b_ok) and a_ok:
        return "support"
    if b_ok and (not a_ok):
        return "reversal"
    if b_ok and a_ok:
        return "both_stable"
    return "both_unstable_or_partial"

from collections import Counter
cats = Counter(classify(p) for p in pair_records)
print("\nClassification of all matched pairs:")
for k, v in cats.most_common():
    print(f"  {k:30s} {v:3d}  ({100*v/len(pair_records):.1f}%)")

differential = cats["support"] + cats["reversal"]
if differential:
    support_rate_among_differential = cats["support"] / differential
    print(f"\nAmong pairs where before/after actually DIFFER (n={differential}): "
          f"{cats['support']} support vs {cats['reversal']} reversal "
          f"-> support rate = {100*support_rate_among_differential:.1f}%")

# group-level cluster bootstrap on support-rate-among-differential-pairs
group_ids = list(groups.keys())
# map group -> list of its pair classifications
pairs_by_group = defaultdict(list)
for p in pair_records:
    pairs_by_group[p["group"]].append(classify(p))

def support_rate_for_sample(sample_group_ids):
    s = r_ = 0
    for gid in sample_group_ids:
        for c in pairs_by_group.get(gid, []):
            if c == "support":
                s += 1
            elif c == "reversal":
                r_ += 1
    return s / (s + r_) if (s + r_) > 0 else None

random.seed(26)
N_BOOT = 5000
boot_estimates = []
groups_with_pairs = [g for g in group_ids if pairs_by_group.get(g)]
for _ in range(N_BOOT):
    sample = [random.choice(groups_with_pairs) for _ in groups_with_pairs]
    est = support_rate_for_sample(sample)
    if est is not None:
        boot_estimates.append(est)

boot_estimates.sort()
if boot_estimates:
    lo = boot_estimates[int(0.025 * len(boot_estimates))]
    hi = boot_estimates[int(0.975 * len(boot_estimates)) - 1]
    print(f"\nGroup-level cluster bootstrap ({len(boot_estimates)}/{N_BOOT} resamples with "
          f"a defined support/reversal rate), {len(groups_with_pairs)} groups resampled:")
    print(f"  support-rate-among-differential-pairs point estimate (pooled) = "
          f"{100*cats['support']/differential:.1f}%")
    print(f"  95% cluster-bootstrap CI: [{100*lo:.1f}%, {100*hi:.1f}%]")

print(f"\nNumber of DISTINCT groups contributing at least one differential (support/reversal) pair: "
      f"{sum(1 for g in groups_with_pairs if any(c in ('support','reversal') for c in pairs_by_group[g]))} "
      f"of {len(groups_with_pairs)} groups with any matched pair")

print("\n--- per-group detail ---")
for g in sorted(groups.keys()):
    gp = [p for p in pair_records if p["group"] == g]
    if not gp:
        print(f"  {g}: no matched identical-condition before/after pair found (conditions tested differed)")
        continue
    c = Counter(classify(p) for p in gp)
    print(f"  {g}: n_matched_pairs={len(gp)}  {dict(c)}")
