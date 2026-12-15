"""
Clean and normalize the raw extraction CSV into an analysis-ready table.

Does NOT touch the raw extraction file. Reads
data/cof_stability_extraction.csv and writes data/cof_stability_clean.csv
with added derived columns:
  - linkage_family: coarse, canonical linkage-chemistry grouping
  - duration_days: duration converted to days (NaN if non-time unit, e.g. cycles)
  - duration_cycles: duration_value when duration_unit == 'cycles', else NaN
  - severity_tier: mild / moderate / harsh / unspecified, a simple rule-based
    call per test_medium + concentration, documented inline below
  - binary_stable: 1.0 stable, 0.0 unstable, 0.5 partially_stable, NaN if missing
"""
import csv

RAW = "data/cof_stability_extraction.csv"
OUT = "data/cof_stability_clean.csv"

# --- linkage_category -> linkage_family mapping (canonical, coarse grouping) ---
FAMILY_MAP = {
    "imine": "imine",
    "imine_Hbonded": "imine",
    "imine_interlayer_engineered": "imine",
    "imine_hydrophobic_engineered": "imine",
    "imine_double_walled": "imine",
    "imine_sulfonic_acid": "imine",
    "imine_pyridine_containing": "imine",
    "imine_linked": "imine",
    "fluorinated_imine": "imine",
    "amine_linked_sulfonic_acid": "imine",
    "amine": "imine",  # reduced-imine (amine) product, kept with imine family for family-level stats
    "chiral_salen_imine": "imine",
    "pyridine_linked_metal_doped": "imine",
    "mixed_imine_ketoenamine": "keto-enamine",
    "keto-enamine": "keto-enamine",
    "keto_enamine": "keto-enamine",
    "ketoenamine": "keto-enamine",
    "ketoenamine_membrane": "keto-enamine",
    "ketoenamine_composite": "keto-enamine",
    "beta_ketoenamine": "keto-enamine",
    "boronate_ester": "boronate_ester",
    "boroxine": "boronate_ester",
    "thiazole": "thiazole/oxazole/thiadiazole",
    "oxazole/thiazole": "thiazole/oxazole/thiadiazole",
    "oxazole": "thiazole/oxazole/thiadiazole",
    "thiadiazole": "thiazole/oxazole/thiadiazole",
    "quinoline": "quinoline",
    "hydrazone": "hydrazone",
    "N-acylhydrazone": "hydrazone",
    "acylhydrazone": "hydrazone",
    "azine": "hydrazone",  # azine is a close hydrazone relative (C=N-N=C), grouped here by convention
    "hydrazide": "hydrazide",
    "olefin": "olefin",
    "olefin_ionic": "olefin",
    "sp2_carbon_conjugated": "olefin",
    "sp2_vinylene_linked": "olefin",
    "other_CC_singlebond": "olefin",  # reduced-olefin (C-C single bond) product, kept with olefin family
    "polyphosphonate": "polyphosphonate",
    "ether": "ether",
    "imide": "imide/amide",
    "amide": "imide/amide",
    "amide_N-oxide": "imide/amide",
    "oxadiazole": "imide/amide",
    "benzodiimidazole": "other_N_heterocycle",
    "imidazole": "other_N_heterocycle",
    "triazine_amidine": "other_N_heterocycle",
    "sulfonic_acid_modified": "other_functionalized",
    "squaramide_linked": "other_functionalized",
    "thiourea_amidine_linked": "other_functionalized",
    "heteropolyacid_composite": "other_functionalized",
    "unspecified (not confirmed from main text excerpt)": "unspecified",
}

def family_of(cat):
    return FAMILY_MAP.get(cat, "other/unmapped")

def to_days(value, unit):
    if value in (None, ""):
        return None
    try:
        v = float(value)
    except ValueError:
        return None
    u = (unit or "").strip().lower()
    factors = {
        "day": 1, "days": 1, "d": 1,
        "hour": 1/24, "hours": 1/24, "h": 1/24,
        "minute": 1/1440, "minutes": 1/1440,
        "week": 7, "weeks": 7,
        "month": 30, "months": 30,
        "year": 365, "years": 365,
    }
    if u in factors:
        return round(v * factors[u], 4)
    return None  # e.g. "cycles" - not a time unit

def cycles_of(value, unit):
    if (unit or "").strip().lower() == "cycles" and value not in (None, ""):
        try:
            return float(value)
        except ValueError:
            return None
    return None

def severity_tier(medium, reagent, conc_value, conc_unit):
    """
    Simple, documented rule-based severity call for acid/base tests only
    (the two media where this literature uses concentration as the main
    severity lever). Thresholds follow common usage in the COF stability
    literature itself (e.g. Kandambeth 2012's own 1/3/6/9 N HCl/NaOH ladder,
    Waller 2018 and Ma 2020's >=12 M "concentrated" framing):
      acid/base: <1 M or <1 N  -> mild
                 1 to <6 M/N   -> moderate
                 >=6 M/N, or any 'wt%'/'saturated'/'conc.' label -> harsh
    This is a coarse, explicitly-approximate severity scale across different
    acids/bases, NOT a claim that 1M HCl and 1M H2SO4 are equally corrosive -
    a real limitation, stated here rather than hidden.
    """
    if medium not in ("acid", "base"):
        return "not_applicable"
    unit = (conc_unit or "").strip().lower()
    if unit in ("m", "n"):
        try:
            v = float(conc_value)
        except (ValueError, TypeError):
            return "unspecified"
        if v < 1:
            return "mild"
        elif v < 6:
            return "moderate"
        else:
            return "harsh"
    if unit in ("wt%", "saturated", "conc."):
        return "harsh"
    return "unspecified"

def binary_stable(qual):
    return {"stable": 1.0, "unstable": 0.0, "partially_stable": 0.5}.get(qual, "")

with open(RAW, encoding="utf-8") as f:
    reader = csv.DictReader(f)
    cols = list(reader.fieldnames)
    rows = list(reader)

new_cols = cols + ["linkage_family", "duration_days", "duration_cycles", "severity_tier", "binary_stable"]

for r in rows:
    r["linkage_family"] = family_of(r["linkage_category"])
    d = to_days(r["duration_value"], r["duration_unit"])
    r["duration_days"] = "" if d is None else d
    c = cycles_of(r["duration_value"], r["duration_unit"])
    r["duration_cycles"] = "" if c is None else c
    r["severity_tier"] = severity_tier(r["test_medium"], r["test_reagent"], r["concentration_value"], r["concentration_unit"])
    r["binary_stable"] = binary_stable(r["outcome_qualitative"])

with open(OUT, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=new_cols, quoting=csv.QUOTE_MINIMAL)
    w.writeheader()
    for r in rows:
        w.writerow(r)

print(f"Wrote {len(rows)} rows to {OUT}")

from collections import Counter
print("\nlinkage_family distribution:")
for k, v in Counter(r["linkage_family"] for r in rows).most_common():
    print(f"  {v:4d}  {k}")
print("\nseverity_tier distribution (acid/base only):")
print(Counter(r["severity_tier"] for r in rows if r["test_medium"] in ("acid", "base")))
