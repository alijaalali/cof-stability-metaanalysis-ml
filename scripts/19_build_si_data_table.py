"""
Build a standalone supplementary data-table fragment: every one of the 539
extracted stability-test records, with COF name, linkage family, test condition
(medium/concentration/duration/temperature, compactly formatted), outcome
(qualitative call + quantitative value where reported), and a citation key for its
source paper (from the reference list built by 11_build_references.py).

Writes a self-contained LaTeX longtable body to data/si_data_table_rows.tex, with
one row per record and \\cite{<key>} for the source. This file is a standalone
fragment that can be \\input into any downstream LaTeX document; this script does
not write into, or otherwise modify, any other document.
"""
import json

import pandas as pd

df = pd.read_csv("data/cof_stability_clean.csv")
refs = json.load(open("data/references.json"))
doi2key = {doi: entry["key"] for doi, entry in refs.items()}


def esc(s):
    if pd.isna(s):
        return ""
    s = str(s)
    return (
        s.replace("&", "\\&")
        .replace("%", "\\%")
        .replace("_", "\\_")
        .replace("#", "\\#")
    )


def fmt_condition(r):
    parts = [esc(r.test_medium)]
    if pd.notna(r.test_reagent):
        parts.append(esc(r.test_reagent))
    if pd.notna(r.concentration_value):
        unit = esc(r.concentration_unit) if pd.notna(r.concentration_unit) else ""
        parts.append(f"{esc(r.concentration_value)}{unit}")
    if pd.notna(r.temperature_C):
        parts.append(f"{esc(r.temperature_C)}$^\\circ$C")
    if pd.notna(r.duration_value):
        unit = esc(r.duration_unit) if pd.notna(r.duration_unit) else ""
        parts.append(f"{esc(r.duration_value)}{unit}")
    return ", ".join(parts)


def fmt_outcome(r):
    qual = esc(r.outcome_qualitative)
    if pd.notna(r.outcome_value) and str(r.outcome_metric) != "qualitative_only":
        metric = esc(r.outcome_metric).replace("\\_", " ")
        return f"{qual} ({metric}: {esc(r.outcome_value)})"
    return qual


rows_tex = []
df_sorted = df.sort_values(["cof_name", "first_author", "year"])
for _, r in df_sorted.iterrows():
    key = doi2key.get(r.doi)
    if key is None:
        continue
    name = esc(r.cof_name)
    fam = esc(r.linkage_family)
    cond = fmt_condition(r)
    outcome = fmt_outcome(r)
    rows_tex.append(f"{name} & {fam} & {cond} & {outcome} & \\cite{{{key}}} \\\\")

rows_block = "\n".join(rows_tex)

out_path = "data/si_data_table_rows.tex"
with open(out_path, "w", encoding="utf-8") as f:
    f.write(rows_block + "\n")

print(f"Wrote {len(rows_tex)} rows to {out_path} (from {len(df)} total records in "
      f"cof_stability_clean.csv)")
