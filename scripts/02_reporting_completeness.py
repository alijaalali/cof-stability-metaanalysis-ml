"""
Reporting-completeness audit.

What fraction of extracted stability-test RECORDS give a real quantitative
retention metric vs only a qualitative stable/unstable call, overall and
sliced by linkage_family and test_medium. Also: what fraction of PAPERS
contribute at least one quantitative record vs are all-qualitative.
"""
import csv
from collections import Counter, defaultdict

PATH = "data/cof_stability_clean.csv"
rows = list(csv.DictReader(open(PATH, encoding="utf-8")))

n = len(rows)
quant = [r for r in rows if r["outcome_metric"] != "qualitative_only"]
qual = [r for r in rows if r["outcome_metric"] == "qualitative_only"]
print(f"Total records: {n}")
print(f"Quantitative (real retention %/value): {len(quant)} ({100*len(quant)/n:.1f}%)")
print(f"Qualitative only (stable/unstable call, no number): {len(qual)} ({100*len(qual)/n:.1f}%)")

print("\n--- quantitative-record rate by linkage_family ---")
by_fam = defaultdict(lambda: [0, 0])
for r in rows:
    by_fam[r["linkage_family"]][1] += 1
    if r["outcome_metric"] != "qualitative_only":
        by_fam[r["linkage_family"]][0] += 1
for fam, (q, t) in sorted(by_fam.items(), key=lambda x: -x[1][1]):
    print(f"  {fam:30s} {q:4d}/{t:4d}  ({100*q/t:5.1f}%)")

print("\n--- quantitative-record rate by test_medium ---")
by_med = defaultdict(lambda: [0, 0])
for r in rows:
    by_med[r["test_medium"]][1] += 1
    if r["outcome_metric"] != "qualitative_only":
        by_med[r["test_medium"]][0] += 1
for med, (q, t) in sorted(by_med.items(), key=lambda x: -x[1][1]):
    print(f"  {med:30s} {q:4d}/{t:4d}  ({100*q/t:5.1f}%)")

# per-paper: does this paper contribute ANY quantitative record?
by_paper = defaultdict(list)
for r in rows:
    by_paper[(r["first_author"], r["year"], r["doi"])].append(r)

papers_all_qual = 0
papers_any_quant = 0
for paper, prows in by_paper.items():
    if any(r["outcome_metric"] != "qualitative_only" for r in prows):
        papers_any_quant += 1
    else:
        papers_all_qual += 1
n_papers = len(by_paper)
print(f"\n--- per-paper reporting completeness ---")
print(f"Papers with >=1 quantitative stability record: {papers_any_quant}/{n_papers} ({100*papers_any_quant/n_papers:.1f}%)")
print(f"Papers reporting qualitative-only stability claims throughout: {papers_all_qual}/{n_papers} ({100*papers_all_qual/n_papers:.1f}%)")

# which quantitative metric types are actually used, and how concentrated in a few papers
print("\n--- which quantitative metrics are used, and by how many distinct papers ---")
metric_papers = defaultdict(set)
for r in quant:
    metric_papers[r["outcome_metric"]].add((r["first_author"], r["year"], r["doi"]))
for metric, papers in sorted(metric_papers.items(), key=lambda x: -len(x[1])):
    print(f"  {metric:40s} used by {len(papers):2d} papers")
