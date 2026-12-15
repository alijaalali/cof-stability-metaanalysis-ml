"""
Builds a supplementary table of full grouped-CV results for all 15 classifier
families (both the full condition+chemistry model and the chemistry-blind model).
The main figure shows all 15 models visually; this table gives the exact numbers
behind every point.
"""
import json

d = json.load(open("data/finding6_ml_classifier.json"))
res = d["grouped_cv_results"]
labels = d["model_labels"]
models = d["model_names"]

order = sorted(models, key=lambda m: res[f"full_{m}"]["auc_mean"], reverse=True)

rows = []
for m in order:
    f = res[f"full_{m}"]
    b = res[f"blind_{m}"]
    delta = f["auc_mean"] - b["auc_mean"]
    rows.append(
        f"{labels[m]} & "
        f"{f['auc_mean']:.3f} [{f['auc_ci'][0]:.3f}, {f['auc_ci'][1]:.3f}] & "
        f"{b['auc_mean']:.3f} [{b['auc_ci'][0]:.3f}, {b['auc_ci'][1]:.3f}] & "
        f"{delta:+.3f} & "
        f"{f['acc_mean']:.3f} \\\\"
    )

body = "\n".join(rows)
print(body)

with open("data/si_table_ml_full_results_rows.tex", "w") as f:
    f.write(body + "\n")
print("\nwrote data/si_table_ml_full_results_rows.tex")
