"""
Builds the comprehensive error-metric supporting-information table rows (scale-
dependent, percentage/relative, and goodness-of-fit metric families) for all 15
classifier families, from the held-out predicted-probability-vs-label pairs already
computed by 33_comprehensive_ml_diagnostics.py. Split into three LaTeX table-row
blocks matching the three metric families, written to separate files for direct
substitution into the supporting-information document.
"""
import json

d = json.load(open("data/ml_comprehensive_diagnostics.json"))
m = d["error_metrics"]
labels = d["model_labels"]
models = sorted(d["model_names"], key=lambda k: m[k]["MAE"])


def fmt(v, nd=4):
    if v is None:
        return "--"
    return f"{v:.{nd}f}"


scale_rows = []
for k in models:
    row = m[k]
    scale_rows.append(
        f"{labels[k]} & {fmt(row['MAE'])} & {fmt(row['MSE'])} & {fmt(row['RMSE'])} & "
        f"{fmt(row['MedAE'])} & {fmt(row['MaxError'])} & {fmt(row['MBE'])} & "
        f"{fmt(row['SSE'],2)} & {fmt(row['SAE'],2)} & {fmt(row['RMSLE'])} & "
        f"{fmt(row['MSLE'])} & {fmt(row['HuberLoss'])} & {fmt(row['LogCoshLoss'])} & "
        f"{fmt(row['PinballLoss_tau0.5'])} \\\\"
    )

pct_rows = []
for k in models:
    row = m[k]
    pct_rows.append(
        f"{labels[k]} & {fmt(row['MAPE_pct_nonzero_actual'],1)} & {fmt(row['SMAPE_pct'],1)} & "
        f"{fmt(row['WMAPE_pct'],1)} & {fmt(row['MPE_pct_nonzero_actual'],1)} & "
        f"{fmt(row['MASE_naivemean'])} & {fmt(row['RMSSE_naivemean'])} & "
        f"{fmt(row['MAAPE_nonzero_actual'])} & {fmt(row['RSE'])} & {fmt(row['RRSE'])} & "
        f"{fmt(row['RAE'])} & {fmt(row['NRMSE'])} & {fmt(row['NMAE'])} & "
        f"{fmt(row['CV_RMSE_pct'],1)} \\\\"
    )

gof_rows = []
for k in models:
    row = m[k]
    gof_rows.append(
        f"{labels[k]} & {fmt(row['R2'])} & {fmt(row['AdjustedR2'])} & "
        f"{fmt(row['ExplainedVarianceScore'])} & {fmt(row['TSS'],2)} & {fmt(row['ESS'],2)} \\\\"
    )

with open("data/si_table_scale_errors_rows.tex", "w") as f:
    f.write("\n".join(scale_rows) + "\n")
with open("data/si_table_pct_errors_rows.tex", "w") as f:
    f.write("\n".join(pct_rows) + "\n")
with open("data/si_table_gof_errors_rows.tex", "w") as f:
    f.write("\n".join(gof_rows) + "\n")

print("Scale-dependent rows:\n" + "\n".join(scale_rows))
print("\nPercentage/relative rows:\n" + "\n".join(pct_rows))
print("\nGoodness-of-fit rows:\n" + "\n".join(gof_rows))
print("\nwrote three SI table row files to data/")
