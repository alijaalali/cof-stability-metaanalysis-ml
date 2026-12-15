"""
Comprehensive predictive-modeling diagnostics for the 15-model classifier benchmark
(Finding 6): per-record in-sample ("train") and repeated-grouped-CV held-out ("test")
predicted probabilities for every model, design-matrix leverage (hat values) for an
applicability-domain check, a comprehensive error-metric battery applied to
(predicted probability, binary label) pairs, a per-linkage-family error breakdown
for the single best model, and Taylor-diagram summary statistics (correlation,
standard deviation ratio) for every model.

Because the target here is a binary classification outcome, not a continuous
regression quantity, every "error" below is computed on (predicted probability,
0/1 label) pairs -- a standard, well-established practice for probabilistic
classifiers (equivalent in spirit to a Brier-score decomposition), not a literal
regression. Three real adaptation decisions, stated here rather than left implicit:
(1) MAPE, MPE, and MAAPE divide by the per-record actual value, which is undefined
at actual=0 (an "unstable" record); these three are therefore computed on the
actual=1 ("stable") subset only, flagged in the output. (2) MASE and RMSSE are
genuinely time-series metrics (scaled by a seasonal-naive forecast's error); there is
no sequential/seasonal structure in this cross-sectional dataset, so the standard
non-time-series adaptation is used instead -- scaling by the error of a naive
"always predict the training base rate" baseline. (3) Huber loss uses delta=1.0 and
the reported quantile/pinball loss uses tau=0.5 (the median pinball loss, equal to
half of MAE), both standard defaults.
"""
import json
import warnings

import numpy as np
import pandas as pd
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import (
    AdaBoostClassifier,
    BaggingClassifier,
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.metrics import (
    explained_variance_score,
    max_error,
    mean_absolute_error,
    mean_absolute_percentage_error,
    mean_squared_error,
    mean_squared_log_error,
    median_absolute_error,
    r2_score,
)
from sklearn.model_selection import GroupShuffleSplit
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.compose import ColumnTransformer

warnings.filterwarnings("ignore")
RNG_SEED = 26260
N_SPLITS_CV = 20

MODEL_NAMES = [
    "logreg", "ridge", "svm_linear", "svm_rbf", "knn", "nb", "dtree",
    "rf", "extratrees", "gbm", "histgbm", "adaboost", "bagging", "mlp", "lda",
]
MODEL_LABELS = {
    "logreg": "Logistic Regression", "ridge": "Ridge Classifier",
    "svm_linear": "Linear SVM", "svm_rbf": "RBF SVM", "knn": "k-Nearest Neighbors",
    "nb": "Gaussian Naive Bayes", "dtree": "Decision Tree",
    "rf": "Random Forest", "extratrees": "Extra Trees", "gbm": "Gradient Boosting",
    "histgbm": "Hist Gradient Boosting", "adaboost": "AdaBoost", "bagging": "Bagging",
    "mlp": "Multilayer Perceptron", "lda": "Linear Discriminant Analysis",
}

df = pd.read_csv("data/cof_stability_clean.csv")
work = df.copy()
work["fully_stable"] = (work.binary_stable == 1.0).astype(int)


def parse_temp(x):
    if pd.isna(x):
        return np.nan
    x = str(x).strip()
    if x.upper() == "RT":
        return 25.0
    if x.lower() == "boiling":
        return 100.0
    try:
        return float(x)
    except ValueError:
        return np.nan


work["temperature_C_num"] = work.temperature_C.apply(parse_temp)
work["duration_days_log"] = np.log1p(work.duration_days)
work["temp_missing"] = work.temperature_C_num.isna().astype(int)
work["duration_missing"] = work.duration_days_log.isna().astype(int)
work["duration_days_log"] = work.duration_days_log.fillna(work.duration_days_log.median())
work["temperature_C_num"] = work.temperature_C_num.fillna(work.temperature_C_num.median())
work["severity_tier"] = work.severity_tier.fillna("not_applicable")
work["test_medium"] = work.test_medium.fillna("unspecified")

CAT_COLS = ["test_medium", "severity_tier", "linkage_family"]
NUM_COLS = ["duration_days_log", "temperature_C_num", "temp_missing", "duration_missing"]

y = work["fully_stable"].values
groups = work["doi"].values
n = len(work)


def make_classifier(model_name):
    if model_name == "logreg":
        return LogisticRegression(max_iter=2000, C=1.0)
    if model_name == "ridge":
        return RidgeClassifier(alpha=1.0)
    if model_name == "svm_linear":
        return SVC(kernel="linear", C=1.0, probability=True, random_state=0)
    if model_name == "svm_rbf":
        return SVC(kernel="rbf", C=1.0, gamma="scale", probability=True, random_state=0)
    if model_name == "knn":
        return KNeighborsClassifier(n_neighbors=15)
    if model_name == "nb":
        return GaussianNB()
    if model_name == "dtree":
        return DecisionTreeClassifier(max_depth=5, random_state=0)
    if model_name == "rf":
        return RandomForestClassifier(n_estimators=300, max_depth=6, random_state=0)
    if model_name == "extratrees":
        return ExtraTreesClassifier(n_estimators=300, max_depth=6, random_state=0)
    if model_name == "gbm":
        return GradientBoostingClassifier(n_estimators=200, max_depth=2, random_state=0)
    if model_name == "histgbm":
        return HistGradientBoostingClassifier(max_depth=4, random_state=0)
    if model_name == "adaboost":
        return AdaBoostClassifier(n_estimators=200, random_state=0)
    if model_name == "bagging":
        return BaggingClassifier(n_estimators=100, random_state=0)
    if model_name == "mlp":
        return MLPClassifier(hidden_layer_sizes=(32, 16), max_iter=2000, random_state=0)
    if model_name == "lda":
        return LinearDiscriminantAnalysis()
    raise ValueError(model_name)


def make_pipeline(model_name):
    pre = ColumnTransformer(
        [
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT_COLS),
            ("num", StandardScaler(), NUM_COLS),
        ]
    )
    return Pipeline([("pre", pre), ("clf", make_classifier(model_name))])


def get_proba(pipe, X):
    if hasattr(pipe, "predict_proba"):
        p = pipe.predict_proba(X)[:, 1]
    else:
        d = pipe.decision_function(X)
        p = 1.0 / (1.0 + np.exp(-d))
    return p


X_full = work[CAT_COLS + NUM_COLS]

print(f"n records = {n}, n papers = {work.doi.nunique()}")
print("=== Fitting all 15 models in-sample and via repeated grouped CV ===")

train_pred = {m: np.full(n, np.nan) for m in MODEL_NAMES}
test_pred_sum = {m: np.zeros(n) for m in MODEL_NAMES}
test_pred_count = {m: np.zeros(n) for m in MODEL_NAMES}

for m in MODEL_NAMES:
    pipe = make_pipeline(m)
    pipe.fit(X_full, y)
    train_pred[m] = get_proba(pipe, X_full)
    print(f"  {m}: in-sample fit done")

gss = GroupShuffleSplit(n_splits=N_SPLITS_CV, test_size=0.25, random_state=RNG_SEED)
for split_i, (train_idx, test_idx) in enumerate(gss.split(X_full, y, groups)):
    y_train = y[train_idx]
    if len(np.unique(y_train)) < 2:
        continue
    for m in MODEL_NAMES:
        pipe = make_pipeline(m)
        pipe.fit(X_full.iloc[train_idx], y_train)
        p = get_proba(pipe, X_full.iloc[test_idx])
        test_pred_sum[m][test_idx] += p
        test_pred_count[m][test_idx] += 1
    print(f"  CV split {split_i+1}/{N_SPLITS_CV} done")

test_pred = {}
for m in MODEL_NAMES:
    cnt = test_pred_count[m]
    with np.errstate(invalid="ignore"):
        tp = np.where(cnt > 0, test_pred_sum[m] / np.maximum(cnt, 1), np.nan)
    test_pred[m] = tp
    n_held = int((cnt > 0).sum())
    print(f"  {m}: {n_held}/{n} records held out at least once ({N_SPLITS_CV} repeats)")

# ---------------------------------------------------------------------------
# Design-matrix leverage (hat values) -- a property of X alone, shared across
# every model; combined with a representative model's standardized residual for
# a Williams-plot applicability-domain diagnostic.
# ---------------------------------------------------------------------------
pre = ColumnTransformer(
    [
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT_COLS),
        ("num", StandardScaler(), NUM_COLS),
    ]
)
Xt = pre.fit_transform(X_full)
Xt = np.column_stack([np.ones(n), Xt])  # intercept column
XtX_inv = np.linalg.pinv(Xt.T @ Xt)
H = Xt @ XtX_inv @ Xt.T
leverage = np.diag(H)
p_params = Xt.shape[1]
leverage_warning = 3 * p_params / n
print(f"\nLeverage: p={p_params}, n={n}, warning threshold h*=3p/n={leverage_warning:.4f}")

REF_MODEL = "rf"
ref_test_pred = test_pred[REF_MODEL]
resid = y - ref_test_pred
valid = ~np.isnan(resid)
resid_std = np.nanstd(resid[valid])
std_resid = resid / resid_std


# ---------------------------------------------------------------------------
# Comprehensive error-metric battery, per model, on held-out (test) predictions.
# ---------------------------------------------------------------------------
def naive_baseline_errors(y_true):
    base_rate = y_true.mean()
    naive = np.full_like(y_true, base_rate, dtype=float)
    mae_naive = mean_absolute_error(y_true, naive)
    rmse_naive = np.sqrt(mean_squared_error(y_true, naive))
    return mae_naive, rmse_naive


def huber_loss(y_true, y_pred, delta=1.0):
    r = y_true - y_pred
    abs_r = np.abs(r)
    quad = np.minimum(abs_r, delta)
    lin = abs_r - quad
    return np.mean(0.5 * quad**2 + delta * lin)


def log_cosh_loss(y_true, y_pred):
    r = y_pred - y_true
    return np.mean(np.log(np.cosh(r)))


def pinball_loss(y_true, y_pred, tau=0.5):
    r = y_true - y_pred
    return np.mean(np.maximum(tau * r, (tau - 1) * r))


def maape(y_true, y_pred):
    mask = y_true != 0
    if mask.sum() == 0:
        return None
    return float(np.mean(np.arctan(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask]))))


def mape_on_nonzero(y_true, y_pred):
    mask = y_true != 0
    if mask.sum() == 0:
        return None
    return float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100)


def mpe_on_nonzero(y_true, y_pred):
    mask = y_true != 0
    if mask.sum() == 0:
        return None
    return float(np.mean((y_true[mask] - y_pred[mask]) / y_true[mask]) * 100)


def smape(y_true, y_pred):
    denom = (np.abs(y_true) + np.abs(y_pred))
    denom = np.where(denom == 0, 1e-9, denom)
    return float(np.mean(2 * np.abs(y_pred - y_true) / denom) * 100)


def wmape(y_true, y_pred):
    return float(np.sum(np.abs(y_true - y_pred)) / np.sum(np.abs(y_true)) * 100)


def rse(y_true, y_pred):
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - y_true.mean()) ** 2)
    return float(ss_res / ss_tot)


def rae(y_true, y_pred):
    num = np.sum(np.abs(y_true - y_pred))
    denom = np.sum(np.abs(y_true - y_true.mean()))
    return float(num / denom)


def nrmse(y_true, y_pred):
    rng = y_true.max() - y_true.min()
    return float(np.sqrt(mean_squared_error(y_true, y_pred)) / rng)


def nmae(y_true, y_pred):
    return float(mean_absolute_error(y_true, y_pred) / y_true.mean())


def cv_rmse(y_true, y_pred):
    return float(np.sqrt(mean_squared_error(y_true, y_pred)) / y_true.mean())


def adjusted_r2(y_true, y_pred, n_predictors):
    r2 = r2_score(y_true, y_pred)
    nn = len(y_true)
    return float(1 - (1 - r2) * (nn - 1) / (nn - n_predictors - 1))


metrics_table = {}
for m in MODEL_NAMES:
    tp = test_pred[m]
    mask = ~np.isnan(tp)
    yt = y[mask].astype(float)
    yp = tp[mask]
    mae_naive, rmse_naive = naive_baseline_errors(yt)

    row = {
        "n_held_out": int(mask.sum()),
        "MAE": float(mean_absolute_error(yt, yp)),
        "MSE": float(mean_squared_error(yt, yp)),
        "RMSE": float(np.sqrt(mean_squared_error(yt, yp))),
        "MedAE": float(median_absolute_error(yt, yp)),
        "MaxError": float(max_error(yt, yp)),
        "MBE": float(np.mean(yp - yt)),
        "SSE": float(np.sum((yt - yp) ** 2)),
        "SAE": float(np.sum(np.abs(yt - yp))),
        "RMSLE": float(np.sqrt(mean_squared_log_error(yt, np.clip(yp, 1e-9, None)))),
        "MSLE": float(mean_squared_log_error(yt, np.clip(yp, 1e-9, None))),
        "HuberLoss": float(huber_loss(yt, yp, delta=1.0)),
        "LogCoshLoss": float(log_cosh_loss(yt, yp)),
        "PinballLoss_tau0.5": float(pinball_loss(yt, yp, tau=0.5)),
        "MAPE_pct_nonzero_actual": mape_on_nonzero(yt, yp),
        "SMAPE_pct": float(smape(yt, yp)),
        "WMAPE_pct": float(wmape(yt, yp)),
        "MPE_pct_nonzero_actual": mpe_on_nonzero(yt, yp),
        "MASE_naivemean": float(mean_absolute_error(yt, yp) / mae_naive),
        "RMSSE_naivemean": float(np.sqrt(mean_squared_error(yt, yp)) / rmse_naive),
        "MAAPE_nonzero_actual": maape(yt, yp),
        "RSE": float(rse(yt, yp)),
        "RRSE": float(np.sqrt(rse(yt, yp))),
        "RAE": float(rae(yt, yp)),
        "NRMSE": float(nrmse(yt, yp)),
        "NMAE": float(nmae(yt, yp)),
        "CV_RMSE_pct": float(cv_rmse(yt, yp) * 100),
        "R2": float(r2_score(yt, yp)),
        "AdjustedR2": adjusted_r2(yt, yp, n_predictors=p_params),
        "ExplainedVarianceScore": float(explained_variance_score(yt, yp)),
        "TSS": float(np.sum((yt - yt.mean()) ** 2)),
        "ESS": float(np.sum((yp - yt.mean()) ** 2)),
    }
    metrics_table[m] = row
    print(f"  {m}: MAE={row['MAE']:.4f} RMSE={row['RMSE']:.4f} R2={row['R2']:.4f}")

# ---------------------------------------------------------------------------
# Per-linkage-family error breakdown, best model (by held-out MAE).
# ---------------------------------------------------------------------------
best_model = min(MODEL_NAMES, key=lambda m: metrics_table[m]["MAE"])
print(f"\nBest model by held-out MAE: {best_model}")
tp_best = test_pred[best_model]
fam_breakdown = {}
for fam in sorted(work.linkage_family.unique()):
    mask = (work.linkage_family.values == fam) & (~np.isnan(tp_best))
    if mask.sum() < 5:
        continue
    yt = y[mask].astype(float)
    yp = tp_best[mask]
    fam_breakdown[fam] = {
        "n": int(mask.sum()),
        "n_papers": int(work.doi[mask].nunique()),
        "MAE": float(mean_absolute_error(yt, yp)),
        "RMSE": float(np.sqrt(mean_squared_error(yt, yp))),
    }

# ---------------------------------------------------------------------------
# Taylor-diagram statistics, all 15 models.
# ---------------------------------------------------------------------------
taylor_stats = {}
y_std_ref = None
for m in MODEL_NAMES:
    tp = test_pred[m]
    mask = ~np.isnan(tp)
    yt = y[mask].astype(float)
    yp = tp[mask]
    corr = float(np.corrcoef(yt, yp)[0, 1])
    taylor_stats[m] = {"corr": corr, "std_pred": float(np.std(yp)), "std_actual": float(np.std(yt))}
    if y_std_ref is None:
        y_std_ref = float(np.std(yt))

out = {
    "n_records": n,
    "n_papers": int(work.doi.nunique()),
    "model_names": MODEL_NAMES,
    "model_labels": MODEL_LABELS,
    "n_cv_repeats": N_SPLITS_CV,
    "leverage": {
        "values": leverage.tolist(),
        "n_params": p_params,
        "warning_threshold": float(leverage_warning),
        "reference_model": REF_MODEL,
        "standardized_residual": std_resid.tolist(),
    },
    "train_pred": {m: train_pred[m].tolist() for m in MODEL_NAMES},
    "test_pred": {m: test_pred[m].tolist() for m in MODEL_NAMES},
    "actual": y.tolist(),
    "linkage_family": work.linkage_family.tolist(),
    "doi": work.doi.tolist(),
    "error_metrics": metrics_table,
    "best_model_by_mae": best_model,
    "family_breakdown_best_model": fam_breakdown,
    "taylor_stats": taylor_stats,
    "y_std_reference": y_std_ref,
}
with open("data/ml_comprehensive_diagnostics.json", "w") as f:
    json.dump(out, f, indent=2)
print("\nwrote data/ml_comprehensive_diagnostics.json")

# ---------------------------------------------------------------------------
# SHAP feature attribution, Random Forest, one representative grouped held-out split.
# ---------------------------------------------------------------------------
import shap

gss1 = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=RNG_SEED)
train_idx, test_idx = next(gss1.split(X_full, y, groups))
pipe_rf = make_pipeline("rf")
pipe_rf.fit(X_full.iloc[train_idx], y[train_idx])
pre_rf = pipe_rf.named_steps["pre"]
clf_rf = pipe_rf.named_steps["clf"]
feat_names = list(pre_rf.named_transformers_["cat"].get_feature_names_out(
    ["test_medium", "severity_tier", "linkage_family"])) + NUM_COLS
X_test_t = pre_rf.transform(X_full.iloc[test_idx])

explainer = shap.TreeExplainer(clf_rf)
shap_values = explainer.shap_values(X_test_t)
if isinstance(shap_values, list):
    shap_values = shap_values[1]
elif shap_values.ndim == 3:
    shap_values = shap_values[:, :, 1]

np.save("data/shap_values.npy", shap_values)
np.save("data/shap_X_test.npy", X_test_t if not hasattr(X_test_t, "toarray") else X_test_t.toarray())
with open("data/shap_feature_names.json", "w") as f:
    json.dump(feat_names, f)
print("wrote SHAP values, feature matrix, and feature names to data/")
