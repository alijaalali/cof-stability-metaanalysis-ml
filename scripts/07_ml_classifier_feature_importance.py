"""
Predictive-modeling view of chemistry-dependence: does linkage chemistry
add real predictive signal for reported stability beyond the test condition alone, and
which factor matters most.

The earlier correlational/controlled-comparison analyses establish chemistry-
dependence within matched or controlled comparisons. This script asks the
complementary predictive question: if a classifier is given only the test condition
(medium, severity, duration, temperature) -- no chemistry information at all -- how
well can it predict whether a record is reported stable? Then: how much does adding
linkage family actually help? This tests predictive value under grouped (by-paper)
cross-validation, run across fifteen different model families spanning linear,
instance-based, probabilistic, tree, ensemble, and neural-network inductive biases,
to check the result is not an artifact of any one algorithm family.

Target: fully_stable (1 if binary_stable == 1.0, else 0 -- i.e. "unstable" and
"partially stable" are both treated as "not fully stable", since the interesting
predictive question is whether a framework survives a test completely intact).
Grouping: every split, importance estimate, and reported metric respects paper
identity (DOI) as the resampling unit, never the individual record -- the same
source-level-not-row-level discipline used everywhere else in this program.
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
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.metrics import accuracy_score, roc_auc_score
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
N_SPLITS = 100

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

CAT_CONDITION = ["test_medium", "severity_tier"]
NUM_CONDITION = ["duration_days_log", "temperature_C_num", "temp_missing", "duration_missing"]
CAT_CHEMISTRY = ["linkage_family"]

y = work["fully_stable"].values
groups = work["doi"].values

print(f"n records = {len(work)}, n papers = {work.doi.nunique()}, "
      f"base rate fully_stable = {y.mean():.3f}")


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


def make_pipeline(model_name, cat_cols, num_cols):
    pre = ColumnTransformer(
        [
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
            ("num", StandardScaler(), num_cols),
        ]
    )
    return Pipeline([("pre", pre), ("clf", make_classifier(model_name))])


def grouped_repeated_eval(model_name, cat_cols, num_cols, n_splits=N_SPLITS, seed=RNG_SEED):
    X = work[cat_cols + num_cols]
    gss = GroupShuffleSplit(n_splits=n_splits, test_size=0.25, random_state=seed)
    accs, aucs = [], []
    for train_idx, test_idx in gss.split(X, y, groups):
        y_train, y_test = y[train_idx], y[test_idx]
        if len(np.unique(y_train)) < 2 or len(np.unique(y_test)) < 2:
            continue
        pipe = make_pipeline(model_name, cat_cols, num_cols)
        pipe.fit(X.iloc[train_idx], y_train)
        pred = pipe.predict(X.iloc[test_idx])
        accs.append(accuracy_score(y_test, pred))
        try:
            if hasattr(pipe, "predict_proba"):
                proba = pipe.predict_proba(X.iloc[test_idx])[:, 1]
            else:
                proba = pipe.decision_function(X.iloc[test_idx])
            aucs.append(roc_auc_score(y_test, proba))
        except Exception:
            pass
    return np.array(accs), np.array(aucs)


results = {}
print("\n=== Full model (condition + chemistry features) ===")
for model_name in MODEL_NAMES:
    accs, aucs = grouped_repeated_eval(
        model_name, CAT_CONDITION + CAT_CHEMISTRY, NUM_CONDITION
    )
    results[f"full_{model_name}"] = {
        "acc_mean": float(accs.mean()),
        "acc_ci": [float(np.percentile(accs, 2.5)), float(np.percentile(accs, 97.5))],
        "auc_mean": float(np.nanmean(aucs)) if len(aucs) else None,
        "auc_ci": (
            [float(np.percentile(aucs, 2.5)), float(np.percentile(aucs, 97.5))]
            if len(aucs) else None
        ),
        "n_valid_splits": int(len(accs)),
    }
    print(
        f"  {model_name:12s} acc={accs.mean():.3f} [{np.percentile(accs,2.5):.3f},"
        f"{np.percentile(accs,97.5):.3f}]  AUC={np.nanmean(aucs):.3f} "
        f"[{np.percentile(aucs,2.5):.3f},{np.percentile(aucs,97.5):.3f}]  "
        f"(n_splits={len(accs)})"
    )

print("\n=== Chemistry-blind ablation (condition features only, no linkage_family) ===")
for model_name in MODEL_NAMES:
    accs, aucs = grouped_repeated_eval(model_name, CAT_CONDITION, NUM_CONDITION)
    results[f"blind_{model_name}"] = {
        "acc_mean": float(accs.mean()),
        "acc_ci": [float(np.percentile(accs, 2.5)), float(np.percentile(accs, 97.5))],
        "auc_mean": float(np.nanmean(aucs)) if len(aucs) else None,
        "auc_ci": (
            [float(np.percentile(aucs, 2.5)), float(np.percentile(aucs, 97.5))]
            if len(aucs) else None
        ),
        "n_valid_splits": int(len(accs)),
    }
    print(
        f"  {model_name:12s} acc={accs.mean():.3f} [{np.percentile(accs,2.5):.3f},"
        f"{np.percentile(accs,97.5):.3f}]  AUC={np.nanmean(aucs):.3f} "
        f"[{np.percentile(aucs,2.5):.3f},{np.percentile(aucs,97.5):.3f}]  "
        f"(n_splits={len(accs)})"
    )

print("\n=== Chemistry's added value (full - chemistry-blind), per model ===")
added_value = {}
for model_name in MODEL_NAMES:
    d_auc = results[f"full_{model_name}"]["auc_mean"] - results[f"blind_{model_name}"]["auc_mean"]
    d_acc = results[f"full_{model_name}"]["acc_mean"] - results[f"blind_{model_name}"]["acc_mean"]
    added_value[model_name] = {"delta_auc": round(float(d_auc), 4), "delta_acc": round(float(d_acc), 4)}
    print(f"  {model_name:12s} delta_AUC={d_auc:+.3f}  delta_acc={d_acc:+.3f}")

# ---------------------------------------------------------------------------
# Grouped permutation importance (RF, full feature set), aggregated by feature BLOCK
# (not individual one-hot columns) -- which factor matters most overall.
# ---------------------------------------------------------------------------
print("\n=== Grouped permutation importance (RF, held-out grouped split, block-level) ===")
X_full = work[CAT_CONDITION + CAT_CHEMISTRY + NUM_CONDITION]
gss = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=RNG_SEED)
train_idx, test_idx = next(gss.split(X_full, y, groups))
pipe = make_pipeline("rf", CAT_CONDITION + CAT_CHEMISTRY, NUM_CONDITION)
pipe.fit(X_full.iloc[train_idx], y[train_idx])

pre = pipe.named_steps["pre"]
cat_feature_names = pre.named_transformers_["cat"].get_feature_names_out(
    CAT_CONDITION + CAT_CHEMISTRY
)
all_feature_names = list(cat_feature_names) + NUM_CONDITION


def block_of(name):
    if name.startswith("test_medium_"):
        return "test_medium"
    if name.startswith("severity_tier_"):
        return "severity_tier"
    if name.startswith("linkage_family_"):
        return "linkage_family"
    return name


X_test_transformed = pre.transform(X_full.iloc[test_idx])
if hasattr(X_test_transformed, "toarray"):
    X_test_transformed = X_test_transformed.toarray()

perm = permutation_importance(
    pipe.named_steps["clf"],
    X_test_transformed,
    y[test_idx],
    n_repeats=100,
    random_state=RNG_SEED,
    scoring="roc_auc",
)

block_importance = {}
for name, imp in zip(all_feature_names, perm.importances_mean):
    blk = block_of(name)
    block_importance.setdefault(blk, 0.0)
    block_importance[blk] += max(imp, 0.0)

block_importance = dict(sorted(block_importance.items(), key=lambda kv: -kv[1]))
total = sum(block_importance.values()) or 1.0
for blk, imp in block_importance.items():
    print(f"  {blk:20s} summed perm. importance = {imp:.4f}  ({100*imp/total:.1f}% of total)")

out = {
    "n_records": int(len(work)),
    "n_papers": int(work.doi.nunique()),
    "base_rate_fully_stable": round(float(y.mean()), 4),
    "model_names": MODEL_NAMES,
    "model_labels": MODEL_LABELS,
    "grouped_cv_results": results,
    "chemistry_added_value": added_value,
    "block_permutation_importance": {k: round(float(v), 4) for k, v in block_importance.items()},
    "block_permutation_importance_pct": {
        k: round(100 * float(v) / total, 1) for k, v in block_importance.items()
    },
    "notes": (
        "GroupShuffleSplit (100 repeats, 25% held-out papers each time, never splitting "
        "a paper's own records across train/test) used for all accuracy/AUC numbers; a "
        "single grouped 75/25 split used for the permutation-importance pass (repeating "
        "importance over 100 different splits was judged unnecessary extra compute for a "
        "secondary diagnostic, not a headline number -- flagged here rather than implied "
        "to carry the same uncertainty quantification as the main CV results). All fifteen "
        "model families are reported, not just the best-performing one, per the program's "
        "standing discipline of reporting model-family robustness rather than a single "
        "chosen 'winner'."
    ),
}
with open("data/finding6_ml_classifier.json", "w") as f:
    json.dump(out, f, indent=2)
print("\nSaved data/finding6_ml_classifier.json")
