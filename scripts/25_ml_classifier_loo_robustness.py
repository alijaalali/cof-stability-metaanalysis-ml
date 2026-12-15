"""
Robustness check on the ML chemistry-added-value result: does any single paper drive
the chemistry-added-value AUC delta (the ~+0.15-0.16 lift from adding
linkage_family)? Leave-one-paper-out jackknife, same spirit as the matched-pair
jackknife in 09_independence_robustness_checks.py, applied here to the predictive
modeling result in 07_ml_classifier_feature_importance.py instead. For each of the
74 contributing papers, its records are removed ENTIRELY (not just held out of one
test fold) and the grouped-CV delta-AUC is recomputed on the remaining 73 papers'
data, for all three model families. Reduced to 30 CV repeats per leave-one-out refit
(the main result already used 100 repeats on the full data; this check only needs to
see whether the delta-AUC range shifts substantially, not a fresh headline number).
This is a long-running job (74 papers x 30 repeats x 2 feature sets x 3 models is
real sustained computation) and is best submitted as a batch job rather than run
interactively.
"""
import json
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer

warnings.filterwarnings("ignore")
RNG_SEED = 26260
N_SPLITS_LOO = 30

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


def make_pipeline(model_name, cat_cols, num_cols):
    pre = ColumnTransformer(
        [
            ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
            ("num", StandardScaler(), num_cols),
        ]
    )
    if model_name == "logreg":
        clf = LogisticRegression(max_iter=2000, C=1.0)
    elif model_name == "rf":
        clf = RandomForestClassifier(n_estimators=300, max_depth=6, random_state=0)
    elif model_name == "gbm":
        clf = GradientBoostingClassifier(n_estimators=200, max_depth=2, random_state=0)
    else:
        raise ValueError(model_name)
    return Pipeline([("pre", pre), ("clf", clf)])


def grouped_auc(data, y, groups, cat_cols, num_cols, n_splits, seed):
    X = data[cat_cols + num_cols]
    gss = GroupShuffleSplit(n_splits=n_splits, test_size=0.25, random_state=seed)
    aucs = []
    for model_name in ["logreg", "rf", "gbm"]:
        model_aucs = []
        for train_idx, test_idx in gss.split(X, y, groups):
            y_train, y_test = y[train_idx], y[test_idx]
            if len(np.unique(y_train)) < 2 or len(np.unique(y_test)) < 2:
                continue
            pipe = make_pipeline(model_name, cat_cols, num_cols)
            pipe.fit(X.iloc[train_idx], y_train)
            try:
                proba = pipe.predict_proba(X.iloc[test_idx])[:, 1]
                model_aucs.append(roc_auc_score(y_test, proba))
            except Exception:
                pass
        aucs.append(np.nanmean(model_aucs) if model_aucs else np.nan)
    return aucs  # [logreg, rf, gbm]


papers = work.doi.unique().tolist()
print(f"running leave-one-paper-out jackknife over {len(papers)} papers, "
      f"{N_SPLITS_LOO} CV repeats per refit")

loo_results = {}
deltas_by_model = {"logreg": [], "rf": [], "gbm": []}
for i, held_out in enumerate(papers):
    sub = work[work.doi != held_out].copy()
    y = sub["fully_stable"].values
    groups = sub["doi"].values
    full_aucs = grouped_auc(sub, y, groups, CAT_CONDITION + CAT_CHEMISTRY, NUM_CONDITION,
                             N_SPLITS_LOO, RNG_SEED)
    blind_aucs = grouped_auc(sub, y, groups, CAT_CONDITION, NUM_CONDITION,
                              N_SPLITS_LOO, RNG_SEED)
    deltas = [f - b for f, b in zip(full_aucs, blind_aucs)]
    for mname, d in zip(["logreg", "rf", "gbm"], deltas):
        if not np.isnan(d):
            deltas_by_model[mname].append(d)
    loo_results[held_out] = {"n_removed": int((work.doi == held_out).sum()),
                              "delta_auc_logreg": deltas[0], "delta_auc_rf": deltas[1],
                              "delta_auc_gbm": deltas[2]}
    if (i + 1) % 10 == 0:
        print(f"  ...{i+1}/{len(papers)} papers done")

summary = {}
for mname, vals in deltas_by_model.items():
    arr = np.array(vals)
    summary[mname] = {
        "min_delta_auc": float(arr.min()), "max_delta_auc": float(arr.max()),
        "mean_delta_auc": float(arr.mean()), "range": float(arr.max() - arr.min()),
        "n_valid": int(len(arr)),
    }
    print(f"{mname}: leave-one-paper-out delta-AUC range "
          f"[{arr.min():.3f}, {arr.max():.3f}], mean {arr.mean():.3f}")

out = {"n_papers": len(papers), "n_splits_per_refit": N_SPLITS_LOO,
       "per_paper_results": loo_results, "summary": summary}
with open("data/ml_classifier_loo_robustness.json", "w") as f:
    json.dump(out, f, indent=2)
print("wrote data/ml_classifier_loo_robustness.json")
