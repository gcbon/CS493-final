"""Predict whether a data-center project is canceled, from county census data.

Input : merged-data/features_with_status.csv   (run merge_status.py first)
Output: model-results/cancel_cv_results.csv, cancel_feature_importance.csv
        (includes Brier score and Brier skill score = R² on the 0/1 target using
        predicted probabilities). Chart the results with plot_cv_results.py.

Target: canceled = (status == "canceled"); operational and expansion are
the negative class. One row = one project, but a county can have several
projects, so cross-validation is grouped by GEOID (a county never appears in
both train and test), repeated over 5 shuffles and stratified on the target.
Positive class is rare (~22%). Models are unweighted, so predicted probabilities
stay calibrated to the true base rate; they are scored mainly by ROC AUC and
average precision. Balanced accuracy and F1 use the 0.5 cutoff, which few
projects reach, so those two metrics will be low.
"""
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import (ExtraTreesClassifier, HistGradientBoostingClassifier,
                              RandomForestClassifier)
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, cross_validate
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from model_metrics import brier_skill_score

warnings.filterwarnings("ignore")
SEED = 42
OUT = Path("model-results")
OUT.mkdir(exist_ok=True)

SIZE_COLS = ["population", "pop_density_per_sqmi", "land_area_sqmi"]


def prepare_features(df):
    """County feature table -> model inputs (drops IDs/target, log-scales skewed columns)."""
    X = df.drop(columns=["GEOID", "status"], errors="ignore")
    for c in SIZE_COLS + ["income_per_capita"]:
        X[c] = np.log1p(X[c])
    return X


df = pd.read_csv("merged-data/features_with_status.csv", dtype={"GEOID": str})
y = (df["status"] == "canceled").astype(int)
groups = df["GEOID"]
X_all = prepare_features(df)
feature_sets = {
    "all features": X_all,
    "no population/density/area": X_all.drop(columns=SIZE_COLS),
}

scaled = lambda m: make_pipeline(StandardScaler(), m)
models = {
    "baseline_prior": DummyClassifier(strategy="prior"),
    "logistic_l2": scaled(LogisticRegression(C=0.1, max_iter=2000)),
    "logistic_l1": scaled(LogisticRegression(C=0.1, penalty="l1", solver="liblinear")),
    "knn": scaled(KNeighborsClassifier(n_neighbors=15)),
    "svc_rbf": scaled(SVC(C=1.0, probability=True, random_state=SEED)),
    "random_forest": RandomForestClassifier(
        n_estimators=300, min_samples_leaf=3, n_jobs=-1, random_state=SEED),
    "extra_trees": ExtraTreesClassifier(
        n_estimators=300, min_samples_leaf=3, n_jobs=-1, random_state=SEED),
    "hist_gradient_boosting": HistGradientBoostingClassifier(
        max_iter=200, learning_rate=0.05, max_leaf_nodes=10, l2_regularization=1.0,
        random_state=SEED),
}


def main():
    print(f"{len(X_all)} projects in {groups.nunique()} counties, "
          f"{X_all.shape[1]} features, canceled share {y.mean():.3f}")

    # 5 repeats of grouped, stratified 5-fold CV
    splits = [s for rep in range(5)
              for s in StratifiedGroupKFold(5, shuffle=True, random_state=rep)
              .split(X_all, y, groups)]
    scoring = {"auc": "roc_auc", "ap": "average_precision",
               "bal_acc": "balanced_accuracy", "f1": "f1",
               "brier": "neg_brier_score", "bss": brier_skill_score}

    rows = []
    for fs_name, X in feature_sets.items():
        for name, model in models.items():
            r = cross_validate(model, X, y, cv=splits, scoring=scoring)
            rows.append({"features": fs_name, "model": name,
                         "auc": r["test_auc"].mean(), "auc_std": r["test_auc"].std(),
                         "avg_precision": r["test_ap"].mean(),
                         "balanced_acc": r["test_bal_acc"].mean(),
                         "f1": r["test_f1"].mean(),
                         "brier": -r["test_brier"].mean(), "brier_std": r["test_brier"].std(),
                         "brier_skill": r["test_bss"].mean(),
                         "brier_skill_std": r["test_bss"].std()})

    results = (pd.DataFrame(rows).sort_values(["features", "auc"], ascending=[True, False])
               .reset_index(drop=True))
    print(f"(baseline average precision = canceled share = {y.mean():.3f})")
    print(results.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    results.to_csv(OUT / "cancel_cv_results.csv", index=False)

    top = results[results["model"] != "baseline_prior"].sort_values(
        "auc", ascending=False).iloc[0]
    best, X = top["model"], feature_sets[top["features"]]
    print(f"\nBest by AUC: {best} on '{top['features']}'")
    tr, te = next(StratifiedGroupKFold(4, shuffle=True, random_state=SEED)
                  .split(X, y, groups))  # grouped ~25% hold-out
    m = models[best].fit(X.iloc[tr], y.iloc[tr])
    print(f"Held-out (grouped ~25%) test AUC: "
          f"{roc_auc_score(y.iloc[te], m.predict_proba(X.iloc[te])[:, 1]):.3f}")
    pi = permutation_importance(m, X.iloc[te], y.iloc[te], scoring="roc_auc",
                                n_repeats=30, random_state=SEED, n_jobs=1)
    imp = (pd.DataFrame({"feature": X.columns, "importance": pi.importances_mean,
                         "std": pi.importances_std})
           .sort_values("importance", ascending=False))
    imp.to_csv(OUT / "cancel_feature_importance.csv", index=False)
    print(imp.head(10).to_string(index=False))


if __name__ == "__main__":
    main()
