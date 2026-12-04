"""Classify whether a county's likeness is exactly 0.

Input : merged-data/features_with_likeness.csv  (run merge_likeness.py first)
Output: model-results/clf_cv_results.csv, clf_feature_importance.csv
        model-results/clf_cv_results.png  Brier score and Brier skill score per model

Brier score = mean squared error of the predicted probability; Brier skill score
= 1 - Brier / Brier of always predicting the base rate, i.e. R² on the 0/1 target.

Target is_zero = (likeness == 0); positive class = likeness is zero.
Compared with repeated stratified 5-fold CV. ROC AUC / average precision use
predicted probabilities; accuracy / balanced accuracy / F1 use the 0.5 cutoff.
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
from sklearn.model_selection import (RepeatedStratifiedKFold, cross_validate,
                                     train_test_split)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from plot_results import brier_skill_score, plot_model_comparison

warnings.filterwarnings("ignore")
SEED = 42
OUT = Path("model-results")
OUT.mkdir(exist_ok=True)

df = pd.read_csv("merged-data/features_with_likeness.csv", dtype={"GEOID": str})
y = (df["likeness"] == 0).astype(int)
X_all = df.drop(columns=["GEOID", "likeness"])
for c in ["population", "pop_density_per_sqmi", "land_area_sqmi", "income_per_capita"]:
    X_all[c] = np.log1p(X_all[c])
feature_sets = {
    "all features": X_all,
    "no population/density/area": X_all.drop(
        columns=["population", "pop_density_per_sqmi", "land_area_sqmi"]),
}
print(f"{len(X_all)} rows, {X_all.shape[1]} features, "
      f"zero-likeness share {y.mean():.3f}")

scaled = lambda m: make_pipeline(StandardScaler(), m)
models = {
    "baseline_majority": DummyClassifier(strategy="prior"),
    "logistic_l2": scaled(LogisticRegression(C=0.1, max_iter=2000)),
    "logistic_l1": scaled(LogisticRegression(C=0.1, penalty="l1", solver="liblinear")),
    "knn": scaled(KNeighborsClassifier(n_neighbors=15)),
    "svc_rbf": scaled(SVC(C=1.0, probability=True, random_state=SEED)),
    "random_forest": RandomForestClassifier(
        n_estimators=300, min_samples_leaf=3, n_jobs=-1, random_state=SEED),
    "extra_trees": ExtraTreesClassifier(
        n_estimators=300, min_samples_leaf=3, n_jobs=-1, random_state=SEED),
    "hist_gradient_boosting": HistGradientBoostingClassifier(
        max_iter=200, learning_rate=0.05, max_leaf_nodes=10,
        l2_regularization=1.0, random_state=SEED),
}

cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=SEED)
scoring = {"auc": "roc_auc", "ap": "average_precision", "acc": "accuracy",
           "bal_acc": "balanced_accuracy", "f1": "f1",
           "brier": "neg_brier_score", "bss": brier_skill_score}

rows = []
for fs_name, X in feature_sets.items():
    for name, model in models.items():
        r = cross_validate(model, X, y, cv=cv, scoring=scoring)
        rows.append({"features": fs_name, "model": name,
                     "auc": r["test_auc"].mean(), "auc_std": r["test_auc"].std(),
                     "avg_precision": r["test_ap"].mean(),
                     "accuracy": r["test_acc"].mean(),
                     "balanced_acc": r["test_bal_acc"].mean(),
                     "f1": r["test_f1"].mean(),
                     "brier": -r["test_brier"].mean(), "brier_std": r["test_brier"].std(),
                     "brier_skill": r["test_bss"].mean(),
                     "brier_skill_std": r["test_bss"].std()})

results = (pd.DataFrame(rows).sort_values(["features", "auc"], ascending=[True, False])
           .reset_index(drop=True))
print(results.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
results.to_csv(OUT / "clf_cv_results.csv", index=False)
plot_model_comparison(
    results, "brier", "Brier score",
    "brier_skill", "Brier skill score (variance explained)",
    "Classifying zero acceptance (likeness = 0)", OUT / "clf_cv_results.png")

top = results[results["model"] != "baseline_majority"].sort_values(
    "auc", ascending=False).iloc[0]
best, X = top["model"], feature_sets[top["features"]]
print(f"\nBest by AUC: {best} on '{top['features']}'")
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, random_state=SEED,
                                      stratify=y)
m = models[best].fit(Xtr, ytr)
from sklearn.metrics import roc_auc_score
print(f"Held-out 25% test AUC: {roc_auc_score(yte, m.predict_proba(Xte)[:, 1]):.3f}")
pi = permutation_importance(m, Xte, yte, scoring="roc_auc", n_repeats=30,
                            random_state=SEED, n_jobs=1)
imp = (pd.DataFrame({"feature": X.columns, "importance": pi.importances_mean,
                     "std": pi.importances_std})
       .sort_values("importance", ascending=False))
imp.to_csv(OUT / "clf_feature_importance.csv", index=False)
print(imp.head(10).to_string(index=False))
