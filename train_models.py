"""Predict `likeness` from county census features.

Input : merged-data/features_with_likeness.csv  (run merge_likeness.py first)
Output: model-results/cv_results.csv         cross-validated metrics per model and feature set
        model-results/cv_results.png         MSE and R² per model (bar chart)
        model-results/feature_importance.csv permutation importance (best model)

GEOID is not used as a feature. With only ~400 rows, models are compared with
repeated 5-fold cross-validation rather than a single train/test split.
"""
from pathlib import Path

import warnings

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import (ExtraTreesRegressor, HistGradientBoostingRegressor,
                              RandomForestRegressor)
from sklearn.inspection import permutation_importance
from sklearn.linear_model import ElasticNet, Lasso, Ridge
from sklearn.model_selection import RepeatedKFold, cross_validate
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

from plot_results import plot_model_comparison

warnings.filterwarnings("ignore")

SEED = 42
OUT = Path("model-results")
OUT.mkdir(exist_ok=True)

df = pd.read_csv("merged-data/features_with_likeness.csv", dtype={"GEOID": str})
y = df["likeness"]
X_all = df.drop(columns=["GEOID", "likeness"])
# log the heavily right-skewed columns
for c in ["population", "pop_density_per_sqmi", "land_area_sqmi", "income_per_capita"]:
    X_all[c] = np.log1p(X_all[c])
# compare against dropping the size columns
feature_sets = {
    "all features": X_all,
    "no population/density/area": X_all.drop(
        columns=["population", "pop_density_per_sqmi", "land_area_sqmi"]),
}
print(f"{len(X_all)} rows, {X_all.shape[1]} features")


class FractionalLogit(BaseEstimator, RegressorMixin):
    """Ridge-penalised binomial GLM, so it handles targets in [0, 1]."""
    def __init__(self, alpha=0.01):
        self.alpha = alpha

    def fit(self, X, y):
        self.model_ = sm.GLM(y, sm.add_constant(X, has_constant="add"),
                             family=sm.families.Binomial()
                             ).fit_regularized(alpha=self.alpha, L1_wt=0.0)
        return self

    def predict(self, X):
        Xc = sm.add_constant(np.asarray(X), has_constant="add")
        return 1 / (1 + np.exp(-Xc @ self.model_.params))


class Clipped(BaseEstimator, RegressorMixin):
    """Likeness lives in [0, 1], so clip predictions before scoring."""
    def __init__(self, model):
        self.model = model

    def fit(self, X, y):
        self.model_ = clone(self.model).fit(X, y)
        return self

    def predict(self, X):
        return np.clip(self.model_.predict(X), 0, 1)

scaled = lambda m: make_pipeline(StandardScaler(), m)
models = {
    "baseline_mean": DummyRegressor(strategy="mean"),
    "ridge": scaled(Ridge(alpha=10)),
    "lasso": scaled(Lasso(alpha=0.01)),
    "elastic_net": scaled(ElasticNet(alpha=0.01, l1_ratio=0.5)),
    "fractional_logit": scaled(FractionalLogit(alpha=0.01)),
    "knn": scaled(KNeighborsRegressor(n_neighbors=15)),
    "svr_rbf": scaled(SVR(C=1.0, epsilon=0.05)),
    "random_forest": RandomForestRegressor(
        n_estimators=300, min_samples_leaf=3, n_jobs=-1, random_state=SEED),
    "extra_trees": ExtraTreesRegressor(
        n_estimators=300, min_samples_leaf=3, n_jobs=-1, random_state=SEED),
    "hist_gradient_boosting": HistGradientBoostingRegressor(
        max_iter=200, learning_rate=0.05, max_leaf_nodes=10,
        l2_regularization=1.0, random_state=SEED),
}

cv = RepeatedKFold(n_splits=5, n_repeats=5, random_state=SEED)
scoring = {"r2": "r2", "mse": "neg_mean_squared_error",
           "rmse": "neg_root_mean_squared_error",
           "mae": "neg_mean_absolute_error"}

rows = []
for fs_name, X in feature_sets.items():
    for name, model in models.items():
        r = cross_validate(Clipped(model), X, y, cv=cv, scoring=scoring)
        rows.append({
            "features": fs_name, "model": name,
            "r2_mean": r["test_r2"].mean(), "r2_std": r["test_r2"].std(),
            "mse_mean": -r["test_mse"].mean(), "mse_std": r["test_mse"].std(),
            "rmse_mean": -r["test_rmse"].mean(), "rmse_std": r["test_rmse"].std(),
            "mae_mean": -r["test_mae"].mean(),
        })

results = (pd.DataFrame(rows).sort_values(["features", "rmse_mean"])
           .reset_index(drop=True))
print(results.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
results.to_csv(OUT / "cv_results.csv", index=False)
plot_model_comparison(
    results, "mse_mean", "MSE", "r2_mean", "R²",
    "Predicting the smoothed acceptance rate (likeness)", OUT / "cv_results.png")

# Feature importance for the best non-baseline model, measured on held-out data
top = results[results["model"] != "baseline_mean"].sort_values("r2_mean", ascending=False).iloc[0]
best, X = top["model"], feature_sets[top["features"]]
print(f"\nBest: {best} on '{top['features']}'")
from sklearn.model_selection import train_test_split
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, random_state=SEED)
m = Clipped(models[best]).fit(Xtr, ytr)
print(f"Held-out 25% test R2: {m.score(Xte, yte):.3f}")
pi = permutation_importance(m, Xte, yte, n_repeats=30, random_state=SEED, n_jobs=1)
imp = (pd.DataFrame({"feature": X.columns, "importance": pi.importances_mean,
                     "std": pi.importances_std})
       .sort_values("importance", ascending=False))
imp.to_csv(OUT / "feature_importance.csv", index=False)
print(imp.head(10).to_string(index=False))
