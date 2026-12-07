"""Map each county's predicted probability that a data-center project is canceled.

Uses the best cancellation model from train_cancel.py (highest cross-validated AUC
in model-results/cancel_cv_results.csv, so run train_cancel.py first).

    python plot_cancel_map.py

Predictions:
  - Counties with projects (the training data) get out-of-fold probabilities from
    grouped 5-fold CV, so the map never shows a county scored by a model that saw
    its own projects.
  - Every other county with complete features gets a probability from the model
    fit on all projects.
Features are per county, so every project in a county shares one probability.

Output (model-results/):
  cancel_probability_by_county.csv  GEOID, probability, has_projects, source
  cancel_probability_map.png        lower-48 county map (AK excluded from the data,
                                    HI and territories left off the map)
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # write files only, never open a window
import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from sklearn.base import clone
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict

from train_cancel import SEED, feature_sets, groups, models, prepare_features, y

RESULTS = Path("model-results")
COUNTIES = "raw-target-data/tl_2025_us_county.zip"
NOT_LOWER_48 = {"02", "15", "60", "66", "69", "72", "78"}  # AK, HI, territories
TEXT, TEXT_2 = "#191919", "#666666"
NO_DATA, STATE_LINE = "#d9d9d9", "#8c8c8c"
CMAP = "Oranges"

# --- pick the best model the same way train_cancel.py does ---------------------
cv = pd.read_csv(RESULTS / "cancel_cv_results.csv")
top = (cv[cv["model"] != "baseline_prior"].sort_values("auc", ascending=False).iloc[0])
name, fs_name = top["model"], top["features"]
X = feature_sets[fs_name]
print(f"Best by AUC: {name} on '{fs_name}' (CV AUC {top['auc']:.3f})")

# --- out-of-fold probabilities for counties with projects ----------------------
cv_split = StratifiedGroupKFold(5, shuffle=True, random_state=SEED)
oof = cross_val_predict(clone(models[name]), X, y, groups=groups, cv=cv_split,
                        method="predict_proba")[:, 1]
proj = (pd.DataFrame({"GEOID": groups.values, "probability": oof})
        .groupby("GEOID", as_index=False)["probability"].mean())
proj["has_projects"], proj["source"] = True, "out_of_fold"

# --- full-model probabilities for every other county --------------------------
full = clone(models[name]).fit(X, y)
counties = pd.read_csv("merged-data/census_features_full.csv", dtype={"GEOID": str})
Xc = prepare_features(counties)[X.columns]
ok = Xc.notna().all(axis=1)
rest = pd.DataFrame({"GEOID": counties.loc[ok, "GEOID"],
                     "probability": full.predict_proba(Xc[ok])[:, 1]})
rest = rest[~rest["GEOID"].isin(proj["GEOID"])]
rest["has_projects"], rest["source"] = False, "full_model"

pred = pd.concat([proj, rest], ignore_index=True).sort_values("GEOID")
pred.to_csv(RESULTS / "cancel_probability_by_county.csv", index=False)
print(f"{len(pred)} counties with a probability "
      f"({len(proj)} out-of-fold, {len(rest)} from the full model); "
      f"{(~ok).sum()} skipped for missing features")
print(f"probability min {pred.probability.min():.3f}, "
      f"median {pred.probability.median():.3f}, max {pred.probability.max():.3f}; "
      f"mean over projects {oof.mean():.3f} (canceled share {y.mean():.3f})")

# --- map ----------------------------------------------------------------------
shapes = gpd.read_file(COUNTIES)[["GEOID", "STATEFP", "geometry"]]
shapes = shapes[~shapes["STATEFP"].isin(NOT_LOWER_48)].to_crs(5070)  # Albers
gdf = shapes.merge(pred, on="GEOID", how="left")
states = shapes.dissolve(by="STATEFP")

vmax = float(np.ceil(pred["probability"].quantile(0.98) * 20) / 20)  # round up to .05
norm = Normalize(0, vmax)

fig, ax = plt.subplots(figsize=(13, 8))
gdf[gdf["probability"].isna()].plot(ax=ax, color=NO_DATA, edgecolor="white", linewidth=0.1)
gdf[gdf["probability"].notna()].plot(ax=ax, column="probability", cmap=CMAP, norm=norm,
                                     edgecolor="white", linewidth=0.1)
states.boundary.plot(ax=ax, color=STATE_LINE, linewidth=0.5)
gdf[gdf["has_projects"] == True].boundary.plot(ax=ax, color=TEXT, linewidth=0.6)
ax.set_axis_off()
ax.set_aspect("equal")

sm = plt.cm.ScalarMappable(cmap=CMAP, norm=norm)
cbar = fig.colorbar(sm, ax=ax, orientation="horizontal", fraction=0.035, pad=0.02,
                    shrink=0.5, extend="max" if pred["probability"].max() > vmax else "neither")
cbar.set_label("Predicted probability a project is canceled", color=TEXT, fontsize=11)
cbar.ax.tick_params(colors=TEXT_2, labelsize=9)
cbar.outline.set_visible(False)

ax.legend(handles=[Line2D([], [], color=TEXT, linewidth=1.2,
                          label="County with data-center projects (out-of-fold prediction)"),
                   Patch(facecolor=NO_DATA, label="No data (missing features)")],
          loc="lower left", frameon=False, fontsize=9, labelcolor=TEXT)
pretty = name.replace("_", " ")
fig.suptitle(f"Predicted data-center cancellation risk by county ({pretty}, {fs_name})",
             color=TEXT, fontsize=14, y=0.95)
ax.set_title(f"Mean out-of-fold predicted risk across projects: {oof.mean():.0%}; "
             f"observed canceled share: {y.mean():.0%}. Other counties are scored by the "
             f"model trained on all {len(y)} projects.", color=TEXT_2, fontsize=9.5)

out = RESULTS / "cancel_probability_map.png"
fig.savefig(out, dpi=200, bbox_inches="tight", facecolor="white")
print(f"saved {out}")
