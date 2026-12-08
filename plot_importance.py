"""Bar charts of permutation importance for the best model of each target.

Run after train_models.py and train_cancel.py; this only reads their CSV output.

    python plot_importance.py

Input  (model-results/): feature_importance.csv          (likeness, drop in R²)
                         cancel_feature_importance.csv   (cancellation, drop in AUC)
Output (model-results/): feature_importance.png          two panels, top 15 each

Bars show the mean drop in score over 30 shuffles of a feature on held-out data;
whiskers are ± one standard deviation. Democratic vote share is drawn in orange
so its rank is easy to find, since prior work found it the strongest predictor.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # write files only, never open a window
import matplotlib.pyplot as plt
import pandas as pd

RESULTS = Path("model-results")
TOP = 15
BAR, HIGHLIGHT = "#257de0", "#f47230"
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e5e5e5"

PANELS = [
    ("feature_importance.csv", "Likeness (extra trees, no population/density/area)",
     "Drop in R² when shuffled"),
    ("cancel_feature_importance.csv", "Cancellation (extra trees, all features)",
     "Drop in ROC AUC when shuffled"),
]

SPECIAL = {
    "pct_dem_2024": "Democratic vote share 2024", "income_per_capita": "Income per capita",
    "poverty_rate": "Poverty rate", "unemployment_rate": "Unemployment rate",
    "population": "Population", "pop_density_per_sqmi": "Population density",
    "land_area_sqmi": "Land area", "pct_65_plus": "Age 65+", "pct_under_30": "Under 30",
    "pct_owner_occupied": "Owner-occupied homes", "pct_renter_occupied": "Renter-occupied homes",
    "pct_two_races_incl_other": "Two races (incl. other)",
    "pct_two_races_excl_other_or_3plus": "Two races (excl. other) or 3+",
    "pct_american_indian_alaska_native": "American Indian / Alaska Native",
    "edu_pct_9th_12th_no_diploma": "Edu: 9th-12th, no diploma",
    "edu_pct_less_than_9th_grade": "Edu: less than 9th grade",
}


def pretty(col):
    if col in SPECIAL:
        return SPECIAL[col]
    for prefix, label in [("emp_pct_", "Jobs: "), ("edu_pct_", "Edu: "), ("pct_", "")]:
        if col.startswith(prefix):
            return label + col[len(prefix):].replace("_", " ").capitalize()
    return col


def main():
    fig, axes = plt.subplots(1, 2, figsize=(13, 6.2))
    for ax, (csv, title, xlabel) in zip(axes, PANELS):
        path = RESULTS / csv
        if not path.exists():
            ax.set_axis_off()
            print(f"missing {path}, skipped")
            continue
        imp = pd.read_csv(path)
        imp["rank"] = range(1, len(imp) + 1)
        top = imp.head(TOP).iloc[::-1]  # most important at the top
        colors = [HIGHLIGHT if f == "pct_dem_2024" else BAR for f in top["feature"]]
        ax.barh([pretty(f) for f in top["feature"]], top["importance"], color=colors,
                xerr=top["std"], error_kw=dict(ecolor=TEXT_2, lw=0.8, capsize=0), height=0.7)
        ax.axvline(0, color=TEXT_2, lw=0.8)
        ax.set_title(title, color=TEXT, fontsize=11.5, loc="left")
        ax.set_xlabel(xlabel, color=TEXT_2, fontsize=10)
        ax.tick_params(colors=TEXT_2, labelsize=9.5)
        ax.tick_params(axis="y", colors=TEXT, length=0)
        ax.grid(axis="x", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(GRID)
        dem = imp.loc[imp["feature"] == "pct_dem_2024", "rank"]
        if len(dem) and dem.iloc[0] > TOP:
            ax.text(1, -0.12, f"Democratic vote share ranks {dem.iloc[0]} of {len(imp)}",
                    transform=ax.transAxes, ha="right", color=HIGHLIGHT, fontsize=9)
    fig.tight_layout(w_pad=3)
    out = RESULTS / "feature_importance.png"
    fig.savefig(out, dpi=200, facecolor="white")
    print(f"saved {out}")


if __name__ == "__main__":
    main()
