"""Draw model-comparison charts from the saved cross-validation results.

Run after any of the train_*.py scripts; this only reads their CSV output, so
chart design changes never require re-running the models.

    python plot_cv_results.py

Input -> output (both in model-results/):
  cv_results.csv        -> cv_results.png         MSE and R²            (train_models.py)
  clf_cv_results.csv    -> clf_cv_results.png     Brier and Brier skill (train_classifiers.py)
  cancel_cv_results.csv -> cancel_cv_results.png  Brier and Brier skill (train_cancel.py)
A missing CSV is skipped with a message.

Each chart has two panels side by side:
  left : cross-validated error for each model (lower is better)
  right: cross-validated variance explained (higher is better; 0 = no better than
         the baseline's constant prediction)
Each model gets one bar per feature set. The baseline model (which uses no
features) is drawn in gray, with a dashed line at its value in each panel, so
every other model can be read against it.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # write files only, never open a window
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

RESULTS = Path("model-results")

# Categorical slots 1-2 (blue, orange) of a colorblind-checked palette
COLORS = ["#257de0", "#f47230"]
BASELINE = "#8c8c8c"
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e5e5e5"

# Code names used in the train_*.py scripts -> names for the chart
MODEL_NAMES = {
    "baseline_mean": "Baseline (predict the mean)",
    "baseline_majority": "Baseline (predict the base rate)",
    "baseline_prior": "Baseline (predict the base rate)",
    "ridge": "Ridge regression",
    "lasso": "Lasso regression",
    "elastic_net": "Elastic net",
    "fractional_logit": "Fractional logistic regression",
    "logistic_l1": "Logistic regression (L1)",
    "logistic_l2": "Logistic regression (L2)",
    "knn": "k-nearest neighbors",
    "svr_rbf": "Support vector regression",
    "svc_rbf": "Support vector machine",
    "random_forest": "Random forest",
    "extra_trees": "Extra trees",
    "hist_gradient_boosting": "Gradient boosting",
}

# Fixed x-axis ranges and ticks, shared by every chart so they can be compared
ERROR_RANGE, ERROR_TICKS = (0, 0.3), [0, 0.1, 0.2, 0.3]
SCORE_RANGE, SCORE_TICKS = (-0.4, 0.2), [-0.4, -0.3, -0.2, -0.1, 0, 0.1, 0.2]

BRIER = ("brier", "Brier score", "brier_skill", "Brier skill score (variance explained)")
# csv name, (error column, error label, score column, score label), chart title
CHARTS = [
    ("cv_results.csv", ("mse_mean", "MSE", "r2_mean", "R²"),
     "Predicting the smoothed acceptance rate (likeness)"),
    ("clf_cv_results.csv", BRIER, "Classifying zero acceptance (likeness = 0)"),
    ("cancel_cv_results.csv", BRIER, "Predicting project cancellation"),
]


def plot_model_comparison(results, error_col, error_label, score_col, score_label,
                          title, path):
    """Save a two-panel bar chart of `results` (one row per features x model)."""
    feature_sets = list(dict.fromkeys(results["features"]))
    # order models by score on the first feature set, best at the top
    order = (results[results["features"] == feature_sets[0]]
             .sort_values(score_col)["model"].tolist())
    is_base = [m.startswith("baseline") for m in order]
    y = np.arange(len(order))
    h = 0.8 / len(feature_sets)

    fig, axes = plt.subplots(1, 2, figsize=(11, 0.45 * len(order) + 1.8),
                             sharey=True)
    panels = [(axes[0], error_col, f"{error_label} (lower is better)",
               ERROR_RANGE, ERROR_TICKS),
              (axes[1], score_col, f"{score_label} (higher is better)",
               SCORE_RANGE, SCORE_TICKS)]
    for ax, col, xlabel, xlim, ticks in panels:
        outside = results[(results[col] < xlim[0]) | (results[col] > xlim[1])]
        for _, r in outside.iterrows():
            print(f"  warning: {r['model']} ({r['features']}) {col} = {r[col]:.3f} "
                  f"is outside the axis range {xlim} and will be cut off")
        for i, fs in enumerate(feature_sets):
            sub = results[results["features"] == fs].set_index("model").loc[order]
            colors = [BASELINE if b else COLORS[i % len(COLORS)] for b in is_base]
            # first feature set on top within each model's group, matching the legend
            ax.barh(y - (i - (len(feature_sets) - 1) / 2) * h, sub[col],
                    height=h * 0.9, color=colors)
        base_value = results.loc[results["model"].str.startswith("baseline"), col].mean()
        ax.axvline(base_value, color=TEXT_2, linewidth=1.2, linestyle="--")
        ax.axvline(0, color=TEXT_2, linewidth=1)
        ax.set_xlabel(xlabel, color=TEXT)
        ax.set_xlim(xlim)
        ax.set_xticks(ticks)
        ax.grid(axis="x", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.tick_params(colors=TEXT_2, length=0)
    axes[0].set_yticks(y, [MODEL_NAMES.get(m, m) for m in order])
    axes[0].tick_params(axis="y", colors=TEXT)
    for label, base in zip(axes[0].get_yticklabels(), is_base):
        if base:
            label.set_fontweight("bold")
    fig.suptitle(title, color=TEXT, x=0.01, ha="left", fontsize=13)
    # legend in its own row under the title so it never covers bars
    handles = [Patch(color=COLORS[i % len(COLORS)], label=fs)
               for i, fs in enumerate(feature_sets)]
    handles.append(Line2D([], [], color=TEXT_2, linestyle="--", label="Baseline"))
    fig.legend(handles=handles, frameon=False, ncols=len(handles),
               loc="upper right", bbox_to_anchor=(0.99, 0.995))
    fig.text(0.01, 0.01, "Bars: mean over cross-validation folds. "
             "Gray bars and dashed line: baseline model, which uses no features.",
             color=TEXT_2, fontsize=8)
    fig.tight_layout(rect=(0, 0.03, 1, 0.95), w_pad=4)  # gap between the panels
    fig.savefig(path, dpi=200)
    plt.close(fig)
    print(f"Saved {path}")


def main():
    for csv, (err, err_label, score, score_label), title in CHARTS:
        src = RESULTS / csv
        if not src.exists():
            print(f"Skipping {src}: not found (run the matching train_*.py first)")
            continue
        results = pd.read_csv(src)
        missing = {err, score} - set(results.columns)
        if missing:
            print(f"Skipping {src}: missing column(s) {sorted(missing)} "
                  f"(re-run the matching train_*.py to regenerate it)")
            continue
        plot_model_comparison(results, err, err_label, score, score_label, title,
                              src.with_suffix(".png"))


if __name__ == "__main__":
    main()
