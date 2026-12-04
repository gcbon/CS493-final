"""Draw model-comparison charts from the saved cross-validation results.

Run after any of the train_*.py scripts; this only reads their CSV output, so
chart design changes never require re-running the models.

    python plot_cv_results.py

Input -> output (both in model-results/):
  cv_results.csv        -> cv_results.png         MSE and R²            (train_models.py)
  clf_cv_results.csv    -> clf_cv_results.png     Brier and Brier skill (train_classifiers.py)
  cancel_cv_results.csv -> cancel_cv_results.png  Brier and Brier skill (train_cancel.py)
  all three             -> best_models.png, best_models.csv
                           each task's winning model vs. its baseline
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
from matplotlib.ticker import MaxNLocator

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

BRIER = ("brier", "Brier score", "brier_skill", "Brier skill score (variance explained)")
# csv name, (error column, error label, score column, score label), chart title
CHARTS = [
    ("cv_results.csv", ("mse_mean", "MSE", "r2_mean", "R²"),
     "Predicting the smoothed acceptance rate (likeness)"),
    ("clf_cv_results.csv", BRIER, "Classifying zero acceptance (likeness = 0)"),
    ("cancel_cv_results.csv", BRIER, "Predicting project cancellation"),
]
# short task names for the best-models chart
TASK_NAMES = {"cv_results.csv": "Acceptance rate (regression)",
              "clf_cv_results.csv": "Zero acceptance (classification)",
              "cancel_cv_results.csv": "Cancellation (classification)"}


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
    panels = [(axes[0], error_col, f"{error_label} (lower is better)"),
              (axes[1], score_col, f"{score_label} (higher is better)")]
    for ax, col, xlabel in panels:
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
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5))  # keep tick labels apart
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
    fig.tight_layout(rect=(0, 0.03, 1, 0.95))
    fig.savefig(path, dpi=200)
    plt.close(fig)
    print(f"Saved {path}")


def plot_best_models(best, path):
    """Save a two-panel chart comparing each task's winning model with its baseline.

    `best` has one row per task: task, model, features, error, score,
    base_error, base_score.
    """
    y = np.arange(len(best))[::-1]  # first task at the top
    h = 0.38
    fig, axes = plt.subplots(1, 2, figsize=(11, 1.3 * len(best) + 1.8), sharey=True)
    panels = [(axes[0], "error", "base_error",
               "MSE / Brier score (lower is better)"),
              (axes[1], "score", "base_score",
               "R² / Brier skill score (higher is better)")]
    for ax, col, base_col, xlabel in panels:
        ax.barh(y + h / 2, best[col], height=h * 0.9, color=COLORS[0])
        ax.barh(y - h / 2, best[base_col], height=h * 0.9, color=BASELINE)
        for yi, v in zip(y, best[col]):  # label only the winners' values
            ax.annotate(f"{v:.3f}", (v, yi + h / 2), xytext=(4 if v >= 0 else -4, 0),
                        textcoords="offset points", va="center",
                        ha="left" if v >= 0 else "right", color=TEXT, fontsize=9)
        ax.axvline(0, color=TEXT_2, linewidth=1)
        ax.set_xlabel(xlabel, color=TEXT)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.margins(x=0.15)  # room for the value labels
        ax.grid(axis="x", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.tick_params(colors=TEXT_2, length=0)
    labels = [f"{r.task}\n{MODEL_NAMES.get(r.model, r.model)}, {r.features}"
              for r in best.itertuples()]
    axes[0].set_yticks(y, labels)
    axes[0].tick_params(axis="y", colors=TEXT)
    fig.suptitle("Best model for each task compared with its baseline", color=TEXT,
                 x=0.01, ha="left", fontsize=13)
    fig.legend(handles=[Patch(color=COLORS[0], label="Best model"),
                        Patch(color=BASELINE, label="Baseline (no features)")],
               frameon=False, ncols=2, loc="upper right", bbox_to_anchor=(0.99, 0.995))
    fig.text(0.01, 0.01, "Best model = highest cross-validated R² (regression) or "
             "Brier skill score (classification), excluding the baseline. "
             "Brier score is the MSE of predicted probabilities.",
             color=TEXT_2, fontsize=8)
    fig.tight_layout(rect=(0, 0.03, 1, 0.93))
    fig.savefig(path, dpi=200)
    plt.close(fig)
    print(f"Saved {path}")


def main():
    best_rows = []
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

        # winning model (any feature set) by variance explained, plus its baseline
        is_base = results["model"].str.startswith("baseline")
        win = results[~is_base].sort_values(score, ascending=False).iloc[0]
        base = results[is_base & (results["features"] == win["features"])].iloc[0]
        best_rows.append({"task": TASK_NAMES[csv], "model": win["model"],
                          "features": win["features"],
                          "error": win[err], "score": win[score],
                          "base_error": base[err], "base_score": base[score]})

    if best_rows:
        best = pd.DataFrame(best_rows)
        best.to_csv(RESULTS / "best_models.csv", index=False)
        plot_best_models(best, RESULTS / "best_models.png")


if __name__ == "__main__":
    main()
