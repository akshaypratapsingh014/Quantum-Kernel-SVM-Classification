"""Phase 2: tuned classical SVM baseline.

For every dataset and every kernel (linear, poly, rbf) we run GridSearchCV
(5-fold stratified CV on the TRAINING set only), then evaluate the best model
once on the held-out test set.

Run from the project root:
    python -m classical.svm_baseline
    python -m classical.svm_baseline --seeds 0 1 2 3 4
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.svm import SVC

from data.loader import AVAILABLE, load_dataset

# The same C grid will be reused for the quantum kernel in Phase 5,
# so that the comparison is fair.
C_GRID = [0.1, 1, 10, 100]
GAMMA_GRID = [0.01, 0.1, 1, 10]  # features live in [0, pi], so this range is sensible
DEGREE_GRID = [2, 3, 4]
MAX_ITER = 200_000  # safeguard against pathologically slow solver runs

PARAM_GRIDS = {
    "linear": {"C": C_GRID},
    # gamma=10 with degree>=3 makes poly kernel values explode for features in
    # [0, pi] and the solver barely converges (80 s per fit), so it is excluded.
    "poly": {"C": C_GRID, "degree": DEGREE_GRID, "gamma": [0.01, 0.1, 1]},
    "rbf": {"C": C_GRID, "gamma": GAMMA_GRID},
}

RESULTS_DIR = Path("results")
FIG_DIR = Path("figures")


def tune_and_evaluate(d, kernel, seed):
    """Grid-search one kernel on the training set, score once on the test set."""
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    gs = GridSearchCV(
        SVC(kernel=kernel, max_iter=MAX_ITER), PARAM_GRIDS[kernel], cv=cv, scoring="accuracy", n_jobs=-1
    )
    gs.fit(d.X_train, d.y_train)

    # Time a clean refit of the best model, and predict on the test set.
    best = SVC(kernel=kernel, max_iter=MAX_ITER, **gs.best_params_)
    t0 = time.perf_counter()
    best.fit(d.X_train, d.y_train)
    fit_time = time.perf_counter() - t0
    y_pred = best.predict(d.X_test)

    row = {
        "dataset": d.name,
        "kernel": kernel,
        "seed": seed,
        "cv_accuracy": gs.best_score_,
        "test_accuracy": accuracy_score(d.y_test, y_pred),
        "test_f1": f1_score(d.y_test, y_pred),
        "test_precision": precision_score(d.y_test, y_pred),
        "test_recall": recall_score(d.y_test, y_pred),
        "fit_time_s": fit_time,
        "best_params": str(gs.best_params_),
    }
    return row, best


def plot_decision_boundaries(models, out):
    """models: {dataset: {kernel: (fitted_model, split)}} for 2D datasets."""
    names = list(models)
    kernels = list(PARAM_GRIDS)
    fig, axes = plt.subplots(len(names), len(kernels), figsize=(4.5 * len(kernels), 4 * len(names)))
    axes = np.atleast_2d(axes)
    for i, name in enumerate(names):
        for j, kernel in enumerate(kernels):
            model, d = models[name][kernel]
            ax = axes[i, j]
            pad = 0.3
            xx, yy = np.meshgrid(
                np.linspace(d.X_train[:, 0].min() - pad, d.X_train[:, 0].max() + pad, 300),
                np.linspace(d.X_train[:, 1].min() - pad, d.X_train[:, 1].max() + pad, 300),
            )
            zz = model.decision_function(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)
            ax.contourf(xx, yy, zz, levels=[zz.min() - 1, 0, zz.max() + 1], cmap="coolwarm", alpha=0.25) 
            ax.contour(xx, yy, zz, levels=[0], colors="k", linewidths=1.2)
            ax.scatter(d.X_test[:, 0], d.X_test[:, 1], c=d.y_test, cmap="coolwarm",
                       edgecolor="k", s=30)
            acc = accuracy_score(d.y_test, model.predict(d.X_test))
            ax.set_title(f"{name} | {kernel} | test acc {acc:.3f}", fontsize=10)
            ax.set_xlabel("feature 1 (rad)")
            ax.set_ylabel("feature 2 (rad)")
    plt.tight_layout()
    plt.savefig(out, dpi=150)
    plt.close(fig)


def main(seeds, n_samples):
    RESULTS_DIR.mkdir(exist_ok=True)
    FIG_DIR.mkdir(exist_ok=True)
    rows = []
    boundary_models = {}

    for seed in seeds:
        for name in AVAILABLE:
            d = load_dataset(name, n_samples=n_samples, seed=seed)
            for kernel in PARAM_GRIDS:
                row, model = tune_and_evaluate(d, kernel, seed)
                rows.append(row)
                print(f"seed={seed} {name:14s} {kernel:6s} cv={row['cv_accuracy']:.3f} "
                      f"test={row['test_accuracy']:.3f} f1={row['test_f1']:.3f} {row['best_params']}")
                if seed == seeds[0] and d.n_features == 2:
                    boundary_models.setdefault(name, {})[kernel] = (model, d)

    df = pd.DataFrame(rows)
    df.to_csv(RESULTS_DIR / "classical_results.csv", index=False)

    # Best classical kernel per dataset (chosen by CV accuracy, NOT test accuracy,
    # so we never select a model using the test set).
    mean_cv = df.groupby(["dataset", "kernel"], as_index=False).agg(
        cv_accuracy=("cv_accuracy", "mean"),
        test_accuracy=("test_accuracy", "mean"),
        test_accuracy_std=("test_accuracy", "std"),
        test_f1=("test_f1", "mean"),
        fit_time_s=("fit_time_s", "mean"),
    )
    best = mean_cv.loc[mean_cv.groupby("dataset")["cv_accuracy"].idxmax()]
    best.to_csv(RESULTS_DIR / "classical_best_per_dataset.csv", index=False)
    print("\nBest classical kernel per dataset (selected by CV accuracy):")
    print(best.round(3).to_string(index=False))

    if boundary_models:
        plot_decision_boundaries(boundary_models, FIG_DIR / "decision_boundaries.png")
        print("\nsaved figures/decision_boundaries.png")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, nargs="+", default=[42])
    p.add_argument("--n_samples", type=int, default=200)
    a = p.parse_args()
    main(a.seeds, a.n_samples)
    