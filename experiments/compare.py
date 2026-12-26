"""Phase 6: fair comparison of classical SVM and QSVC.

Fairness rules
  * identical data, preprocessing, splits and seeds for every model
  * BOTH sides are tuned using cross-validation on the TRAINING set only
      classical : kernel in {linear, poly, rbf} + its hyper-parameters
      quantum   : feature map in {Z, ZZ}, reps in {1, 2}, feature scale in
                  {0.25, 0.5, 1.0}, and C
  * the test set is used once, to report the final score of the model that
    cross-validation picked (we never pick a model by its test score)
  * 10 random seeds -> mean +/- std, plus a paired Wilcoxon signed-rank test

Run from the project root:
    python -m experiments.compare                       # all datasets (resumable)
    python -m experiments.compare --datasets moons      # one dataset
    python -m experiments.compare --summary-only        # just rebuild tables/plots
"""
from __future__ import annotations

import argparse
import time
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from classical.svm_baseline import tune_and_evaluate
from data.loader import AVAILABLE, load_dataset
from quantum.feature_maps import build_feature_map
from quantum.kernels import _states
from quantum.qsvc import fit_precomputed, metrics

SEEDS = list(range(10))
N_SAMPLES = 200
KERNELS = ("linear", "poly", "rbf")
QUANTUM_GRID = [(kind, reps, scale)
                for kind in ("Z", "ZZ") for reps in (1, 2) for scale in (0.25, 0.5, 1.0)]
DEFAULT_CONFIG = "ZZ r2 s1.0"     # the untuned QSVC from Phase 5

RESULTS_DIR, FIG_DIR = Path("results"), Path("figures")
F_CLASSICAL = RESULTS_DIR / "comparison_classical.csv"
F_QUANTUM = RESULTS_DIR / "comparison_quantum_configs.csv"


def cfg_name(kind, reps, scale):
    return f"{kind} r{reps} s{scale}"


# ----------------------------------------------------------------- running
def classical_rows(d, seed):
    rows = []
    for kernel in KERNELS:
        row, _ = tune_and_evaluate(d, kernel, seed)
        rows.append(row)
    return rows


def quantum_rows(d, seed):
    rows = []
    for kind, reps, scale in QUANTUM_GRID:
        fm = build_feature_map(kind, d.n_features, reps, "linear")
        A = _states(fm, d.X_train * scale)
        B = _states(fm, d.X_test * scale)
        K_train = np.abs(A @ A.conj().T) ** 2
        K_test = np.abs(B @ A.conj().T) ** 2
        C, cv_acc, _, y_pred = fit_precomputed(K_train, K_test, d, seed)
        rows.append({
            "dataset": d.name, "seed": seed, "map": kind, "reps": reps, "scale": scale,
            "config": cfg_name(kind, reps, scale), "best_C": C, "cv_accuracy": cv_acc,
            **metrics(d.y_test, y_pred),
            "offdiag_mean": float(K_train[~np.eye(len(K_train), dtype=bool)].mean()),
        })
    return rows


def _load(path):
    return pd.read_csv(path) if path.exists() else pd.DataFrame()


def run(datasets):
    RESULTS_DIR.mkdir(exist_ok=True)
    for name in datasets:
        cl, qu = _load(F_CLASSICAL), _load(F_QUANTUM)
        done = set(qu.loc[qu.dataset == name, "seed"]) if len(qu) else set()
        t0 = time.perf_counter()
        for seed in SEEDS:
            if seed in done:
                continue
            d = load_dataset(name, n_samples=N_SAMPLES, seed=seed)
            cl = pd.concat([cl, pd.DataFrame(classical_rows(d, seed))], ignore_index=True)
            qu = pd.concat([qu, pd.DataFrame(quantum_rows(d, seed))], ignore_index=True)
            cl.to_csv(F_CLASSICAL, index=False)      # save after every seed -> resumable
            qu.to_csv(F_QUANTUM, index=False)
            print(f"  {name} seed {seed} done ({time.perf_counter() - t0:.0f}s)", flush=True)
        print(f"{name}: finished", flush=True)


# ------------------------------------------------------------- summarising
def per_seed_table(cl, qu):
    """One row per (dataset, seed, method) with the test score of that method."""
    rows = []
    for (name, seed), c in cl.groupby(["dataset", "seed"]):
        q = qu[(qu.dataset == name) & (qu.seed == seed)]
        picks = {
            "Classical RBF (tuned)": c[c.kernel == "rbf"].iloc[0],
            "Classical best (CV-chosen)": c.loc[c.cv_accuracy.idxmax()],
            "QSVC default (ZZ r2 s1.0)": q[q.config == DEFAULT_CONFIG].iloc[0],
            "QSVC tuned, ZZ only (CV-chosen)": q[q["map"] == "ZZ"].loc[q[q["map"] == "ZZ"].cv_accuracy.idxmax()],
            "QSVC tuned, Z+ZZ (CV-chosen)": q.loc[q.cv_accuracy.idxmax()],
        }
        for method, r in picks.items():
            rows.append({"dataset": name, "seed": seed, "method": method,
                         "test_accuracy": r.test_accuracy, "test_f1": r.test_f1,
                         "chosen": r.get("config", r.get("kernel"))})
    return pd.DataFrame(rows)


METHODS = ["Classical RBF (tuned)", "Classical best (CV-chosen)", "QSVC default (ZZ r2 s1.0)",
           "QSVC tuned, ZZ only (CV-chosen)", "QSVC tuned, Z+ZZ (CV-chosen)"]


def summarise():
    cl, qu = _load(F_CLASSICAL), _load(F_QUANTUM)
    if cl.empty or qu.empty:
        raise SystemExit("No results yet. Run: python -m experiments.compare")
    ps = per_seed_table(cl, qu)
    datasets = [d for d in AVAILABLE if d in set(ps.dataset)]

    agg = ps.groupby(["dataset", "method"]).agg(
        n_seeds=("seed", "nunique"),
        acc_mean=("test_accuracy", "mean"), acc_std=("test_accuracy", "std"),
        f1_mean=("test_f1", "mean"), f1_std=("test_f1", "std")).reset_index()
    agg["accuracy"] = agg.apply(lambda r: f"{r.acc_mean:.3f} +/- {r.acc_std:.3f}", axis=1)
    agg["f1"] = agg.apply(lambda r: f"{r.f1_mean:.3f} +/- {r.f1_std:.3f}", axis=1)
    agg.to_csv(RESULTS_DIR / "comparison_summary.csv", index=False)

    print("\n=== Test accuracy, mean +/- std over seeds ===")
    table = agg.pivot(index="method", columns="dataset", values="accuracy").loc[METHODS, datasets]
    print(table.to_string())

    # paired Wilcoxon: tuned QSVC (Z+ZZ) and tuned QSVC (ZZ only) vs best classical
    tests = []
    for name in datasets:
        p = ps[ps.dataset == name].pivot(index="seed", columns="method", values="test_accuracy")
        for qm in ("QSVC tuned, ZZ only (CV-chosen)", "QSVC tuned, Z+ZZ (CV-chosen)"):
            diff = (p[qm] - p["Classical best (CV-chosen)"]).values
            try:
                pval = wilcoxon(diff).pvalue
            except ValueError:               # all differences are exactly zero
                pval = 1.0
            tests.append({"dataset": name, "quantum_model": qm, "vs": "Classical best (CV-chosen)",
                          "mean_diff": diff.mean(), "std_diff": diff.std(ddof=1),
                          "wins": int((diff > 0).sum()), "ties": int((diff == 0).sum()),
                          "losses": int((diff < 0).sum()), "wilcoxon_p": pval})
    tests = pd.DataFrame(tests)
    tests.to_csv(RESULTS_DIR / "comparison_tests.csv", index=False)
    print("\n=== Paired comparison vs best classical SVM (quantum minus classical) ===")
    print(tests.drop(columns="vs").round(3).to_string(index=False))

    chosen = (ps[ps.method.str.startswith("QSVC tuned, Z+ZZ")]
              .groupby(["dataset", "chosen"]).size().rename("times_chosen").reset_index())
    print("\n=== Quantum configuration picked by cross-validation (Z+ZZ search) ===")
    print(chosen.to_string(index=False))
    chosen.to_csv(RESULTS_DIR / "comparison_configs_chosen.csv", index=False)

    plot_bars(agg, datasets)
    plot_sensitivity(cl, qu, datasets)
    print("\nsaved figures/comparison_bars.png and figures/qsvc_sensitivity.png")


# ----------------------------------------------------------------- plotting
def plot_bars(agg, datasets):
    colors = ["#7f7f7f", "#1f77b4", "#ff9896", "#ff7f0e", "#d62728"]
    fig, ax = plt.subplots(figsize=(11, 5.4))
    w = 0.16
    for i, (m, c) in enumerate(zip(METHODS, colors)):
        sub = agg[agg.method == m].set_index("dataset").reindex(datasets)
        ax.bar(np.arange(len(datasets)) + (i - 2) * w, sub.acc_mean, w, yerr=sub.acc_std,
               capsize=2, color=c, label=m, edgecolor="k", linewidth=0.4)
    ax.set_xticks(range(len(datasets)))
    ax.set_xticklabels(datasets)
    ax.set_ylabel("test accuracy (mean +/- std over seeds)")
    ax.set_ylim(0.4, 1.05)
    ax.legend(fontsize=8, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.07), frameon=False)
    ax.set_title("Classical SVM vs QSVC (all models tuned by cross-validation)")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "comparison_bars.png", dpi=150)
    plt.close(fig)


def plot_sensitivity(cl, qu, datasets):
    """Test accuracy vs feature scale for each map/reps (a preview of Phase 7)."""
    fig, axes = plt.subplots(1, len(datasets), figsize=(4.2 * len(datasets), 3.8), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, name in zip(axes, datasets):
        q = qu[qu.dataset == name]
        for (kind, reps), g in q.groupby(["map", "reps"]):
            s = g.groupby("scale").test_accuracy.agg(["mean", "std"])
            ax.errorbar(s.index, s["mean"], yerr=s["std"], marker="o", capsize=2,
                        label=f"{kind} reps={reps}")
        rbf = cl[(cl.dataset == name) & (cl.kernel == "rbf")].test_accuracy.mean()
        ax.axhline(rbf, color="k", ls="--", lw=1, label="classical RBF")
        ax.set_xscale("log", base=2)
        ax.set_xticks([0.25, 0.5, 1.0])
        ax.set_xticklabels(["0.25", "0.5", "1.0"])
        ax.set_title(name)
        ax.set_xlabel("feature scale (x data in [0, pi])")
    axes[0].set_ylabel("test accuracy (mean over seeds)")
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "qsvc_sensitivity.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    p = argparse.ArgumentParser()
    p.add_argument("--datasets", nargs="+", default=list(AVAILABLE))
    p.add_argument("--summary-only", action="store_true")
    a = p.parse_args()
    if not a.summary_only:
        run(a.datasets)
    summarise()