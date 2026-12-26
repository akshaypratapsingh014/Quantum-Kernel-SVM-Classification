"""Phase 7: kernel analysis - WHY do the quantum kernels behave as they do?

Four analyses
  1. scale sweep        accuracy / alignment / spectrum vs feature scale (bandwidth)
  2. kernel-target alignment (KTA)   how well does a kernel match the labels?
  3. eigenvalue spectrum             how "smooth" (low rank) or "identity-like" is K?
  4. exponential concentration       what happens to kernel values as qubits grow?

Run from the project root (all steps; the sweep is resumable):
    python -m experiments.kernel_analysis
    python -m experiments.kernel_analysis --only sweep --datasets moons
    python -m experiments.kernel_analysis --only spectrum | concentration | plots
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
from scipy.stats import spearmanr
from sklearn.metrics.pairwise import rbf_kernel

from data.loader import AVAILABLE, load_dataset
from quantum.feature_maps import build_feature_map
from quantum.kernels import _states
from quantum.qsvc import fit_precomputed, metrics

SEEDS = [0, 1, 2, 3, 4]
SCALES = [0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0]
CONFIGS = [("Z", 1), ("ZZ", 1), ("ZZ", 2)]
GAMMAS = [0.01, 0.1, 1, 10]
N_SAMPLES = 200

RESULTS_DIR, FIG_DIR = Path("results"), Path("figures")
F_SWEEP = RESULTS_DIR / "kernel_sweep.csv"
F_RBF = RESULTS_DIR / "kernel_sweep_rbf.csv"
F_CONC = RESULTS_DIR / "kernel_concentration.csv"


# ------------------------------------------------------------ kernel metrics
def centered_alignment(K, y):
    """Centered kernel-target alignment (Cortes et al. 2012), in [-1, 1].
    1 = the kernel perfectly separates the classes, ~0 = unrelated to labels."""
    n = len(y)
    H = np.eye(n) - np.ones((n, n)) / n
    Y = np.where(y == 1, 1.0, -1.0)[:, None]
    Kc, Yc = H @ K @ H, H @ (Y @ Y.T) @ H
    return float((Kc * Yc).sum() / (np.linalg.norm(Kc) * np.linalg.norm(Yc)))


def effective_rank(K):
    """Participation ratio (sum eig)^2 / sum eig^2.  ~1 for a very smooth kernel,
    ~n for an identity-like kernel (every point only similar to itself)."""
    ev = np.clip(np.linalg.eigvalsh(K), 0, None)
    return float(ev.sum() ** 2 / (ev ** 2).sum())


def offdiag(K):
    return K[~np.eye(len(K), dtype=bool)]


def quantum_kernels(kind, reps, n_qubits, XA, XB=None, entanglement="linear"):
    fm = build_feature_map(kind, n_qubits, reps, entanglement)
    A = _states(fm, XA)
    B = A if XB is None else _states(fm, XB)
    return np.abs(A @ B.conj().T) ** 2


# ------------------------------------------------------------------- 1. sweep
def run_sweep(datasets):
    RESULTS_DIR.mkdir(exist_ok=True)
    for name in datasets:
        old = pd.read_csv(F_SWEEP) if F_SWEEP.exists() else pd.DataFrame()
        old_rbf = pd.read_csv(F_RBF) if F_RBF.exists() else pd.DataFrame()
        done = set(old.loc[old.dataset == name, "seed"]) if len(old) else set()
        rows, rbf_rows, t0 = [], [], time.perf_counter()
        for seed in SEEDS:
            if seed in done:
                continue
            d = load_dataset(name, n_samples=N_SAMPLES, seed=seed)
            # classical reference: RBF with the best-aligned gamma (training data only)
            ras = [(centered_alignment(rbf_kernel(d.X_train, gamma=g), d.y_train), g) for g in GAMMAS]
            best_a, best_g = max(ras)
            rbf_rows.append({"dataset": name, "seed": seed, "rbf_kta": best_a, "rbf_gamma": best_g,
                             "rbf_eff_rank": effective_rank(rbf_kernel(d.X_train, gamma=best_g))})
            for kind, reps in CONFIGS:
                for scale in SCALES:
                    Xtr, Xte = d.X_train * scale, d.X_test * scale
                    K_train = quantum_kernels(kind, reps, d.n_features, Xtr)
                    K_test = quantum_kernels(kind, reps, d.n_features, Xte, Xtr)
                    C, cv, _, y_pred = fit_precomputed(K_train, K_test, d, seed)
                    off = offdiag(K_train)
                    rows.append({"dataset": name, "seed": seed, "map": kind, "reps": reps,
                                 "scale": scale, "kta": centered_alignment(K_train, d.y_train),
                                 "eff_rank_frac": effective_rank(K_train) / len(K_train),
                                 "offdiag_mean": off.mean(), "offdiag_std": off.std(),
                                 "best_C": C, "cv_accuracy": cv,
                                 "test_accuracy": metrics(d.y_test, y_pred)["test_accuracy"]})
            pd.concat([old, pd.DataFrame(rows)], ignore_index=True).to_csv(F_SWEEP, index=False)
            pd.concat([old_rbf, pd.DataFrame(rbf_rows)], ignore_index=True).to_csv(F_RBF, index=False)
            print(f"  {name} seed {seed} done ({time.perf_counter() - t0:.0f}s)", flush=True)
        print(f"{name}: sweep finished", flush=True)


# -------------------------------------------------------------- 3. spectrum
def run_spectrum():
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for ax, name in zip(axes, ["moons", "breast_cancer"]):
        d = load_dataset(name, n_samples=N_SAMPLES, seed=0)
        for scale in (1.0, 0.5, 0.25, 0.1):
            K = quantum_kernels("ZZ", 2, d.n_features, d.X_train * scale)
            ev = np.sort(np.clip(np.linalg.eigvalsh(K), 1e-16, None))[::-1]
            ax.semilogy(ev / ev[0], label=f"ZZ r2, scale {scale}")
        g = max((centered_alignment(rbf_kernel(d.X_train, gamma=g), d.y_train), g) for g in GAMMAS)[1]
        ev = np.sort(np.clip(np.linalg.eigvalsh(rbf_kernel(d.X_train, gamma=g)), 1e-16, None))[::-1]
        ax.semilogy(ev / ev[0], "k--", label=f"classical RBF (gamma={g})")
        ax.set_title(f"{name}: eigenvalue spectrum of the kernel matrix")
        ax.set_xlabel("eigenvalue index")
        ax.set_ylim(1e-8, 2)
    axes[0].set_ylabel("eigenvalue / largest eigenvalue")
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "analysis_spectrum.png", dpi=150)
    plt.close(fig)
    print("saved figures/analysis_spectrum.png")


# ------------------------------------------------------- 4. concentration
def run_concentration(n_points=80, qubits=(2, 4, 6, 8, 10, 12), seed=0):
    rng = np.random.default_rng(seed)
    settings = [("ZZ", 2, 1.0), ("ZZ", 2, 0.25), ("ZZ", 2, 0.1), ("Z", 1, 1.0)]
    rows = []
    for n in qubits:
        X = rng.uniform(0, np.pi, size=(n_points, n))     # random data, n features
        for kind, reps, scale in settings:
            t0 = time.perf_counter()
            off = offdiag(quantum_kernels(kind, reps, n, X * scale))
            rows.append({"n_qubits": n, "map": kind, "reps": reps, "scale": scale,
                         "offdiag_mean": off.mean(), "offdiag_std": off.std(),
                         "offdiag_var": off.var()})
            print(f"  qubits={n:2d} {kind} r{reps} s{scale}: mean={off.mean():.2e} "
                  f"std={off.std():.2e} ({time.perf_counter() - t0:.1f}s)", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(F_CONC, index=False)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for kind, reps, scale in settings:
        g = df[(df["map"] == kind) & (df.reps == reps) & (df.scale == scale)]
        lab = f"{kind} r{reps}, scale {scale}"
        axes[0].semilogy(g.n_qubits, g.offdiag_mean, "o-", label=lab)
        axes[1].semilogy(g.n_qubits, g.offdiag_var, "o-", label=lab)
    axes[0].semilogy(qubits, [2.0 ** -n for n in qubits], "k--", label=r"$2^{-n}$ (fully random state)")
    axes[0].set_title("mean of off-diagonal kernel values")
    axes[1].set_title("variance of off-diagonal kernel values")
    for ax in axes:
        ax.set_xlabel("number of qubits (= features)")
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "analysis_concentration.png", dpi=150)
    plt.close(fig)
    print("saved figures/analysis_concentration.png")


# ---------------------------------------------------------------- plotting
def run_plots():
    sw, rbf = pd.read_csv(F_SWEEP), pd.read_csv(F_RBF)
    datasets = [d for d in AVAILABLE if d in set(sw.dataset)]
    cmp_f = RESULTS_DIR / "comparison_classical.csv"
    cmp = pd.read_csv(cmp_f) if cmp_f.exists() else None
    if cmp is not None:
        cmp = cmp[cmp.seed.isin(SEEDS)]      # same seeds as the sweep -> fair reference

    # (a) accuracy vs scale
    fig, axes = plt.subplots(1, len(datasets), figsize=(4.2 * len(datasets), 3.8), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, name in zip(axes, datasets):
        for (kind, reps), g in sw[sw.dataset == name].groupby(["map", "reps"]):
            s = g.groupby("scale").test_accuracy.agg(["mean", "std"])
            ax.errorbar(s.index, s["mean"], yerr=s["std"], marker="o", capsize=2, label=f"{kind} reps={reps}")
        if cmp is not None:
            ax.axhline(cmp[(cmp.dataset == name) & (cmp.kernel == "rbf")].test_accuracy.mean(),
                       color="k", ls="--", lw=1, label="classical RBF")
        ax.set_xscale("log")
        ax.set_title(name)
        ax.set_xlabel("feature scale (log)")
    axes[0].set_ylabel("test accuracy (mean +/- std, 5 seeds)")
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "analysis_scale_sweep.png", dpi=150)
    plt.close(fig)

    # (b) alignment vs accuracy, and effective rank vs scale
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    rhos = {}
    for name in datasets:
        g = sw[sw.dataset == name]
        axes[0].scatter(g.kta, g.test_accuracy, s=14, alpha=0.6, label=name)
        rhos[name] = spearmanr(g.kta, g.test_accuracy)[0]
    axes[0].set_xlabel("centered kernel-target alignment (training data)")
    axes[0].set_ylabel("test accuracy")
    axes[0].set_title("alignment vs accuracy (every point = one kernel)")
    axes[0].legend(fontsize=8)
    for (kind, reps), g in sw.groupby(["map", "reps"]):
        s = g.groupby("scale").eff_rank_frac.mean()
        axes[1].semilogy(s.index, s.values, "o-", label=f"{kind} reps={reps}")
    axes[1].set_xscale("log")
    axes[1].set_xlabel("feature scale (log)")
    axes[1].set_ylabel("effective rank / n  (1 = identity-like)")
    axes[1].set_title("kernel 'identity-ness' vs feature scale")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "analysis_alignment.png", dpi=150)
    plt.close(fig)

    # ------------- printed tables
    print("\n=== Test accuracy vs feature scale (mean over 5 seeds) ===")
    for name in datasets:
        t = sw[sw.dataset == name].pivot_table(index=["map", "reps"], columns="scale",
                                               values="test_accuracy", aggfunc="mean")
        print(f"\n{name}  (classical RBF reference: "
              f"{cmp[(cmp.dataset == name) & (cmp.kernel == 'rbf')].test_accuracy.mean():.3f})"
              if cmp is not None else f"\n{name}")
        print(t.round(3).to_string())

    print("\n=== Spearman correlation between alignment and test accuracy ===")
    for name, r in rhos.items():
        print(f"  {name:14s} rho = {r:+.2f}")

    print("\n=== Kernel-target alignment: best quantum config vs best classical RBF ===")
    for name in datasets:
        q = sw[sw.dataset == name].groupby(["map", "reps", "scale"]).kta.mean()
        print(f"  {name:14s} quantum best {q.max():.3f} at {q.idxmax()} | "
              f"RBF {rbf[rbf.dataset == name].rbf_kta.mean():.3f}")
    print("\nsaved figures/analysis_scale_sweep.png and figures/analysis_alignment.png")


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    FIG_DIR.mkdir(exist_ok=True)
    p = argparse.ArgumentParser()
    p.add_argument("--only", choices=["sweep", "spectrum", "concentration", "plots"])
    p.add_argument("--datasets", nargs="+", default=list(AVAILABLE))
    a = p.parse_args()
    steps = [a.only] if a.only else ["sweep", "spectrum", "concentration", "plots"]
    if "sweep" in steps:
        run_sweep(a.datasets)
    if "spectrum" in steps:
        run_spectrum()
    if "concentration" in steps:
        run_concentration()
    if "plots" in steps:
        run_plots()
