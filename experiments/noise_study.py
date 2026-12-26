"""Phase 8: noise study - what happens to QSVC on imperfect quantum hardware?

Part A  SHOT NOISE (finite measurements).
    A kernel value is estimated as  (#times the all-zero string is measured) / shots,
    which is exactly Binomial(shots, K_exact) / shots.  We simulate that directly
    (fast) for many shot counts, and look at accuracy and whether K stays a valid
    (positive semi-definite) kernel.  Mitigation tried: project K onto the PSD cone.

Part B  GATE + READOUT NOISE (Aer noise model).
    Depolarizing error on 1- and 2-qubit gates plus readout error, run through
    Qiskit's FidelityQuantumKernel with an Aer sampler. Slow, so small datasets.

Run from the project root:
    python -m experiments.noise_study                  # A, B, plots
    python -m experiments.noise_study --only shots
    python -m experiments.noise_study --only gates [--quick]
    python -m experiments.noise_study --only plots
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
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.svm import SVC

from classical.svm_baseline import C_GRID
from data.loader import load_dataset
from quantum.feature_maps import build_feature_map
from quantum.kernels import statevector_kernel

RESULTS_DIR, FIG_DIR = Path("results"), Path("figures")
F_SHOTS, F_GATES = RESULTS_DIR / "noise_shots.csv", RESULTS_DIR / "noise_gates.csv"

# the quantum model under test: ZZ map, 1 repetition, feature scale 0.3
# (a configuration that works well without noise, see Phase 7)
KIND, REPS, SCALE = "ZZ", 1, 0.3

SHOT_DATASETS = ["moons", "breast_cancer"]
SHOT_LEVELS = [16, 64, 256, 1024, 4096, 16384, None]        # None = exact (infinite shots)
SHOT_SEEDS = [0, 1, 2, 3, 4]
GATE_LEVELS = [0.0, 0.005, 0.01, 0.02, 0.05, 0.1]           # 2-qubit depolarizing prob.
GATE_SEEDS = [0, 1, 2]
GATE_SHOTS, GATE_N_SAMPLES = 4096, 60


# ------------------------------------------------------------------ helpers
def eig_stats(K):
    ev = np.linalg.eigvalsh((K + K.T) / 2)
    return float(ev.min()), int((ev < -1e-9).sum())


def project_psd(K):
    """Closest PSD matrix: clip negative eigenvalues to zero (Qiskit's enforce_psd does this)."""
    ev, V = np.linalg.eigh((K + K.T) / 2)
    return (V * np.clip(ev, 0, None)) @ V.T


def fit_eval(K_train, K_test, d, seed):
    """Tune C by 5-fold CV on the (noisy) training kernel, return test accuracy."""
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    gs = GridSearchCV(SVC(kernel="precomputed", max_iter=100_000), {"C": C_GRID},
                      cv=cv, scoring="accuracy").fit(K_train, d.y_train)
    return float((gs.best_estimator_.predict(K_test) == d.y_test).mean())


def offdiag(K):
    return K[~np.eye(len(K), dtype=bool)]


# -------------------------------------------------------- Part A: shot noise
def noisy_from_shots(K, shots, rng, symmetric):
    """Estimate each kernel value from `shots` measurements (binomial sampling)."""
    if shots is None:
        return K.copy()
    P = rng.binomial(shots, np.clip(K, 0, 1)) / shots
    if symmetric:
        P = np.triu(P, 1)
        P = P + P.T + np.eye(len(K))        # symmetric, diagonal exactly 1
    return P


def run_shots():
    RESULTS_DIR.mkdir(exist_ok=True)
    rows = []
    for name in SHOT_DATASETS:
        for seed in SHOT_SEEDS:
            d = load_dataset(name, n_samples=200, seed=seed)
            fm = build_feature_map(KIND, d.n_features, REPS, "linear")
            Xtr, Xte = d.X_train * SCALE, d.X_test * SCALE
            K_ex = statevector_kernel(fm, Xtr)
            Kt_ex = statevector_kernel(fm, Xte, Xtr)
            for shots in SHOT_LEVELS:
                rng = np.random.default_rng(1000 * seed + (shots or 0))
                K = noisy_from_shots(K_ex, shots, rng, symmetric=True)
                Kt = noisy_from_shots(Kt_ex, shots, rng, symmetric=False)
                min_eig, n_neg = eig_stats(K)
                rows.append({
                    "dataset": name, "seed": seed, "shots": shots if shots else 10**9,
                    "acc_raw": fit_eval(K, Kt, d, seed),
                    "acc_psd_projected": fit_eval(project_psd(K), Kt, d, seed),
                    "rmse": float(np.sqrt(np.mean((offdiag(K) - offdiag(K_ex)) ** 2))),
                    "min_eigenvalue": min_eig, "n_negative_eigs": n_neg})
        print(f"  shot-noise study: {name} done", flush=True)
    pd.DataFrame(rows).to_csv(F_SHOTS, index=False)


# ----------------------------------------------- Part B: gate + readout noise
def build_noisy_kernel(fm, p2, shots, seed):
    from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
    from qiskit_aer import AerSimulator
    from qiskit_aer.noise import NoiseModel, ReadoutError, depolarizing_error
    from qiskit_aer.primitives import SamplerV2
    from qiskit_machine_learning.kernels import FidelityQuantumKernel
    from qiskit_machine_learning.state_fidelities import ComputeUncompute

    nm = NoiseModel()
    if p2 > 0:
        nm.add_all_qubit_quantum_error(depolarizing_error(p2 / 10, 1), ["sx", "x", "rz", "h", "p", "ry"])
        nm.add_all_qubit_quantum_error(depolarizing_error(p2, 2), ["cx"])
        nm.add_all_qubit_readout_error(ReadoutError([[1 - p2, p2], [p2, 1 - p2]]))
    backend = AerSimulator(noise_model=nm)
    pm = generate_preset_pass_manager(optimization_level=1, backend=backend)
    sampler = SamplerV2(default_shots=shots, seed=seed, options=dict(backend_options=dict(noise_model=nm)))
    return FidelityQuantumKernel(feature_map=fm, fidelity=ComputeUncompute(sampler, pass_manager=pm),
                                 enforce_psd=False)       # keep the raw noisy kernel


def run_gates(quick=False):
    RESULTS_DIR.mkdir(exist_ok=True)
    levels = [0.0, 0.01, 0.05] if quick else GATE_LEVELS
    seeds = GATE_SEEDS[:2] if quick else GATE_SEEDS
    old = pd.read_csv(F_GATES) if F_GATES.exists() else pd.DataFrame()
    done = {(r.seed, r.p2) for r in old.itertuples()} if len(old) else set()
    rows, t0 = [], time.perf_counter()
    for seed in seeds:
        d = load_dataset("moons", n_samples=GATE_N_SAMPLES, seed=seed)
        fm = build_feature_map(KIND, d.n_features, REPS, "linear")
        Xtr, Xte = d.X_train * SCALE, d.X_test * SCALE
        K_ex, Kt_ex = statevector_kernel(fm, Xtr), statevector_kernel(fm, Xte, Xtr)
        acc_exact = fit_eval(K_ex, Kt_ex, d, seed)
        for p2 in levels:
            if (seed, p2) in done:
                continue
            kern = build_noisy_kernel(fm, p2, GATE_SHOTS, seed)
            K, Kt = kern.evaluate(Xtr), kern.evaluate(Xte, Xtr)
            slope, intercept = np.polyfit(offdiag(K_ex), offdiag(K), 1)
            min_eig, n_neg = eig_stats(K)
            rows.append({"seed": seed, "p2": p2, "acc_noisy": fit_eval(K, Kt, d, seed),
                         "acc_noisy_psd": fit_eval(project_psd(K), Kt, d, seed),
                         "acc_exact": acc_exact, "offdiag_mean": offdiag(K).mean(),
                         "offdiag_mean_exact": offdiag(K_ex).mean(),
                         "slope": slope, "intercept": intercept,
                         "min_eigenvalue": min_eig, "n_negative_eigs": n_neg})
            pd.concat([old, pd.DataFrame(rows)], ignore_index=True).to_csv(F_GATES, index=False)
            print(f"  gate noise: seed {seed} p2={p2} done ({time.perf_counter() - t0:.0f}s)", flush=True)


# --------------------------------------------------------------- plotting
def run_plots():
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    if F_SHOTS.exists():
        s = pd.read_csv(F_SHOTS)
        finite = s[s.shots < 10**9]
        for name, g in finite.groupby("dataset"):
            for col, ls in (("acc_raw", "-"), ("acc_psd_projected", "--")):
                m = g.groupby("shots")[col].agg(["mean", "std"])
                axes[0, 0].errorbar(m.index, m["mean"], yerr=m["std"], ls=ls, marker="o", capsize=2,
                                    label=f"{name} ({'raw' if col == 'acc_raw' else 'PSD-projected'})")
            ex = s[(s.dataset == name) & (s.shots == 10**9)].acc_raw.mean()
            axes[0, 0].axhline(ex, color="gray", ls=":", lw=1)
            m = g.groupby("shots").min_eigenvalue.mean()
            axes[0, 1].plot(m.index, m.values, "o-", label=name)
        axes[0, 0].set_xscale("log")
        axes[0, 0].set_title("A. finite shots: accuracy (dotted = exact kernel)")
        axes[0, 0].set_xlabel("shots per kernel entry")
        axes[0, 0].set_ylabel("test accuracy")
        axes[0, 0].legend(fontsize=7)
        axes[0, 1].set_xscale("log")
        axes[0, 1].axhline(0, color="k", lw=0.8)
        axes[0, 1].set_title("A. smallest eigenvalue of K (< 0 means not a valid kernel)")
        axes[0, 1].set_xlabel("shots per kernel entry")
        axes[0, 1].legend(fontsize=8)
    if F_GATES.exists():
        g = pd.read_csv(F_GATES)
        for col, lab in (("acc_noisy", "raw noisy kernel"), ("acc_noisy_psd", "PSD-projected")):
            m = g.groupby("p2")[col].agg(["mean", "std"])
            axes[1, 0].errorbar(m.index, m["mean"], yerr=m["std"], marker="o", capsize=2, label=lab)
        axes[1, 0].axhline(g.acc_exact.mean(), color="gray", ls=":", label="exact kernel")
        axes[1, 0].set_title("B. gate + readout noise: accuracy (moons, 2 qubits)")
        axes[1, 0].set_xlabel("two-qubit depolarizing probability")
        axes[1, 0].set_ylabel("test accuracy")
        axes[1, 0].legend(fontsize=8)
        m = g.groupby("p2").offdiag_mean.mean()
        axes[1, 1].plot(m.index, m.values, "o-", label="noisy kernel")
        axes[1, 1].axhline(g.offdiag_mean_exact.mean(), color="gray", ls=":", label="exact kernel")
        axes[1, 1].axhline(0.25, color="r", ls="--", lw=1, label="fully mixed floor 2^-n")
        axes[1, 1].set_title("B. mean off-diagonal kernel value")
        axes[1, 1].set_xlabel("two-qubit depolarizing probability")
        axes[1, 1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "noise_study.png", dpi=150)
    plt.close(fig)

    if F_SHOTS.exists():
        s = pd.read_csv(F_SHOTS)
        t = s.groupby(["dataset", "shots"]).agg(acc_raw=("acc_raw", "mean"),
                                                acc_psd=("acc_psd_projected", "mean"),
                                                rmse=("rmse", "mean"),
                                                min_eig=("min_eigenvalue", "mean"),
                                                runs_not_PSD=("n_negative_eigs", lambda v: (v > 0).mean()))
        print("\n=== A. Shot noise (mean over seeds; shots=1e9 means exact) ===")
        print(t.round(4).to_string())
    if F_GATES.exists():
        g = pd.read_csv(F_GATES)
        t = g.groupby("p2").agg(acc_exact=("acc_exact", "mean"), acc_noisy=("acc_noisy", "mean"),
                                acc_psd=("acc_noisy_psd", "mean"), slope=("slope", "mean"),
                                intercept=("intercept", "mean"), min_eig=("min_eigenvalue", "mean"))
        print("\n=== B. Gate + readout noise, moons, 2 qubits (mean over seeds) ===")
        print(t.round(3).to_string())
    print("\nsaved figures/noise_study.png")


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    FIG_DIR.mkdir(exist_ok=True)
    p = argparse.ArgumentParser()
    p.add_argument("--only", choices=["shots", "gates", "plots"])
    p.add_argument("--quick", action="store_true", help="fewer noise levels/seeds for part B")
    a = p.parse_args()
    steps = [a.only] if a.only else ["shots", "gates", "plots"]
    if "shots" in steps:
        run_shots()
    if "gates" in steps:
        run_gates(a.quick)
    if "plots" in steps:
        run_plots()
