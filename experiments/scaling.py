"""Phase 9: scaling study - how do cost and accuracy grow with qubits and data size?

  A. kernel time vs number of qubits        (statevector, Qiskit pair-by-pair, classical RBF)
  B. kernel time vs number of training samples (same three methods, 4 qubits)
  C. circuit depth / two-qubit gates vs qubits (linear vs full entanglement)
  D. accuracy vs number of qubits           (breast cancer reduced by PCA to n features)

Run from the project root:
    python -m experiments.scaling                 # everything
    python -m experiments.scaling --only time | accuracy | plots
    python -m experiments.scaling --quick         # smaller sizes, faster on slow laptops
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
from sklearn.metrics.pairwise import rbf_kernel

from classical.svm_baseline import tune_and_evaluate
from data.loader import load_dataset
from quantum.feature_maps import build_feature_map, circuit_stats
from quantum.kernels import statevector_kernel
from quantum.qsvc import fit_precomputed, metrics

RESULTS_DIR, FIG_DIR = Path("results"), Path("figures")
F_TIME, F_ACC, F_CIRC = (RESULTS_DIR / "scaling_time.csv", RESULTS_DIR / "scaling_accuracy.csv",
                         RESULTS_DIR / "scaling_circuits.csv")

SEED = 0


def timed(fn):
    t0 = time.perf_counter()
    fn()
    return time.perf_counter() - t0


def qiskit_kernel_time(fm, X):
    from qiskit_machine_learning.kernels import FidelityQuantumKernel
    k = FidelityQuantumKernel(feature_map=fm)
    return timed(lambda: k.evaluate(X))


# ------------------------------------------------------------- A, B, C: time
def run_time(quick=False):
    RESULTS_DIR.mkdir(exist_ok=True)
    rng = np.random.default_rng(SEED)
    rows = []

    # A. vs qubits (same number of points for every method)
    n_pts, sv_qubits, qk_qubits = (16, [2, 4, 6, 8, 10, 12, 14], [2, 4, 6, 8, 10]) if not quick \
        else (12, [2, 4, 6, 8, 10], [2, 4, 6, 8])
    for n in sv_qubits:
        X = rng.uniform(0, 1, (n_pts, n))
        fm = build_feature_map("ZZ", n, 1, "linear")
        rows.append({"study": "vs_qubits", "method": "statevector", "n_qubits": n, "n_train": n_pts,
                     "seconds": timed(lambda: statevector_kernel(fm, X)),
                     "circuit_runs": n_pts})
        rows.append({"study": "vs_qubits", "method": "classical RBF", "n_qubits": n, "n_train": n_pts,
                     "seconds": timed(lambda: rbf_kernel(X, gamma=1.0)), "circuit_runs": 0})
        if n in qk_qubits:
            rows.append({"study": "vs_qubits", "method": "Qiskit pair-by-pair", "n_qubits": n,
                         "n_train": n_pts, "seconds": qiskit_kernel_time(fm, X),
                         "circuit_runs": n_pts * (n_pts - 1) // 2})
        print(f"  time vs qubits: {n} qubits done", flush=True)

    # B. vs number of training samples (4 qubits)
    sv_sizes, qk_sizes = ([20, 40, 80, 160, 320, 640], [20, 40, 80]) if not quick \
        else ([20, 40, 80, 160], [20, 40])
    fm = build_feature_map("ZZ", 4, 1, "linear")
    for m in sv_sizes:
        X = rng.uniform(0, 1, (m, 4))
        rows.append({"study": "vs_samples", "method": "statevector", "n_qubits": 4, "n_train": m,
                     "seconds": timed(lambda: statevector_kernel(fm, X)), "circuit_runs": m})
        rows.append({"study": "vs_samples", "method": "classical RBF", "n_qubits": 4, "n_train": m,
                     "seconds": timed(lambda: rbf_kernel(X, gamma=1.0)), "circuit_runs": 0})
        if m in qk_sizes:
            rows.append({"study": "vs_samples", "method": "Qiskit pair-by-pair", "n_qubits": 4,
                         "n_train": m, "seconds": qiskit_kernel_time(fm, X),
                         "circuit_runs": m * (m - 1) // 2})
        print(f"  time vs samples: {m} done", flush=True)
    pd.DataFrame(rows).to_csv(F_TIME, index=False)

    # C. circuit size vs qubits
    crow = []
    for n in range(2, 13, 2):
        for ent in ("linear", "full"):
            s = circuit_stats(build_feature_map("ZZ", n, 1, ent))
            crow.append({"n_qubits": n, "entanglement": ent, "depth": s["depth"],
                         "two_qubit_gates": s["two_qubit_gates"]})
    pd.DataFrame(crow).to_csv(F_CIRC, index=False)


# ------------------------------------------------------------ D: accuracy
def run_accuracy(quick=False):
    RESULTS_DIR.mkdir(exist_ok=True)
    qubits = [2, 4, 6, 8, 10] if quick else [2, 4, 6, 8, 10, 12]
    seeds = [0, 1] if quick else [0, 1, 2]
    scales = [0.05, 0.1, 0.3, 1.0]
    rows = []
    for n in qubits:
        for seed in seeds:
            d = load_dataset("breast_cancer", n_samples=200, seed=seed, n_features=n)
            crow, _ = tune_and_evaluate(d, "rbf", seed)
            fm = build_feature_map("ZZ", n, 1, "linear")
            res = []
            for sc in scales:
                A = np.array([[0]])  # placeholder to keep names short
                from quantum.kernels import _states
                SA, SB = _states(fm, d.X_train * sc), _states(fm, d.X_test * sc)
                K, Kt = np.abs(SA @ SA.conj().T) ** 2, np.abs(SB @ SA.conj().T) ** 2
                C, cv, _, yp = fit_precomputed(K, Kt, d, seed)
                off = K[~np.eye(len(K), dtype=bool)]
                res.append((sc, cv, metrics(d.y_test, yp)["test_accuracy"], off.mean()))
            best = max(res, key=lambda r: r[1])                 # chosen by CV, not by test
            fixed = [r for r in res if r[0] == 1.0][0]
            rows.append({"n_qubits": n, "seed": seed, "classical_rbf": crow["test_accuracy"],
                         "qsvc_cv_tuned": best[2], "chosen_scale": best[0],
                         "offdiag_mean_chosen": best[3], "qsvc_scale_1.0": fixed[2]})
            print(f"  accuracy: {n} qubits seed {seed} done", flush=True)
    pd.DataFrame(rows).to_csv(F_ACC, index=False)


# ----------------------------------------------------------------- plots
def log_slope(x, y):
    return float(np.polyfit(np.log(x), np.log(y), 1)[0])


def run_plots():
    fig, axes = plt.subplots(2, 2, figsize=(11, 8.2))
    colors = {"statevector": "C0", "Qiskit pair-by-pair": "C3", "classical RBF": "k"}
    if F_TIME.exists():
        t = pd.read_csv(F_TIME)
        print("\n=== Kernel computation time ===")
        for ax, study, xcol, xlab in ((axes[0, 0], "vs_qubits", "n_qubits", "number of qubits"),
                                      (axes[0, 1], "vs_samples", "n_train", "number of training samples")):
            sub = t[t.study == study]
            for m, g in sub.groupby("method"):
                ax.semilogy(g[xcol], g.seconds, "o-", color=colors[m], label=m)
            ax.set_xlabel(xlab)
            ax.set_ylabel("kernel computation time (s)")
            ax.legend(fontsize=8)
            if study == "vs_samples":
                ax.set_xscale("log", base=2)
        axes[0, 0].set_title("A. time vs qubits (16 points)")
        axes[0, 1].set_title("B. time vs training samples (4 qubits)")
        q = t[(t.study == "vs_qubits") & (t.method == "Qiskit pair-by-pair") & (t.n_qubits >= 6)]
        s = t[(t.study == "vs_qubits") & (t.method == "statevector") & (t.n_qubits >= 8)]
        if len(q) > 1:
            print(f"  Qiskit pair-by-pair: time x{np.exp(np.polyfit(q.n_qubits, np.log(q.seconds), 1)[0]):.2f} per extra qubit")
        if len(s) > 1:
            print(f"  statevector:         time x{np.exp(np.polyfit(s.n_qubits, np.log(s.seconds), 1)[0]):.2f} per extra qubit")
        for m in ("Qiskit pair-by-pair", "statevector", "classical RBF"):
            g = t[(t.study == "vs_samples") & (t.method == m)]
            if len(g) > 1:
                print(f"  time ~ n_train^{log_slope(g.n_train, g.seconds):.2f}   ({m})")
        print(t[t.study == "vs_qubits"].pivot(index="n_qubits", columns="method", values="seconds").round(3).to_string())
    if F_CIRC.exists():
        c = pd.read_csv(F_CIRC)
        for ent, g in c.groupby("entanglement"):
            axes[1, 0].plot(g.n_qubits, g.two_qubit_gates, "o-", label=f"two-qubit gates, {ent}")
            axes[1, 0].plot(g.n_qubits, g.depth, "s--", label=f"depth, {ent}")
        axes[1, 0].set_title("C. ZZ feature map size (reps=1)")
        axes[1, 0].set_xlabel("number of qubits")
        axes[1, 0].legend(fontsize=8)
    if F_ACC.exists():
        a = pd.read_csv(F_ACC)
        m = a.groupby("n_qubits").agg(["mean", "std"])
        for col, lab, st in (("classical_rbf", "classical RBF (tuned)", "k--"),
                             ("qsvc_cv_tuned", "QSVC, scale tuned by CV", "o-"),
                             ("qsvc_scale_1.0", "QSVC, fixed scale 1.0", "s-")):
            axes[1, 1].errorbar(m.index, m[(col, "mean")], yerr=m[(col, "std")], fmt=st, capsize=2, label=lab)
        axes[1, 1].set_title("D. breast cancer: accuracy vs qubits (PCA features)")
        axes[1, 1].set_xlabel("number of qubits = PCA features")
        axes[1, 1].set_ylabel("test accuracy")
        axes[1, 1].legend(fontsize=8)
        print("\n=== Accuracy vs qubits, breast cancer (mean over seeds) ===")
        print(a.groupby("n_qubits")[["classical_rbf", "qsvc_cv_tuned", "qsvc_scale_1.0",
                                      "offdiag_mean_chosen"]].mean().round(3).to_string())
        print("  scale chosen by CV:", a.groupby("n_qubits").chosen_scale.agg(lambda v: sorted(set(v))).to_dict())
    fig.tight_layout()
    fig.savefig(FIG_DIR / "scaling_study.png", dpi=150)
    plt.close(fig)
    print("\nsaved figures/scaling_study.png")


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    FIG_DIR.mkdir(exist_ok=True)
    p = argparse.ArgumentParser()
    p.add_argument("--only", choices=["time", "accuracy", "plots"])
    p.add_argument("--quick", action="store_true")
    a = p.parse_args()
    steps = [a.only] if a.only else ["time", "accuracy", "plots"]
    if "time" in steps:
        run_time(a.quick)
    if "accuracy" in steps:
        run_accuracy(a.quick)
    if "plots" in steps:
        run_plots()
