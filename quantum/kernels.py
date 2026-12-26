"""Phase 4: quantum kernel matrices.

    K(x, x') = |<phi(x)|phi(x')>|^2        (fidelity quantum kernel)

We compute
    K_train : (n_train x n_train)   kernel between all training points
    K_test  : (n_test  x n_train)   kernel between test points and training points
(the SVM needs exactly these two matrices), verify they are valid kernels,
cache them to disk, and plot heatmaps sorted by class.

Run from the project root:
    python -m quantum.kernels                 # all datasets
    python -m quantum.kernels moons circles   # chosen datasets
"""
from __future__ import annotations

import sys
import time
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from qiskit.quantum_info import Statevector
from qiskit_machine_learning.kernels import FidelityQuantumKernel

from data.loader import AVAILABLE, load_dataset
from quantum.feature_maps import build_feature_map

CACHE_DIR = Path("cache")
FIG_DIR = Path("figures/kernels")
RESULTS_DIR = Path("results")


def cache_key(dataset, kind, reps, entanglement, seed, n_samples, paulis=None):
    p = "" if paulis is None else "_" + "".join(paulis)
    return f"{dataset}_{kind}{p}_r{reps}_{entanglement}_s{seed}_n{n_samples}"


def _states(fm, X):
    """Quantum state vector |phi(x)> for every row x of X (one circuit run per point)."""
    return np.array([Statevector(fm.assign_parameters(dict(zip(fm.parameters, x)))).data
                     for x in X])


def statevector_kernel(fm, XA, XB=None):
    """Exact noiseless kernel  K[i, j] = |<phi(a_i)|phi(b_j)>|^2.

    Needs only n+m circuit runs instead of n*m, so it is ~100x faster than
    FidelityQuantumKernel, and gives identical values (difference ~1e-11).
    """
    A = _states(fm, XA)
    B = A if XB is None else _states(fm, XB)
    return np.abs(A @ B.conj().T) ** 2


def compute_kernels(d, kind="ZZ", reps=2, entanglement="linear", paulis=None,
                    n_samples=200, use_cache=True, method="statevector"):
    """Return (K_train, K_test, seconds). Loads from cache if available.

    method: 'statevector' (fast, exact, noiseless)  or
            'qiskit'      (FidelityQuantumKernel; needed later for shot noise / noise models)
    """
    key = cache_key(d.name, kind, reps, entanglement, d.seed, n_samples, paulis)
    f_train, f_test = CACHE_DIR / f"{key}_train.npy", CACHE_DIR / f"{key}_test.npy"
    if use_cache and f_train.exists() and f_test.exists():
        return np.load(f_train), np.load(f_test), 0.0

    fm = build_feature_map(kind, d.n_features, reps, entanglement, paulis)
    t0 = time.perf_counter()
    if method == "statevector":
        K_train = statevector_kernel(fm, d.X_train)                 # n_train x n_train
        K_test = statevector_kernel(fm, d.X_test, d.X_train)        # n_test  x n_train
    else:
        kernel = FidelityQuantumKernel(feature_map=fm)
        K_train = kernel.evaluate(d.X_train)
        K_test = kernel.evaluate(d.X_test, d.X_train)
    seconds = time.perf_counter() - t0

    CACHE_DIR.mkdir(exist_ok=True)
    np.save(f_train, K_train)
    np.save(f_test, K_test)
    return K_train, K_test, seconds


def verify_kernel(K, tol=1e-8):
    """Check that K is a valid kernel matrix (what an SVM requires)."""
    eig = np.linalg.eigvalsh((K + K.T) / 2)
    return {
        "symmetric": bool(np.allclose(K, K.T, atol=tol)),
        "diag_is_1": bool(np.allclose(np.diag(K), 1.0, atol=tol)),
        "min_eigenvalue": float(eig.min()),
        "positive_semidefinite": bool(eig.min() > -tol),
        "values_in_[0,1]": bool(K.min() > -tol and K.max() < 1 + tol),
        "offdiag_mean": float(K[~np.eye(len(K), dtype=bool)].mean()),
        "offdiag_std": float(K[~np.eye(len(K), dtype=bool)].std()),
    }


def plot_heatmap(K, y, title, path):
    """Heatmap with samples sorted by class so block structure is visible."""
    order = np.argsort(y, kind="stable")
    Ks = K[np.ix_(order, order)]
    n0 = int((y == 0).sum())
    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    im = ax.imshow(Ks, cmap="viridis", vmin=0, vmax=1)
    ax.axhline(n0 - 0.5, color="w", lw=1)
    ax.axvline(n0 - 0.5, color="w", lw=1)
    ax.set_title(title, fontsize=10)
    ax.set_xlabel("training sample (sorted by class)")
    ax.set_ylabel("training sample (sorted by class)")
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def main(datasets, n_samples=200, seed=42, kind="ZZ", reps=2, entanglement="linear"):
    warnings.filterwarnings("ignore")
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(exist_ok=True)
    out = RESULTS_DIR / "kernel_verification.csv"
    old = pd.read_csv(out) if out.exists() else pd.DataFrame()
    rows = []
    for name in datasets:
        d = load_dataset(name, n_samples=n_samples, seed=seed)
        K_train, K_test, secs = compute_kernels(d, kind, reps, entanglement,
                                                n_samples=n_samples)
        v = verify_kernel(K_train)
        if secs == 0.0 and len(old) and (old.dataset == name).any():
            secs = float(old.loc[old.dataset == name, "seconds"].iloc[0])  # cached: keep real time
        rows.append({"dataset": name, "map": f"{kind} r{reps} {entanglement}",
                     "n_train": len(d.y_train), "seconds": round(secs, 1), **v})
        plot_heatmap(K_train, d.y_train, f"{name}: {kind} map, reps={reps}, {entanglement}",
                     FIG_DIR / f"kernel_{name}.png")
        print(f"{name:14s} K_train {K_train.shape}  K_test {K_test.shape}  "
              f"time {secs:5.1f}s | sym={v['symmetric']} diag1={v['diag_is_1']} "
              f"PSD={v['positive_semidefinite']} (min eig {v['min_eigenvalue']:.2e})", flush=True)

    new = pd.DataFrame(rows)
    if len(old):
        new = pd.concat([old[~old.dataset.isin(new.dataset)], new])
    new.to_csv(out, index=False)


if __name__ == "__main__":
    main(sys.argv[1:] or list(AVAILABLE))