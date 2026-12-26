"""Phase 5: Quantum Support Vector Classification (QSVC).

Two implementations of the same model:

  A) sklearn  SVC(kernel='precomputed') on the quantum kernel matrices
     -> fast, lets us tune C with cross-validation using the cached kernels.
  B) qiskit-machine-learning  QSVC(quantum_kernel=...)
     -> the "official" class, recomputes the kernel itself (slower).
     Used to verify that it agrees with A.

A QSVC is just an SVM whose kernel matrix was computed on a quantum circuit.

Run from the project root:
    python -m quantum.qsvc                         # A on all datasets, B on moons+iris
    python -m quantum.qsvc --verify iris           # choose datasets verified with B
    python -m quantum.qsvc --verify none           # skip B
"""
from __future__ import annotations

import argparse
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.svm import SVC

from classical.svm_baseline import C_GRID  # same C grid as the classical baseline
from data.loader import AVAILABLE, load_dataset
from quantum.feature_maps import build_feature_map
from quantum.kernels import compute_kernels

RESULTS_DIR = Path("results")


def metrics(y_true, y_pred):
    return {
        "test_accuracy": accuracy_score(y_true, y_pred),
        "test_f1": f1_score(y_true, y_pred),
        "test_precision": precision_score(y_true, y_pred),
        "test_recall": recall_score(y_true, y_pred),
    }


def fit_precomputed(K_train, K_test, d, seed):
    """Implementation A: tune C by 5-fold CV, evaluate once on the test set."""
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    gs = GridSearchCV(SVC(kernel="precomputed"), {"C": C_GRID}, cv=cv, scoring="accuracy")
    gs.fit(K_train, d.y_train)
    best_C = gs.best_params_["C"]

    model = SVC(kernel="precomputed", C=best_C)
    t0 = time.perf_counter()
    model.fit(K_train, d.y_train)
    fit_time = time.perf_counter() - t0
    y_pred = model.predict(K_test)          # K_test has shape (n_test, n_train)
    return best_C, gs.best_score_, fit_time, y_pred


def verify_with_qiskit_qsvc(d, kind, reps, entanglement, C, y_pred_A):
    """Implementation B: Qiskit's QSVC with the same C; compare with A."""
    from qiskit_machine_learning.algorithms import QSVC
    from qiskit_machine_learning.kernels import FidelityQuantumKernel

    fm = build_feature_map(kind, d.n_features, reps, entanglement)
    qsvc = QSVC(quantum_kernel=FidelityQuantumKernel(feature_map=fm), C=C)
    t0 = time.perf_counter()
    qsvc.fit(d.X_train, d.y_train)
    y_pred_B = qsvc.predict(d.X_test)
    secs = time.perf_counter() - t0
    return accuracy_score(d.y_test, y_pred_B), bool(np.array_equal(y_pred_A, y_pred_B)), secs


def main(datasets, verify, n_samples=200, seed=42, kind="ZZ", reps=2, entanglement="linear"):
    warnings.filterwarnings("ignore")
    RESULTS_DIR.mkdir(exist_ok=True)
    rows = []
    for name in datasets:
        d = load_dataset(name, n_samples=n_samples, seed=seed)
        K_train, K_test, _ = compute_kernels(d, kind, reps, entanglement, n_samples=n_samples)
        C, cv_acc, fit_time, y_pred = fit_precomputed(K_train, K_test, d, seed)
        row = {"dataset": name, "model": f"QSVC {kind} r{reps} {entanglement}", "seed": seed,
               "best_C": C, "cv_accuracy": cv_acc, **metrics(d.y_test, y_pred),
               "fit_time_s": fit_time}

        if name in verify:
            accB, same, secs = verify_with_qiskit_qsvc(d, kind, reps, entanglement, C, y_pred)
            row.update({"qiskit_qsvc_accuracy": accB, "predictions_identical": same})
            print(f"  [verify] Qiskit QSVC on {name}: acc={accB:.3f}, identical predictions "
                  f"to sklearn precomputed: {same} ({secs:.0f}s)")
        rows.append(row)
        print(f"{name:14s} C={C:<6} cv={cv_acc:.3f} test acc={row['test_accuracy']:.3f} "
              f"f1={row['test_f1']:.3f}", flush=True)

    df = pd.DataFrame(rows)
    out = RESULTS_DIR / "qsvc_results.csv"
    if out.exists():
        old = pd.read_csv(out)
        df = pd.concat([old[~old.dataset.isin(df.dataset)], df])
    df.to_csv(out, index=False)

    # quick side-by-side with the classical baseline (single seed; rigorous version in Phase 6)
    cb = RESULTS_DIR / "classical_best_per_dataset.csv"
    if cb.exists():
        c = pd.read_csv(cb)[["dataset", "kernel", "test_accuracy"]].rename(
            columns={"kernel": "best_classical", "test_accuracy": "classical_acc"})
        q = df[["dataset", "test_accuracy"]].rename(columns={"test_accuracy": "qsvc_acc"})
        print("\nQSVC vs best classical SVM (single seed):")
        print(c.merge(q, on="dataset").round(3).to_string(index=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--datasets", nargs="+", default=list(AVAILABLE))
    p.add_argument("--verify", nargs="+", default=["moons", "iris"],
                   help="datasets to also run through Qiskit QSVC ('none' to skip)")
    a = p.parse_args()
    main(a.datasets, [] if a.verify == ["none"] else a.verify)