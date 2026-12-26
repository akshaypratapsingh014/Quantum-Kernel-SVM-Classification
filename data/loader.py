"""Dataset loading and preprocessing for the quantum kernel SVM project.

Pipeline (every step is fitted on the TRAINING set only, to avoid leakage):
    raw data -> stratified subsample -> stratified train/test split
             -> StandardScaler -> (optional PCA) -> MinMaxScaler to [0, pi]
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
from sklearn.datasets import load_breast_cancer, load_iris, make_circles, make_moons
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler, StandardScaler

AVAILABLE = ("moons", "circles", "iris", "breast_cancer")

# Default number of features (= number of qubits later) per dataset.
DEFAULT_N_FEATURES = {"moons": 2, "circles": 2, "iris": 4, "breast_cancer": 4}
# Default noise for the synthetic 2D datasets.
DEFAULT_NOISE = {"moons": 0.2, "circles": 0.1}


@dataclass
class DatasetSplit:
    name: str
    X_train: np.ndarray
    X_test: np.ndarray
    y_train: np.ndarray
    y_test: np.ndarray
    n_features: int
    seed: int
    feature_range: tuple

    def summary(self) -> str:
        def balance(y):
            return f"{int((y == 0).sum())}/{int((y == 1).sum())}"

        return (
            f"{self.name:14s} features={self.n_features}  "
            f"train={len(self.y_train)} (class0/1: {balance(self.y_train)})  "
            f"test={len(self.y_test)} (class0/1: {balance(self.y_test)})"
        )


def _load_raw(name, n_samples, seed, noise):
    """Return raw (X, y) with binary labels in {0, 1}."""
    if name == "moons":
        return make_moons(n_samples=n_samples, noise=noise, random_state=seed)
    if name == "circles":
        return make_circles(n_samples=n_samples, noise=noise, factor=0.5, random_state=seed)
    if name == "iris":
        # Binary task: versicolor (0) vs virginica (1). Setosa vs rest is
        # linearly separable and therefore uninteresting.
        data = load_iris()
        mask = data.target != 0
        return data.data[mask], (data.target[mask] == 2).astype(int)
    if name == "breast_cancer":
        data = load_breast_cancer()
        return data.data, data.target.astype(int)
    raise ValueError(f"Unknown dataset '{name}'. Choose from {AVAILABLE}.")


def load_dataset(
    name: str,
    n_samples: int = 200,
    seed: int = 42,
    test_size: float = 0.3,
    n_features: int | None = None,
    noise: float | None = None,
    feature_range: tuple = (0.0, np.pi),
) -> DatasetSplit:
    """Load, subsample, split and preprocess a dataset.

    Parameters
    ----------
    name          : one of AVAILABLE
    n_samples     : total samples (train + test). Keep <= ~300 for simulation.
    seed          : controls subsampling, split and noise -> fully reproducible
    test_size     : fraction used for the test set
    n_features    : if smaller than the raw dimension, PCA reduces to this many
    noise         : noise level for moons/circles
    feature_range : target range of the final features (rotation angles)
    """
    if name not in AVAILABLE:
        raise ValueError(f"Unknown dataset '{name}'. Choose from {AVAILABLE}.")

    if noise is None:
        noise = DEFAULT_NOISE.get(name, 0.0)
    if n_features is None:
        n_features = DEFAULT_N_FEATURES[name]

    X, y = _load_raw(name, n_samples, seed, noise)

    # Stratified subsample for datasets that have a fixed size.
    if n_samples < len(X):
        X, _, y, _ = train_test_split(
            X, y, train_size=n_samples, stratify=y, random_state=seed
        )
    elif n_samples > len(X):
        warnings.warn(f"{name} has only {len(X)} samples; requested {n_samples}.")

    if n_features > X.shape[1]:
        raise ValueError(f"{name} has only {X.shape[1]} raw features.")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=seed
    )

    # --- preprocessing: fit on train only ---
    scaler = StandardScaler().fit(X_train)
    X_train, X_test = scaler.transform(X_train), scaler.transform(X_test)

    if n_features < X_train.shape[1]:
        pca = PCA(n_components=n_features, random_state=seed).fit(X_train)
        X_train, X_test = pca.transform(X_train), pca.transform(X_test)

    minmax = MinMaxScaler(feature_range=feature_range).fit(X_train)
    X_train, X_test = minmax.transform(X_train), minmax.transform(X_test)

    return DatasetSplit(
        name=name,
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
        n_features=X_train.shape[1],
        seed=seed,
        feature_range=feature_range,
    )


if __name__ == "__main__":
    for ds in AVAILABLE:
        print(load_dataset(ds).summary())
