"""Sanity checks for Phase 1. Run: python -m data.check_data"""
import numpy as np

from data.loader import AVAILABLE, load_dataset


def check(name):
    d = load_dataset(name, n_samples=200, seed=0)
    lo, hi = d.feature_range

    # 1. shapes and sizes
    assert d.X_train.shape[1] == d.X_test.shape[1] == d.n_features
    assert len(d.X_train) + len(d.X_test) <= 200 and len(d.X_train) > 0

    # 2. binary labels
    assert set(np.unique(d.y_train)) <= {0, 1} and set(np.unique(d.y_test)) <= {0, 1}

    # 3. no leakage: scaler was fitted on TRAIN, so train spans exactly [lo, hi]
    assert np.allclose(d.X_train.min(0), lo) and np.allclose(d.X_train.max(0), hi)

    # 4. stratification: class ratios of train and test are close
    assert abs(d.y_train.mean() - d.y_test.mean()) < 0.05

    # 5. reproducibility: same seed -> identical data; other seed -> different
    d2 = load_dataset(name, n_samples=200, seed=0)
    assert np.array_equal(d.X_train, d2.X_train) and np.array_equal(d.y_test, d2.y_test)
    d3 = load_dataset(name, n_samples=200, seed=1)
    assert not np.array_equal(d.X_train, d3.X_train)

    oob = np.mean((d.X_test < lo) | (d.X_test > hi))
    print(f"[ok] {d.summary()} | test values outside range: {oob:.1%}")


if __name__ == "__main__":
    for n in AVAILABLE:
        check(n)
    print("All Phase 1 checks passed.")
