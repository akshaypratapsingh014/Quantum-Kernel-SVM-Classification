"""Plot all datasets (first two processed features) to a single figure."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from data.loader import AVAILABLE, load_dataset


def main(out="figures/datasets.png", seed=42):
    fig, axes = plt.subplots(1, len(AVAILABLE), figsize=(4.5 * len(AVAILABLE), 4))
    for ax, name in zip(axes, AVAILABLE):
        d = load_dataset(name, seed=seed)
        for X, y, marker, label in [
            (d.X_train, d.y_train, "o", "train"),
            (d.X_test, d.y_test, "s", "test"),
        ]:
            ax.scatter(X[:, 0], X[:, 1], c=y, cmap="coolwarm", marker=marker,
                       edgecolor="k", s=30, alpha=0.8, label=label)
        suffix = " (first 2 of %d features)" % d.n_features if d.n_features > 2 else ""
        ax.set_title(name + suffix, fontsize=10)
        ax.set_xlabel("feature 1 (rad)")
        ax.set_ylabel("feature 2 (rad)")
        ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(out, dpi=150)
    print("saved", out)


if __name__ == "__main__":
    main()
