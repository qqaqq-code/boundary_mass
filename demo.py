"""Measure boundary mass on the bundled two-dimensional features."""

from pathlib import Path

import numpy as np

from utils.probe import score_features


def main():
    path = Path(__file__).parent / "examples" / "toy_boundary_features.csv"
    data = np.genfromtxt(path, delimiter=",", names=True, dtype=None, encoding="utf-8")
    features = np.column_stack((data["feature_1"], data["feature_2"]))
    labels = data["label"]
    train = data["split"] == "probe_train"
    diag = data["split"] == "diagnostic"

    scores = score_features(features[train], labels[train], features[diag], labels[diag])
    for name, value in scores.items():
        print(f"{name:18} {value:.4f}")


if __name__ == "__main__":
    main()
