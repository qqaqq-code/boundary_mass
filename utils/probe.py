"""Fit a linear probe, score held-out features and compare representations."""

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder

from .boundary import binary_score_conventions, multiclass_scores


def score_features(probe, labels, diagnostic, diagnostic_labels=None, *, epsilon=None):
    """Fit on the probe split only. Multiclass scores require diagnostic labels."""
    probe = np.asarray(probe)
    diagnostic = np.asarray(diagnostic)
    if probe.ndim != 2 or diagnostic.ndim != 2 or probe.shape[1] != diagnostic.shape[1]:
        raise ValueError("expected two feature matrices with equal column counts")
    if not probe.size or not diagnostic.size:
        raise ValueError("both feature matrices must be nonempty")
    mean, std = probe.mean(axis=0), probe.std(axis=0)
    std[std < 1e-6] = 1.0
    probe = ((probe - mean) / std).astype("float32")
    diagnostic = ((diagnostic - mean) / std).astype("float32")

    encoder = LabelEncoder()
    y = encoder.fit_transform(labels)
    binary = len(encoder.classes_) == 2
    if not binary and diagnostic_labels is None:
        raise ValueError("multiclass scoring requires diagnostic labels")
    observed = None if diagnostic_labels is None else encoder.transform(diagnostic_labels)
    model = LogisticRegression(
        solver="liblinear" if binary else "lbfgs",
        max_iter=500 if binary else 700,
        random_state=0,
    ).fit(probe, y)
    logits = model.decision_function(diagnostic)
    if not binary:
        return multiclass_scores(logits, model.coef_, observed, epsilon)

    norm = np.linalg.norm(model.coef_[0])
    if norm == 0:
        raise ValueError("the fitted probe has a zero boundary normal")
    return binary_score_conventions(logits / norm, observed, epsilon)


def select_backbone(predicted_budgets, boundary_scores):
    """Return the lowest-score index among the two lowest predicted budgets."""
    budgets = np.asarray(predicted_budgets, dtype=float)
    scores = np.asarray(boundary_scores, dtype=float)
    if budgets.ndim != 1 or budgets.size < 2 or scores.shape != budgets.shape:
        raise ValueError("expected matching vectors for at least two candidates")
    if not np.isfinite(budgets).all() or not np.isfinite(scores).all():
        raise ValueError("budgets and scores must be finite")
    shortlist = np.argsort(budgets, kind="stable")[:2]
    return int(shortlist[np.argmin(scores[shortlist])])
