"""Boundary mass for fixed linear probes on held-out features."""

import numpy as np
from scipy.spatial.distance import cdist
from scipy.special import expit


def _bandwidth(distances, epsilon):
    if epsilon is None:
        return max(0.05, float(np.quantile(np.abs(distances), 0.20)))
    if not np.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("epsilon must be finite and positive")
    return float(epsilon)


def binary_score_conventions(signed_distances, labels=None, epsilon=None):
    """Compute two-sided coefficients and, with labels, normalized densities.

    An absent predicted or observed class makes the corresponding scores NaN.
    """
    distances = np.asarray(signed_distances, dtype=float)
    if distances.ndim != 1 or not distances.size or not np.isfinite(distances).all():
        raise ValueError("signed_distances must be a nonempty vector of finite values")
    eps = _bandwidth(distances, epsilon)
    positive = float(np.mean(distances >= 0))
    beta = min(positive, 1 - positive)
    tube = float(np.mean(np.abs(distances) <= eps))
    with np.errstate(over="ignore"):
        kernel = np.exp(-0.5 * (distances / eps) ** 2)
    density = float(kernel.mean() / (np.sqrt(2 * np.pi) * eps))

    scores = dict(
        epsilon=eps,
        predicted_positive=positive,
        beta=beta,
        tube_fraction=tube,
        hard_predicted=tube / (eps * beta) if beta else np.nan,
        kernel_predicted=2 * density / beta if beta else np.nan,
    )
    if labels is not None:
        labels = np.asarray(labels)
        if labels.shape != distances.shape or not np.isin(labels, [0, 1]).all():
            raise ValueError("expected one binary label per distance")
        alpha = float(min(np.mean(labels == 0), np.mean(labels == 1)))
        scores.update(
            alpha_y=alpha,
            hard_label=tube / (2 * eps * alpha) if alpha else np.nan,
            kernel_label=density / alpha if alpha else np.nan,
        )
    return scores


def estimate_boundary_mass(signed_distances, epsilon, *, kernel="hard"):
    """Estimate the two-sided coefficient using predicted-class balance (Eq. 3)."""
    if kernel not in ("hard", "gaussian"):
        raise ValueError("kernel must be 'hard' or 'gaussian'")
    scores = binary_score_conventions(signed_distances, epsilon=epsilon)
    if not scores["beta"]:
        raise ValueError("The diagnostic pool must cover both predicted classes")
    return scores["hard_predicted" if kernel == "hard" else "kernel_predicted"]


def multiclass_scores(logits, weights, labels, epsilon=None, tau=0.05):
    """Score each class against its leading rival and each active interface once.

    Labels index the rows of the weight matrix and the columns of the logits.
    """
    logits = np.asarray(logits, dtype=float)
    labels = np.asarray(labels)
    weights = np.asarray(weights, dtype=float)
    n, classes = logits.shape
    if not n or classes < 3 or weights.ndim != 2 or len(weights) != classes:
        raise ValueError("expected logits and weight vectors for at least three classes")
    if not np.isfinite(logits).all() or not np.isfinite(weights).all():
        raise ValueError("logits and weights must be finite")
    values, counts = np.unique(labels, return_counts=True)
    if labels.shape != (n,) or not np.array_equal(values, np.arange(classes)):
        raise ValueError("diagnostic labels must cover every class from 0 to C-1")
    if not np.isfinite(tau) or tau <= 0:
        raise ValueError("tau must be finite and positive")

    # Only the winner faces the runner-up. All other classes face the winner.
    rows = np.arange(n)
    winner = logits.argmax(axis=1)
    others = logits.copy()
    others[rows, winner] = -np.inf
    runner_up = others.argmax(axis=1)
    rivals = np.broadcast_to(winner[:, None], logits.shape).copy()
    rivals[rows, winner] = runner_up
    gaps = logits - np.take_along_axis(logits, rivals, axis=1)
    norms = cdist(weights, weights)
    distances = np.abs(gaps) / np.maximum(norms[np.arange(classes), rivals], 1e-12)
    eps = _bandwidth(distances[rows, winner], epsilon)

    freq = counts / n
    class_balance = np.minimum(freq, 1 - freq)
    pair_balance = np.minimum(freq[winner], freq[runner_up])
    scores = {"epsilon": eps}
    for name, tube in (("hard", distances <= eps), ("soft", expit((eps - distances) / tau))):
        scores[f"{name}_ovr"] = float(np.sum(tube.mean(axis=0) / class_balance) / eps)
        scores[f"{name}_interface"] = float(np.mean(tube[rows, winner] / pair_balance) / eps)
    return scores
