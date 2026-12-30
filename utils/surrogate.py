"""Differentiable boundary-mass penalty for a PyTorch linear head."""

import math

import torch


def psieff_surrogate(features, weight, bias, tau=0.05, rho=1e-6, eps0=0.1, reduction="sum"):
    """Return the aggregate and per-class smooth tube coefficients (Eq. 4)."""
    if not all(math.isfinite(x) and x > 0 for x in (tau, rho, eps0)):
        raise ValueError("tau, rho and eps0 must be finite and positive")
    norms = weight.norm(dim=1).clamp_min(1e-12)
    distances = (features @ weight.T + bias) / norms
    tube = torch.sigmoid((eps0 - distances.abs()) / tau).mean(dim=0)
    positive = torch.sigmoid(distances / tau).mean(dim=0)
    balance = (1 - torch.sqrt((2 * positive - 1) ** 2 + rho**2) + rho) / 2
    per_class = tube / (eps0 * balance.clamp_min(1e-6))
    if reduction == "sum":
        return per_class.sum(), per_class
    if reduction == "mean":
        return per_class.mean(), per_class
    raise ValueError("reduction must be 'sum' or 'mean'")
