"""Entropy, cross-entropy and KL divergence from their definitions.

These are the quantities ML training actually optimises: cross-entropy
loss is H(p, q) with p the label distribution, and KL(p || q) is the gap
between that and the irreducible entropy H(p).  All values in nats
(natural log) unless a base is given.
"""

from __future__ import annotations

import math
from typing import Sequence


def _validate_distribution(probs: Sequence[float], name: str) -> None:
    if not probs:
        raise ValueError(f"{name} must not be empty")
    if any(p < 0.0 for p in probs):
        raise ValueError(f"{name} has a negative entry")
    total = sum(probs)
    if abs(total - 1.0) > 1e-9:
        raise ValueError(f"{name} must sum to 1, sums to {total!r}")


def entropy_discrete(probs: Sequence[float], base: float = math.e) -> float:
    """H(p) = -sum p_i log p_i, with 0 log 0 = 0 by continuity."""
    _validate_distribution(probs, "probs")
    if base <= 0.0 or base == 1.0:
        raise ValueError(f"base must be > 0 and != 1, got {base!r}")
    nats = -sum(p * math.log(p) for p in probs if p > 0.0)
    return nats / math.log(base)


def cross_entropy_discrete(p: Sequence[float], q: Sequence[float]) -> float:
    """H(p, q) = -sum p_i log q_i (nats).  inf if q_i = 0 < p_i."""
    _validate_distribution(p, "p")
    _validate_distribution(q, "q")
    if len(p) != len(q):
        raise ValueError("p and q must have the same length")
    total = 0.0
    for pi, qi in zip(p, q):
        if pi == 0.0:
            continue
        if qi == 0.0:
            return math.inf
        total -= pi * math.log(qi)
    return total


def kl_divergence_discrete(p: Sequence[float], q: Sequence[float]) -> float:
    """KL(p || q) = sum p_i log(p_i / q_i) (nats).

    Zero iff p = q, always >= 0 (Gibbs' inequality), asymmetric, and
    infinite when q assigns 0 to an outcome p considers possible --
    the mathematical reason label smoothing / epsilon floors exist.
    """
    _validate_distribution(p, "p")
    _validate_distribution(q, "q")
    if len(p) != len(q):
        raise ValueError("p and q must have the same length")
    total = 0.0
    for pi, qi in zip(p, q):
        if pi == 0.0:
            continue
        if qi == 0.0:
            return math.inf
        total += pi * math.log(pi / qi)
    return total


def kl_normal(mu_p: float, sigma_p: float, mu_q: float, sigma_q: float) -> float:
    """Closed-form KL(N(mu_p, sigma_p^2) || N(mu_q, sigma_q^2)) in nats:

        log(sigma_q / sigma_p)
        + (sigma_p^2 + (mu_p - mu_q)^2) / (2 sigma_q^2) - 1/2

    This is the term VAEs regularise with (there q is the prior N(0, 1)).
    """
    if sigma_p <= 0.0 or sigma_q <= 0.0:
        raise ValueError("sigmas must be > 0")
    return (
        math.log(sigma_q / sigma_p)
        + (sigma_p**2 + (mu_p - mu_q) ** 2) / (2.0 * sigma_q**2)
        - 0.5
    )
