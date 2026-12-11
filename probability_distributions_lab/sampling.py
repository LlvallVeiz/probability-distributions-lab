"""Sampling from first principles + empirical moments (the LLN demo).

Two ideas generate almost every sampler in ML:

1. **Inverse CDF.** If U ~ Uniform(0, 1) then F^-1(U) has CDF F.
   Closed-form inverses give Uniform/Exponential/Bernoulli directly;
   discrete distributions walk their cumulative pmf; Beta inverts its
   CDF numerically by bisection.
2. **Box-Muller.** Two uniforms -> two independent standard Normals via
   polar coordinates: radius sqrt(-2 log U1) (Rayleigh), angle 2 pi U2.

All randomness flows through a caller-supplied ``random.Random`` so every
demo and test is reproducible from its seed.  (``random`` itself -- the
Mersenne Twister uniform generator -- is the one primitive taken from the
stdlib; building a PRNG is a different lab.)
"""

from __future__ import annotations

import math
import random
from typing import Callable, Iterable, List, Sequence, Tuple


def box_muller_pair(rng: random.Random) -> Tuple[float, float]:
    """Two independent N(0, 1) draws from two uniforms."""
    u1 = 1.0 - rng.random()  # (0, 1] so log(u1) never sees 0
    u2 = rng.random()
    radius = math.sqrt(-2.0 * math.log(u1))
    angle = 2.0 * math.pi * u2
    return radius * math.cos(angle), radius * math.sin(angle)


def inverse_cdf_exponential(u: float, rate: float) -> float:
    """F^-1(u) = -log(1 - u) / rate for Exponential(rate), u in [0, 1)."""
    if not 0.0 <= u < 1.0:
        raise ValueError(f"u must be in [0, 1), got {u!r}")
    if not rate > 0.0:
        raise ValueError(f"rate must be > 0, got {rate!r}")
    return -math.log1p(-u) / rate


def inverse_cdf_uniform(u: float, a: float, b: float) -> float:
    """F^-1(u) = a + (b - a) u for Uniform(a, b), u in [0, 1]."""
    if not 0.0 <= u <= 1.0:
        raise ValueError(f"u must be in [0, 1], got {u!r}")
    if not b > a:
        raise ValueError(f"need b > a, got a={a!r}, b={b!r}")
    return a + (b - a) * u


def draw_many(sample_one: Callable[[random.Random], float], n: int, seed: int) -> List[float]:
    """``n`` seeded draws from a ``sample(rng)`` callable."""
    if n <= 0:
        raise ValueError(f"n must be > 0, got {n!r}")
    rng = random.Random(seed)
    return [sample_one(rng) for _ in range(n)]


def empirical_mean(samples: Sequence[float]) -> float:
    if not samples:
        raise ValueError("need at least one sample")
    return sum(samples) / len(samples)


def empirical_var(samples: Sequence[float], *, sample: bool = False) -> float:
    """Variance of the draws.  ``sample=False`` divides by n (population /
    MLE form, the one that converges to the analytic var); ``sample=True``
    divides by n-1 (Bessel's correction, unbiased)."""
    n = len(samples)
    if n == 0 or (sample and n < 2):
        raise ValueError("not enough samples")
    mu = empirical_mean(samples)
    ss = sum((x - mu) ** 2 for x in samples)
    return ss / (n - 1) if sample else ss / n


def empirical_moments(samples: Sequence[float]) -> Tuple[float, float]:
    return empirical_mean(samples), empirical_var(samples)


def lln_table(
    sample_one: Callable[[random.Random], float],
    analytic_mean: float,
    sizes: Iterable[int],
    seed: int,
) -> List[Tuple[int, float, float]]:
    """Law-of-large-numbers rows: (n, empirical mean of first n, |error|).

    One seeded stream is drawn once up to max(sizes); each row averages a
    prefix, so the rows show a single sample path converging -- the error
    shrinks roughly like sigma/sqrt(n) but is not monotone.
    """
    sizes = sorted(sizes)
    if not sizes or sizes[0] <= 0:
        raise ValueError("sizes must be positive")
    draws = draw_many(sample_one, sizes[-1], seed)
    rows: List[Tuple[int, float, float]] = []
    running = 0.0
    idx = 0
    for n in sizes:
        while idx < n:
            running += draws[idx]
            idx += 1
        mean = running / n
        rows.append((n, mean, abs(mean - analytic_mean)))
    return rows
