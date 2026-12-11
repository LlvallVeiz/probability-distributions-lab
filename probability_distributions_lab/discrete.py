"""Discrete distributions implemented from first principles.

Only ``math`` from the standard library is used, and only for elementary
functions (``exp``/``log``/``lgamma``).  ``math.lgamma`` is the one
non-trivial primitive: it evaluates log-Gamma accurately, which lets the
Binomial and Poisson log-pmfs stay finite where factorials would overflow
(``1000!`` is not representable as a float, ``lgamma(1001)`` is ~5905).
Everything else -- pmf, cdf, moments, entropy, sampling -- is derived
here from the definitions.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass


def _check_probability(p: float, name: str = "p") -> None:
    if not 0.0 <= p <= 1.0:
        raise ValueError(f"{name} must be in [0, 1], got {p!r}")


def _xlogx_term(p: float) -> float:
    """p * log(p) with the convention 0 * log(0) = 0 (the limit)."""
    return 0.0 if p == 0.0 else p * math.log(p)


@dataclass(frozen=True)
class Bernoulli:
    """One trial that succeeds with probability ``p``.  Support {0, 1}."""

    p: float

    def __post_init__(self) -> None:
        _check_probability(self.p)

    def pmf(self, k: int) -> float:
        if k == 1:
            return self.p
        if k == 0:
            return 1.0 - self.p
        return 0.0

    def log_pmf(self, k: int) -> float:
        prob = self.pmf(k)
        return math.log(prob) if prob > 0.0 else -math.inf

    def cdf(self, k: float) -> float:
        if k < 0:
            return 0.0
        if k < 1:
            return 1.0 - self.p
        return 1.0

    @property
    def mean(self) -> float:
        return self.p

    @property
    def var(self) -> float:
        return self.p * (1.0 - self.p)

    @property
    def std(self) -> float:
        return math.sqrt(self.var)

    def entropy(self) -> float:
        """Shannon entropy in nats: -p log p - (1-p) log(1-p)."""
        return -(_xlogx_term(self.p) + _xlogx_term(1.0 - self.p))

    def sample(self, rng: random.Random) -> int:
        # Inverse CDF: X = 1 iff U > 1 - p for U ~ Uniform(0, 1).
        return 1 if rng.random() < self.p else 0


@dataclass(frozen=True)
class Binomial:
    """Number of successes in ``n`` independent Bernoulli(``p``) trials.

    P(X = k) = C(n, k) p^k (1-p)^(n-k).  The log-pmf is computed with
    ``lgamma`` so large ``n`` does not overflow; the pmf is its exp.
    """

    n: int
    p: float

    def __post_init__(self) -> None:
        if not isinstance(self.n, int) or isinstance(self.n, bool) or self.n < 0:
            raise ValueError(f"n must be a non-negative int, got {self.n!r}")
        _check_probability(self.p)

    def log_pmf(self, k: int) -> float:
        if k < 0 or k > self.n:
            return -math.inf
        if self.p == 0.0:
            return 0.0 if k == 0 else -math.inf
        if self.p == 1.0:
            return 0.0 if k == self.n else -math.inf
        log_comb = (
            math.lgamma(self.n + 1)
            - math.lgamma(k + 1)
            - math.lgamma(self.n - k + 1)
        )
        return log_comb + k * math.log(self.p) + (self.n - k) * math.log1p(-self.p)

    def pmf(self, k: int) -> float:
        log_p = self.log_pmf(k)
        return 0.0 if log_p == -math.inf else math.exp(log_p)

    def cdf(self, k: float) -> float:
        """P(X <= k) by direct summation of the pmf (exact for lab sizes)."""
        if k < 0:
            return 0.0
        top = min(int(math.floor(k)), self.n)
        return sum(self.pmf(i) for i in range(top + 1))

    @property
    def mean(self) -> float:
        return self.n * self.p

    @property
    def var(self) -> float:
        return self.n * self.p * (1.0 - self.p)

    @property
    def std(self) -> float:
        return math.sqrt(self.var)

    def entropy(self) -> float:
        """Exact entropy in nats: -sum_k P(k) log P(k) over the support."""
        return -sum(_xlogx_term(self.pmf(k)) for k in range(self.n + 1))

    def sample(self, rng: random.Random) -> int:
        # Inverse CDF: walk the cumulative pmf until it passes U.
        u = rng.random()
        cumulative = 0.0
        for k in range(self.n + 1):
            cumulative += self.pmf(k)
            if u < cumulative:
                return k
        return self.n  # only reachable through float rounding at u ~ 1


@dataclass(frozen=True)
class Poisson:
    """Count of events in a fixed window with mean rate ``lam`` > 0.

    P(X = k) = exp(-lam) lam^k / k!.  Again the log-pmf (via ``lgamma``)
    is the primary form; it stays finite for k in the hundreds.
    """

    lam: float

    def __post_init__(self) -> None:
        if not self.lam > 0.0:
            raise ValueError(f"lam must be > 0, got {self.lam!r}")

    def log_pmf(self, k: int) -> float:
        if k < 0:
            return -math.inf
        return -self.lam + k * math.log(self.lam) - math.lgamma(k + 1)

    def pmf(self, k: int) -> float:
        log_p = self.log_pmf(k)
        return 0.0 if log_p == -math.inf else math.exp(log_p)

    def cdf(self, k: float) -> float:
        if k < 0:
            return 0.0
        top = int(math.floor(k))
        return sum(self.pmf(i) for i in range(top + 1))

    @property
    def mean(self) -> float:
        return self.lam

    @property
    def var(self) -> float:
        return self.lam

    @property
    def std(self) -> float:
        return math.sqrt(self.lam)

    def sample(self, rng: random.Random) -> int:
        """Knuth's product-of-uniforms algorithm.

        Inter-arrival times of a Poisson process are Exponential(lam);
        the count is how many fit in a unit window, i.e. the largest k
        with prod_{i<=k} U_i > exp(-lam).  Exact, but O(lam) uniforms
        per draw and exp(-lam) underflows for lam > ~745, so this lab
        sampler is meant for small-to-moderate rates.
        """
        threshold = math.exp(-self.lam)
        count = 0
        product = 1.0
        while True:
            product *= rng.random()
            if product <= threshold:
                return count
            count += 1
