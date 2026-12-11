"""Continuous distributions implemented from first principles.

Standard-library primitives used, and why:

- ``math.erf``   -- the error function.  The Normal CDF has no elementary
  closed form; erf *is* its definition, Phi(x) = 0.5 (1 + erf(x/sqrt(2))).
  Reimplementing erf to machine precision is a numerical-analysis project
  of its own, so the stdlib one is used and everything around it derived.
- ``math.lgamma`` -- log-Gamma, for the Beta normalising constant
  B(a, b) = Gamma(a) Gamma(b) / Gamma(a + b) without overflow.
- ``math.exp/log/sqrt/cos`` -- elementary functions.

The regularised incomplete beta (Beta CDF) and the digamma function
(Beta entropy) are implemented here from their series/continued-fraction
definitions -- those are the interesting parts.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

_SQRT_2PI = math.sqrt(2.0 * math.pi)


def digamma(x: float) -> float:
    """Digamma psi(x) = d/dx log Gamma(x), for x > 0.

    Recurrence psi(x) = psi(x + 1) - 1/x shifts x up to >= 20, then the
    asymptotic series psi(x) ~ log x - 1/(2x) - sum B_{2k}/(2k x^{2k})
    (Bernoulli numbers) gives ~1e-13 accuracy there.
    """
    if not x > 0.0:
        raise ValueError(f"digamma is implemented for x > 0, got {x!r}")
    result = 0.0
    while x < 20.0:
        result -= 1.0 / x
        x += 1.0
    inv = 1.0 / x
    inv2 = inv * inv
    result += (
        math.log(x)
        - 0.5 * inv
        - inv2 * (1.0 / 12.0 - inv2 * (1.0 / 120.0 - inv2 * (1.0 / 252.0)))
    )
    return result


def _beta_continued_fraction(a: float, b: float, x: float) -> float:
    """Continued fraction at the heart of the incomplete beta function.

    Lentz-style evaluation as in Numerical Recipes (``betacf``); converges
    quickly for x < (a + 1) / (a + b + 2), which the caller guarantees by
    using the symmetry I_x(a, b) = 1 - I_{1-x}(b, a) otherwise.
    """
    max_iter, eps, tiny = 200, 3.0e-14, 1.0e-300
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < tiny:
        d = tiny
    d = 1.0 / d
    h = d
    for m in range(1, max_iter + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < tiny:
            d = tiny
        c = 1.0 + aa / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < tiny:
            d = tiny
        c = 1.0 + aa / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def regularized_incomplete_beta(x: float, a: float, b: float) -> float:
    """I_x(a, b): CDF of Beta(a, b) at x, from the continued fraction."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    log_front = (
        math.lgamma(a + b)
        - math.lgamma(a)
        - math.lgamma(b)
        + a * math.log(x)
        + b * math.log1p(-x)
    )
    front = math.exp(log_front)
    if x < (a + 1.0) / (a + b + 2.0):
        return front * _beta_continued_fraction(a, b, x) / a
    return 1.0 - front * _beta_continued_fraction(b, a, 1.0 - x) / b


@dataclass(frozen=True)
class Uniform:
    """Uniform on [a, b]: pdf 1/(b-a) inside, 0 outside."""

    a: float
    b: float

    def __post_init__(self) -> None:
        if not self.b > self.a:
            raise ValueError(f"need b > a, got a={self.a!r}, b={self.b!r}")

    def pdf(self, x: float) -> float:
        return 1.0 / (self.b - self.a) if self.a <= x <= self.b else 0.0

    def log_pdf(self, x: float) -> float:
        return -math.log(self.b - self.a) if self.a <= x <= self.b else -math.inf

    def cdf(self, x: float) -> float:
        if x <= self.a:
            return 0.0
        if x >= self.b:
            return 1.0
        return (x - self.a) / (self.b - self.a)

    @property
    def mean(self) -> float:
        return 0.5 * (self.a + self.b)

    @property
    def var(self) -> float:
        return (self.b - self.a) ** 2 / 12.0

    @property
    def std(self) -> float:
        return math.sqrt(self.var)

    def entropy(self) -> float:
        """Differential entropy in nats: log(b - a)."""
        return math.log(self.b - self.a)

    def sample(self, rng: random.Random) -> float:
        # Inverse CDF: X = a + (b - a) U.
        return self.a + (self.b - self.a) * rng.random()


@dataclass(frozen=True)
class Normal:
    """Normal(mu, sigma): pdf exp(-(x-mu)^2/(2 sigma^2)) / (sigma sqrt(2pi))."""

    mu: float = 0.0
    sigma: float = 1.0

    def __post_init__(self) -> None:
        if not self.sigma > 0.0:
            raise ValueError(f"sigma must be > 0, got {self.sigma!r}")

    def log_pdf(self, x: float) -> float:
        z = (x - self.mu) / self.sigma
        return -0.5 * z * z - math.log(self.sigma) - 0.5 * math.log(2.0 * math.pi)

    def pdf(self, x: float) -> float:
        return math.exp(self.log_pdf(x))

    def cdf(self, x: float) -> float:
        # Phi(z) = 0.5 (1 + erf(z / sqrt(2))) -- definition of erf.
        return 0.5 * (1.0 + math.erf((x - self.mu) / (self.sigma * math.sqrt(2.0))))

    @property
    def mean(self) -> float:
        return self.mu

    @property
    def var(self) -> float:
        return self.sigma**2

    @property
    def std(self) -> float:
        return self.sigma

    def entropy(self) -> float:
        """Differential entropy in nats: 0.5 log(2 pi e sigma^2)."""
        return 0.5 * math.log(2.0 * math.pi * math.e * self.sigma**2)

    def sample(self, rng: random.Random) -> float:
        """One Box-Muller draw (the paired second value is discarded here;
        see ``sampling.box_muller_pair`` to keep both)."""
        u1 = 1.0 - rng.random()  # in (0, 1], so log(u1) is safe
        u2 = rng.random()
        z = math.sqrt(-2.0 * math.log(u1)) * math.cos(2.0 * math.pi * u2)
        return self.mu + self.sigma * z


@dataclass(frozen=True)
class Exponential:
    """Exponential with rate ``rate`` > 0: pdf rate * exp(-rate x), x >= 0.

    Mean waiting time 1/rate; memoryless.  Parameterised by rate (not
    scale) throughout this lab.
    """

    rate: float

    def __post_init__(self) -> None:
        if not self.rate > 0.0:
            raise ValueError(f"rate must be > 0, got {self.rate!r}")

    def log_pdf(self, x: float) -> float:
        return math.log(self.rate) - self.rate * x if x >= 0.0 else -math.inf

    def pdf(self, x: float) -> float:
        return self.rate * math.exp(-self.rate * x) if x >= 0.0 else 0.0

    def cdf(self, x: float) -> float:
        # -expm1(-rate x) keeps precision for small rate*x.
        return -math.expm1(-self.rate * x) if x >= 0.0 else 0.0

    @property
    def mean(self) -> float:
        return 1.0 / self.rate

    @property
    def var(self) -> float:
        return 1.0 / self.rate**2

    @property
    def std(self) -> float:
        return 1.0 / self.rate

    def entropy(self) -> float:
        """Differential entropy in nats: 1 - log(rate)."""
        return 1.0 - math.log(self.rate)

    def sample(self, rng: random.Random) -> float:
        # Inverse CDF: F(x) = 1 - exp(-rate x) = U  =>  x = -log(1-U)/rate.
        return -math.log1p(-rng.random()) / self.rate


def gamma_sample(rng: random.Random, shape: float) -> float:
    """Gamma(shape, scale=1) draw by Marsaglia-Tsang rejection sampling.

    For shape >= 1 a transformed Normal proposal is accepted/rejected
    against the Gamma density; shape < 1 uses the boost
    Gamma(a) = Gamma(a + 1) * U^(1/a).  Needed because a Beta draw is a
    ratio of two Gamma draws (see Beta.sample).
    """
    if not shape > 0.0:
        raise ValueError(f"shape must be > 0, got {shape!r}")
    if shape < 1.0:
        u = 1.0 - rng.random()
        return gamma_sample(rng, shape + 1.0) * u ** (1.0 / shape)
    d = shape - 1.0 / 3.0
    c = 1.0 / math.sqrt(9.0 * d)
    while True:
        z = Normal().sample(rng)  # Box-Muller, defined above
        v = (1.0 + c * z) ** 3
        if v <= 0.0:
            continue
        u = rng.random()
        if u < 1.0 - 0.0331 * z**4:
            return d * v
        if u > 0.0 and math.log(u) < 0.5 * z * z + d * (1.0 - v + math.log(v)):
            return d * v


@dataclass(frozen=True)
class Beta:
    """Beta(alpha, beta) on [0, 1]: pdf x^(a-1) (1-x)^(b-1) / B(a, b).

    The prior conjugate to Bernoulli/Binomial likelihoods -- which is why
    it matters in ML.  CDF via the regularised incomplete beta above.
    Sampling uses the Gamma-ratio identity: if X ~ Gamma(a), Y ~ Gamma(b)
    independently then X / (X + Y) ~ Beta(a, b).  A slower bisection
    inverse-CDF sampler is kept as ``sample_inverse_cdf`` for comparison.
    """

    alpha: float
    beta: float

    def __post_init__(self) -> None:
        if not self.alpha > 0.0 or not self.beta > 0.0:
            raise ValueError(
                f"alpha and beta must be > 0, got {self.alpha!r}, {self.beta!r}"
            )

    @property
    def _log_norm(self) -> float:
        # log B(a, b) = lgamma(a) + lgamma(b) - lgamma(a + b)
        return (
            math.lgamma(self.alpha)
            + math.lgamma(self.beta)
            - math.lgamma(self.alpha + self.beta)
        )

    def log_pdf(self, x: float) -> float:
        if x < 0.0 or x > 1.0:
            return -math.inf
        if x == 0.0:
            if self.alpha < 1.0:
                return math.inf
            return -self._log_norm if self.alpha == 1.0 else -math.inf
        if x == 1.0:
            if self.beta < 1.0:
                return math.inf
            return -self._log_norm if self.beta == 1.0 else -math.inf
        return (
            (self.alpha - 1.0) * math.log(x)
            + (self.beta - 1.0) * math.log1p(-x)
            - self._log_norm
        )

    def pdf(self, x: float) -> float:
        log_p = self.log_pdf(x)
        if log_p == -math.inf:
            return 0.0
        if log_p == math.inf:
            return math.inf
        return math.exp(log_p)

    def cdf(self, x: float) -> float:
        return regularized_incomplete_beta(x, self.alpha, self.beta)

    @property
    def mean(self) -> float:
        return self.alpha / (self.alpha + self.beta)

    @property
    def var(self) -> float:
        a, b = self.alpha, self.beta
        return a * b / ((a + b) ** 2 * (a + b + 1.0))

    @property
    def std(self) -> float:
        return math.sqrt(self.var)

    def entropy(self) -> float:
        """Differential entropy in nats (closed form via digamma)."""
        a, b = self.alpha, self.beta
        return (
            self._log_norm
            - (a - 1.0) * digamma(a)
            - (b - 1.0) * digamma(b)
            + (a + b - 2.0) * digamma(a + b)
        )

    def sample(self, rng: random.Random) -> float:
        x = gamma_sample(rng, self.alpha)
        y = gamma_sample(rng, self.beta)
        return x / (x + y)

    def sample_inverse_cdf(self, rng: random.Random) -> float:
        # Inverse CDF by bisection on [0, 1]: find x with F(x) = U.
        # Exact but ~80 CDF evaluations per draw -- hence the Gamma ratio.
        u = rng.random()
        lo, hi = 0.0, 1.0
        for _ in range(80):
            mid = 0.5 * (lo + hi)
            if self.cdf(mid) < u:
                lo = mid
            else:
                hi = mid
        return 0.5 * (lo + hi)
