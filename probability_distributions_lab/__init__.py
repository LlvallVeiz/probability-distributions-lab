"""Probability distributions from first principles (stdlib only).

Bernoulli, Binomial, Poisson, Uniform, Normal, Exponential and Beta --
pmf/pdf, log-pdf, cdf, analytic moments, entropy, seeded sampling
(inverse CDF / Box-Muller) -- plus discrete entropy, cross-entropy and
KL divergence (discrete and closed-form Normal).
"""

from .continuous import Beta, Exponential, Normal, Uniform, digamma, gamma_sample
from .discrete import Bernoulli, Binomial, Poisson
from .information import (
    cross_entropy_discrete,
    entropy_discrete,
    kl_divergence_discrete,
    kl_normal,
)
from .sampling import (
    box_muller_pair,
    draw_many,
    empirical_moments,
    inverse_cdf_exponential,
    inverse_cdf_uniform,
    lln_table,
)

__all__ = [
    "Bernoulli",
    "Beta",
    "Binomial",
    "Exponential",
    "Normal",
    "Poisson",
    "Uniform",
    "box_muller_pair",
    "cross_entropy_discrete",
    "digamma",
    "draw_many",
    "empirical_moments",
    "entropy_discrete",
    "gamma_sample",
    "inverse_cdf_exponential",
    "inverse_cdf_uniform",
    "kl_divergence_discrete",
    "kl_normal",
    "lln_table",
]

__version__ = "0.1.0"
