"""Sampling (seeded, reproducible) and information-theory identities."""

import math
import random
import unittest

from probability_distributions_lab import (
    Beta,
    Binomial,
    Exponential,
    Normal,
    box_muller_pair,
    cross_entropy_discrete,
    draw_many,
    empirical_moments,
    entropy_discrete,
    gamma_sample,
    inverse_cdf_exponential,
    inverse_cdf_uniform,
    kl_divergence_discrete,
    kl_normal,
    lln_table,
)


class TestInformation(unittest.TestCase):
    def test_entropy(self):
        self.assertAlmostEqual(entropy_discrete([0.5, 0.5]), math.log(2), places=12)
        self.assertAlmostEqual(entropy_discrete([0.5, 0.5], base=2), 1.0, places=12)
        self.assertEqual(entropy_discrete([1.0, 0.0]), 0.0)
        with self.assertRaises(ValueError):
            entropy_discrete([0.5, 0.4])  # does not sum to 1

    def test_kl_identities(self):
        p, q = [0.5, 0.5], [0.25, 0.75]
        self.assertEqual(kl_divergence_discrete(p, p), 0.0)  # KL(p||p) = 0
        # Hand value: 0.5 ln(0.5/0.25) + 0.5 ln(0.5/0.75).
        expected = 0.5 * math.log(2) + 0.5 * math.log(2 / 3)
        self.assertAlmostEqual(kl_divergence_discrete(p, q), expected, places=12)
        self.assertGreater(kl_divergence_discrete(p, q), 0.0)
        # Asymmetry: KL(p||q) != KL(q||p) in general.
        self.assertNotAlmostEqual(
            kl_divergence_discrete(p, q), kl_divergence_discrete(q, p), places=6
        )
        # q = 0 where p > 0 costs infinity.
        self.assertEqual(kl_divergence_discrete([0.5, 0.5], [1.0, 0.0]), math.inf)
        # H(p, q) = H(p) + KL(p||q).
        self.assertAlmostEqual(
            cross_entropy_discrete(p, q),
            entropy_discrete(p) + kl_divergence_discrete(p, q),
            places=12,
        )

    def test_kl_normal(self):
        self.assertEqual(kl_normal(0.0, 1.0, 0.0, 1.0), 0.0)
        self.assertAlmostEqual(kl_normal(0.0, 1.0, 1.0, 1.0), 0.5, places=12)  # mu^2/2
        # VAE form KL(N(mu, sigma^2) || N(0,1)) = 0.5 (mu^2 + sigma^2 - 1 - log sigma^2).
        mu, sigma = 0.7, 1.3
        expected = 0.5 * (mu**2 + sigma**2 - 1 - math.log(sigma**2))
        self.assertAlmostEqual(kl_normal(mu, sigma, 0.0, 1.0), expected, places=12)


class TestSampling(unittest.TestCase):
    def test_inverse_cdf_exact_points(self):
        self.assertAlmostEqual(inverse_cdf_exponential(0.5, 2.0), math.log(2) / 2, places=12)
        self.assertEqual(inverse_cdf_exponential(0.0, 2.0), 0.0)
        self.assertAlmostEqual(inverse_cdf_uniform(0.25, 2.0, 5.0), 2.75)
        with self.assertRaises(ValueError):
            inverse_cdf_exponential(1.0, 2.0)

    def test_seeded_reproducibility(self):
        a = draw_many(Normal(1.0, 2.0).sample, 100, seed=42)
        b = draw_many(Normal(1.0, 2.0).sample, 100, seed=42)
        self.assertEqual(a, b)
        self.assertNotEqual(a, draw_many(Normal(1.0, 2.0).sample, 100, seed=43))

    def test_box_muller_moments(self):
        rng = random.Random(123)
        draws = []
        for _ in range(10000):
            draws.extend(box_muller_pair(rng))
        mean, var = empirical_moments(draws)
        self.assertAlmostEqual(mean, 0.0, delta=0.03)
        self.assertAlmostEqual(var, 1.0, delta=0.04)

    def test_empirical_moments_converge(self):
        # Seeded, so these are exact regression values with loose deltas
        # (~4 standard errors) rather than flaky statistical tests.
        cases = [
            (Binomial(10, 0.5), 5.0, 2.5),
            (Exponential(2.0), 0.5, 0.25),
            (Beta(2.0, 5.0), 2 / 7, 10 / (49 * 8)),
        ]
        for dist, mean, var in cases:
            emp_mean, emp_var = empirical_moments(draw_many(dist.sample, 20000, seed=42))
            self.assertAlmostEqual(emp_mean, mean, delta=5 * math.sqrt(var / 20000))
            self.assertAlmostEqual(emp_var, var, delta=0.15 * var + 0.01)

    def test_gamma_sampler_moments(self):
        # Gamma(shape=3, scale=1): mean = var = 3, including shape < 1 boost.
        rng = random.Random(9)
        mean, var = empirical_moments([gamma_sample(rng, 3.0) for _ in range(20000)])
        self.assertAlmostEqual(mean, 3.0, delta=0.08)
        self.assertAlmostEqual(var, 3.0, delta=0.2)
        rng = random.Random(9)
        mean_small, _ = empirical_moments([gamma_sample(rng, 0.5) for _ in range(20000)])
        self.assertAlmostEqual(mean_small, 0.5, delta=0.04)
        # The slow bisection inverse-CDF Beta sampler agrees in support.
        draws = draw_many(Beta(2.0, 5.0).sample_inverse_cdf, 200, seed=3)
        self.assertTrue(all(0.0 <= x <= 1.0 for x in draws))

    def test_beta_samples_in_support(self):
        draws = draw_many(Beta(0.5, 0.5).sample, 500, seed=1)
        self.assertTrue(all(0.0 <= x <= 1.0 for x in draws))

    def test_lln_table(self):
        rows = lln_table(Normal(1.0, 2.0).sample, 1.0, [10, 1000, 100000], seed=42)
        self.assertEqual([n for n, _, _ in rows], [10, 1000, 100000])
        # At n=100k the error must be a few sigma/sqrt(n) = 0.0063 at most.
        self.assertLess(rows[-1][2], 0.02)


if __name__ == "__main__":
    unittest.main()
