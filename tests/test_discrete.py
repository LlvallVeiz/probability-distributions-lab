"""Hand-computed values for the discrete distributions."""

import math
import random
import unittest

from probability_distributions_lab import Bernoulli, Binomial, Poisson


class TestBernoulli(unittest.TestCase):
    def test_pmf_cdf(self):
        d = Bernoulli(0.3)
        self.assertAlmostEqual(d.pmf(1), 0.3)
        self.assertAlmostEqual(d.pmf(0), 0.7)
        self.assertEqual(d.pmf(2), 0.0)
        self.assertAlmostEqual(d.cdf(0), 0.7)
        self.assertEqual(d.cdf(-1), 0.0)
        self.assertEqual(d.cdf(1), 1.0)

    def test_moments_entropy(self):
        d = Bernoulli(0.3)
        self.assertAlmostEqual(d.mean, 0.3)
        self.assertAlmostEqual(d.var, 0.21)  # p(1-p) = 0.3*0.7
        expected = -(0.3 * math.log(0.3) + 0.7 * math.log(0.7))
        self.assertAlmostEqual(d.entropy(), expected, places=12)
        self.assertAlmostEqual(Bernoulli(0.5).entropy(), math.log(2), places=12)
        self.assertEqual(Bernoulli(0.0).entropy(), 0.0)  # 0 log 0 = 0

    def test_validation_and_log_pmf(self):
        with self.assertRaises(ValueError):
            Bernoulli(1.5)
        self.assertEqual(Bernoulli(0.0).log_pmf(1), -math.inf)
        self.assertAlmostEqual(Bernoulli(0.3).log_pmf(1), math.log(0.3))


class TestBinomial(unittest.TestCase):
    def test_hand_computed_pmf(self):
        d = Binomial(10, 0.5)
        # C(10,5) = 252, 2^10 = 1024.
        self.assertAlmostEqual(d.pmf(5), 252 / 1024, places=12)
        self.assertAlmostEqual(d.pmf(5), 0.24609375, places=12)
        self.assertAlmostEqual(d.pmf(0), 1 / 1024, places=12)
        self.assertAlmostEqual(d.cdf(0), 1 / 1024, places=12)
        self.assertAlmostEqual(sum(d.pmf(k) for k in range(11)), 1.0, places=12)
        self.assertAlmostEqual(d.cdf(10), 1.0, places=12)

    def test_moments_and_edges(self):
        d = Binomial(10, 0.5)
        self.assertAlmostEqual(d.mean, 5.0)
        self.assertAlmostEqual(d.var, 2.5)
        self.assertEqual(Binomial(5, 0.0).pmf(0), 1.0)
        self.assertEqual(Binomial(5, 1.0).pmf(5), 1.0)
        self.assertEqual(d.pmf(11), 0.0)
        with self.assertRaises(ValueError):
            Binomial(-1, 0.5)

    def test_log_pmf_survives_large_n(self):
        # 1000! overflows a float; the lgamma log-pmf must stay finite and
        # match the local-normal value ~1/sqrt(2 pi * 250) = 0.025231...
        d = Binomial(1000, 0.5)
        self.assertTrue(math.isfinite(d.log_pmf(500)))
        self.assertAlmostEqual(d.pmf(500), 0.0252250181783608, places=9)
        self.assertAlmostEqual(math.exp(d.log_pmf(500)), d.pmf(500), places=15)


class TestPoisson(unittest.TestCase):
    def test_hand_computed_pmf(self):
        d = Poisson(3.0)
        self.assertAlmostEqual(d.pmf(0), math.exp(-3), places=12)
        self.assertAlmostEqual(d.pmf(2), math.exp(-3) * 9 / 2, places=12)  # 3^2/2!
        self.assertAlmostEqual(d.cdf(0), math.exp(-3), places=12)
        self.assertAlmostEqual(sum(d.pmf(k) for k in range(60)), 1.0, places=10)

    def test_moments_and_validation(self):
        d = Poisson(3.0)
        self.assertEqual(d.mean, 3.0)
        self.assertEqual(d.var, 3.0)  # mean == var is the Poisson signature
        self.assertEqual(d.pmf(-1), 0.0)
        with self.assertRaises(ValueError):
            Poisson(0.0)

    def test_seeded_sample_mean(self):
        rng = random.Random(7)
        draws = [Poisson(3.0).sample(rng) for _ in range(20000)]
        self.assertAlmostEqual(sum(draws) / len(draws), 3.0, delta=0.06)


if __name__ == "__main__":
    unittest.main()
