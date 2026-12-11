"""Hand-computed values for the continuous distributions."""

import math
import unittest

from probability_distributions_lab import Beta, Exponential, Normal, Uniform, digamma


class TestUniform(unittest.TestCase):
    def test_values(self):
        d = Uniform(2.0, 5.0)
        self.assertAlmostEqual(d.pdf(3.0), 1 / 3)
        self.assertEqual(d.pdf(6.0), 0.0)
        self.assertAlmostEqual(d.cdf(3.5), 0.5)
        self.assertEqual(d.cdf(2.0), 0.0)
        self.assertEqual(d.cdf(5.0), 1.0)
        self.assertAlmostEqual(d.mean, 3.5)
        self.assertAlmostEqual(d.var, 0.75)  # (b-a)^2/12 = 9/12
        self.assertAlmostEqual(d.entropy(), math.log(3))
        with self.assertRaises(ValueError):
            Uniform(5.0, 5.0)


class TestNormal(unittest.TestCase):
    def test_pdf_at_mean(self):
        self.assertAlmostEqual(Normal().pdf(0.0), 1 / math.sqrt(2 * math.pi), places=12)
        self.assertAlmostEqual(Normal().pdf(0.0), 0.3989422804014327, places=12)
        # Doubling sigma halves the peak.
        self.assertAlmostEqual(Normal(1.0, 2.0).pdf(1.0), 0.5 / math.sqrt(2 * math.pi), places=12)

    def test_cdf(self):
        self.assertAlmostEqual(Normal().cdf(0.0), 0.5, places=12)
        self.assertAlmostEqual(Normal().cdf(1.0), 0.8413447460685429, places=12)
        self.assertAlmostEqual(Normal().cdf(-1.0), 1 - 0.8413447460685429, places=12)
        self.assertAlmostEqual(Normal(1.0, 2.0).cdf(1.0), 0.5, places=12)

    def test_log_pdf_entropy_moments(self):
        d = Normal(1.0, 2.0)
        self.assertAlmostEqual(d.log_pdf(1.0), math.log(d.pdf(1.0)), places=12)
        # Far tail: pdf underflows to 0, log-pdf stays finite and exact.
        self.assertEqual(Normal().pdf(40.0), 0.0)
        self.assertAlmostEqual(
            Normal().log_pdf(40.0), -800 - 0.5 * math.log(2 * math.pi), places=9
        )
        self.assertAlmostEqual(Normal().entropy(), 0.5 * math.log(2 * math.pi * math.e), places=12)
        self.assertEqual((d.mean, d.var, d.std), (1.0, 4.0, 2.0))
        with self.assertRaises(ValueError):
            Normal(0.0, 0.0)


class TestExponential(unittest.TestCase):
    def test_values(self):
        d = Exponential(2.0)
        self.assertAlmostEqual(d.pdf(0.0), 2.0)
        self.assertEqual(d.pdf(-1.0), 0.0)
        self.assertAlmostEqual(d.cdf(math.log(2) / 2), 0.5, places=12)  # median ln2/rate
        self.assertAlmostEqual(d.mean, 0.5)
        self.assertAlmostEqual(d.var, 0.25)
        self.assertAlmostEqual(d.entropy(), 1 - math.log(2), places=12)
        self.assertAlmostEqual(d.log_pdf(0.5), math.log(2) - 1.0, places=12)
        with self.assertRaises(ValueError):
            Exponential(0.0)


class TestBeta(unittest.TestCase):
    def test_pdf_hand_computed(self):
        # B(2,5) = 1! 4! / 6! = 24/720 = 1/30, so pdf(x) = 30 x (1-x)^4.
        d = Beta(2.0, 5.0)
        self.assertAlmostEqual(d.pdf(0.5), 30 * 0.5 * 0.5**4, places=12)
        self.assertAlmostEqual(d.pdf(0.5), 0.9375, places=12)
        self.assertEqual(d.pdf(-0.1), 0.0)
        self.assertAlmostEqual(Beta(1.0, 1.0).pdf(0.37), 1.0, places=12)  # = Uniform(0,1)

    def test_moments(self):
        d = Beta(2.0, 5.0)
        self.assertAlmostEqual(d.mean, 2 / 7, places=12)
        self.assertAlmostEqual(d.var, 10 / (49 * 8), places=12)  # ab/((a+b)^2 (a+b+1))

    def test_cdf_closed_forms(self):
        # Beta(1,1): F(x)=x.  Beta(2,1): F(x)=x^2.  Beta(1,3): F(x)=1-(1-x)^3.
        self.assertAlmostEqual(Beta(1.0, 1.0).cdf(0.37), 0.37, places=10)
        self.assertAlmostEqual(Beta(2.0, 1.0).cdf(0.6), 0.36, places=10)
        self.assertAlmostEqual(Beta(1.0, 3.0).cdf(0.4), 1 - 0.6**3, places=10)
        self.assertEqual(Beta(2.0, 5.0).cdf(0.0), 0.0)
        self.assertEqual(Beta(2.0, 5.0).cdf(1.0), 1.0)
        # CDF is the integral of the pdf: coarse trapezoid cross-check.
        d, steps = Beta(2.0, 5.0), 20000
        area = sum(d.pdf((i + 0.5) / steps) for i in range(steps)) / steps
        self.assertAlmostEqual(area, 1.0, delta=1e-6)

    def test_entropy_and_digamma(self):
        gamma = 0.5772156649015329  # Euler-Mascheroni
        self.assertAlmostEqual(digamma(1.0), -gamma, places=10)
        self.assertAlmostEqual(digamma(0.5), -gamma - 2 * math.log(2), places=10)
        self.assertAlmostEqual(Beta(1.0, 1.0).entropy(), 0.0, places=10)  # uniform on [0,1]
        with self.assertRaises(ValueError):
            Beta(0.0, 1.0)


if __name__ == "__main__":
    unittest.main()
