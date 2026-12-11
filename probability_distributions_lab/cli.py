"""CLI demo: analytic moments vs seeded empirical moments, plus the
headline probabilities / entropies / KL values the tests pin down.

    python3 -m probability_distributions_lab [--seed 42] [--samples 20000]
"""

from __future__ import annotations

import argparse
import math
from typing import List, Sequence, Tuple

from .continuous import Beta, Exponential, Normal, Uniform
from .discrete import Bernoulli, Binomial, Poisson
from .information import entropy_discrete, kl_divergence_discrete, kl_normal
from .sampling import draw_many, empirical_moments, lln_table


def _distributions() -> List[Tuple[str, object]]:
    return [
        ("Bernoulli(p=0.3)", Bernoulli(0.3)),
        ("Binomial(n=10, p=0.5)", Binomial(10, 0.5)),
        ("Poisson(lam=3)", Poisson(3.0)),
        ("Uniform(2, 5)", Uniform(2.0, 5.0)),
        ("Normal(mu=1, sigma=2)", Normal(1.0, 2.0)),
        ("Exponential(rate=2)", Exponential(2.0)),
        ("Beta(alpha=2, beta=5)", Beta(2.0, 5.0)),
    ]


def run(seed: int = 42, samples: int = 20000) -> str:
    lines: List[str] = []
    lines.append("probability-distributions-lab -- analytic vs empirical moments")
    lines.append(f"seed={seed}  samples per distribution={samples}")
    lines.append("")
    header = (
        f"{'distribution':<26} {'mean (exact)':>12} {'mean (sample)':>13} "
        f"{'var (exact)':>12} {'var (sample)':>12}"
    )
    lines.append(header)
    lines.append("-" * len(header))
    for name, dist in _distributions():
        draws = draw_many(dist.sample, samples, seed)  # type: ignore[attr-defined]
        emp_mean, emp_var = empirical_moments(draws)
        lines.append(
            f"{name:<26} {dist.mean:>12.6f} {emp_mean:>13.6f} "  # type: ignore[attr-defined]
            f"{dist.var:>12.6f} {emp_var:>12.6f}"  # type: ignore[attr-defined]
        )

    lines.append("")
    lines.append("headline values (hand-checkable):")
    binom = Binomial(10, 0.5)
    lines.append(
        f"  Binomial(10, 0.5) P(X=5) = {binom.pmf(5):.8f}   (252/1024 = {252/1024:.8f})"
    )
    lines.append(f"  Poisson(3) P(X=2)        = {Poisson(3.0).pmf(2):.8f}   (e^-3 * 9/2)")
    lines.append(
        f"  Normal(0, 1) pdf(0)      = {Normal().pdf(0.0):.8f}   (1/sqrt(2pi))"
    )
    lines.append(f"  Normal(0, 1) cdf(1)      = {Normal().cdf(1.0):.8f}")
    lines.append(f"  Beta(2, 5) pdf(0.5)      = {Beta(2.0, 5.0).pdf(0.5):.8f}   (30*x*(1-x)^4)")
    lines.append(
        f"  Binomial(1000, 0.5) log P(X=500) = {Binomial(1000, 0.5).log_pmf(500):.6f}"
        "  (factorials would overflow; lgamma does not)"
    )

    lines.append("")
    lines.append("entropy / KL (nats):")
    lines.append(f"  H(fair coin)             = {entropy_discrete([0.5, 0.5]):.8f}   (ln 2)")
    lines.append(f"  H(Bernoulli(0.3))        = {Bernoulli(0.3).entropy():.8f}")
    lines.append(f"  h(Normal(0, 1))          = {Normal().entropy():.8f}   (0.5 ln(2 pi e))")
    p, q = [0.5, 0.5], [0.25, 0.75]
    lines.append(f"  KL(p || p)               = {kl_divergence_discrete(p, p):.8f}")
    lines.append(f"  KL([.5,.5] || [.25,.75]) = {kl_divergence_discrete(p, q):.8f}")
    lines.append(f"  KL(N(0,1) || N(1,1))     = {kl_normal(0.0, 1.0, 1.0, 1.0):.8f}   (= 1/2)")

    lines.append("")
    lines.append("law of large numbers -- Normal(1, 2) sample mean, one seeded stream:")
    for n, mean, err in lln_table(Normal(1.0, 2.0).sample, 1.0,
                                  [10, 100, 1000, 10000, 100000], seed):
        lines.append(f"  n={n:>6}  mean={mean:.6f}  |error|={err:.6f}"
                     f"   (sigma/sqrt(n) = {2.0 / math.sqrt(n):.6f})")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="probability-distributions-lab",
        description="Analytic vs seeded empirical moments for seven distributions.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--samples", type=int, default=20000)
    args = parser.parse_args(argv)
    print(run(seed=args.seed, samples=args.samples))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
