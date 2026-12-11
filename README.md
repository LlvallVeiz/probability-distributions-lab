# probability-distributions-lab

Seven probability distributions implemented from first principles in
Python 3 (**standard library only**, no NumPy/SciPy): Bernoulli,
Binomial, Poisson, Uniform, Normal, Exponential and Beta — each with
pmf/pdf, numerically stable log-pdf, cdf, analytic mean/variance,
entropy, and seeded sampling — plus discrete entropy, cross-entropy,
and KL divergence (discrete and closed-form Normal).

These are the distributions ML is built from: Bernoulli is binary
classification, Beta is its conjugate prior, Normal is the Gaussian
likelihood / VAE latent, and cross-entropy loss is H(p, q) = H(p) +
KL(p‖q). This lab derives all of it instead of calling `scipy.stats`.

## Theory in one page

| distribution | pmf / pdf | mean | var | sampler |
|---|---|---|---|---|
| Bernoulli(p) | p^k (1−p)^(1−k) | p | p(1−p) | inverse CDF |
| Binomial(n, p) | C(n,k) p^k (1−p)^(n−k) | np | np(1−p) | inverse CDF (walk pmf) |
| Poisson(λ) | e^(−λ) λ^k / k! | λ | λ | Knuth product-of-uniforms |
| Uniform(a, b) | 1/(b−a) on [a, b] | (a+b)/2 | (b−a)²/12 | inverse CDF |
| Normal(μ, σ) | e^(−(x−μ)²/2σ²) / (σ√2π) | μ | σ² | Box–Muller |
| Exponential(rate) | rate·e^(−rate·x), x ≥ 0 | 1/rate | 1/rate² | inverse CDF −ln(1−U)/rate |
| Beta(α, β) | x^(α−1)(1−x)^(β−1) / B(α,β) | α/(α+β) | αβ/((α+β)²(α+β+1)) | Gamma ratio X/(X+Y) |

Three numerical ideas carry the implementation:

1. **Log-pdf first.** Factorials overflow (`1000!` is not a float), but
   `lgamma(1001) ≈ 5905` is fine — so Binomial/Poisson/Beta compute the
   log-pmf with `math.lgamma` and exponentiate. The same trick keeps
   `Normal().log_pdf(40) = −800.92` finite where the pdf underflows to
   exactly 0.0. This is why ML losses are computed in log space.
2. **Inverse CDF + Box–Muller generate everything.** If U ~ Uniform(0,1)
   then F⁻¹(U) ~ F. Closed-form inverses give Uniform/Exponential/
   Bernoulli; discrete distributions walk their cumulative pmf; Beta
   also ships a bisection inverse-CDF sampler next to the faster
   Marsaglia–Tsang Gamma-ratio one. Normal has no closed-form inverse,
   so Box–Muller turns two uniforms into two Normals in polar form.
3. **Some CDFs are special functions.** Φ(z) = ½(1 + erf(z/√2)) is the
   *definition* of erf, and the Beta CDF is the regularised incomplete
   beta — implemented here with its continued fraction (plus the
   symmetry I_x(a,b) = 1 − I_{1−x}(b,a)). Beta entropy needs digamma
   ψ = (log Γ)′, implemented by recurrence + asymptotic series.
   `math.erf`/`math.lgamma` themselves are the only stdlib primitives
   taken as given; see `docs/RESEARCH.md` for why.

Entropy/KL: H(p) = −Σ p log p, KL(p‖q) = Σ p log(p/q) ≥ 0 with equality
iff p = q, asymmetric, and infinite when q assigns 0 to a possible
outcome. `kl_normal` is the closed form VAEs regularise with.

## Run it

Requires Python ≥ 3.10. No dependencies, nothing to install.

```sh
python3 -m probability_distributions_lab            # CLI demo (seed 42)
python3 -m probability_distributions_lab --seed 7 --samples 5000
python3 examples/demo.py                           # same demo, via examples/
python3 -m unittest discover -s tests -v           # 28 tests
```

## Example output

Real captured run (`examples/output.txt`, default arguments — analytic
moments vs 20,000 seeded draws each):

```
probability-distributions-lab -- analytic vs empirical moments
seed=42  samples per distribution=20000

distribution               mean (exact) mean (sample)  var (exact) var (sample)
-------------------------------------------------------------------------------
Bernoulli(p=0.3)               0.300000      0.297200     0.210000     0.208872
Binomial(n=10, p=0.5)          5.000000      5.004350     2.500000     2.503731
Poisson(lam=3)                 3.000000      2.998250     3.000000     3.004247
Uniform(2, 5)                  3.500000      3.504102     0.750000     0.750486
Normal(mu=1, sigma=2)          1.000000      0.988650     4.000000     3.987685
Exponential(rate=2)            0.500000      0.501304     0.250000     0.247438
Beta(alpha=2, beta=5)          0.285714      0.287872     0.025510     0.025627

headline values (hand-checkable):
  Binomial(10, 0.5) P(X=5) = 0.24609375   (252/1024 = 0.24609375)
  Poisson(3) P(X=2)        = 0.22404181   (e^-3 * 9/2)
  Normal(0, 1) pdf(0)      = 0.39894228   (1/sqrt(2pi))
  Normal(0, 1) cdf(1)      = 0.84134475
  Beta(2, 5) pdf(0.5)      = 0.93750000   (30*x*(1-x)^4)
  Binomial(1000, 0.5) log P(X=500) = -3.679919  (factorials would overflow; lgamma does not)

entropy / KL (nats):
  H(fair coin)             = 0.69314718   (ln 2)
  H(Bernoulli(0.3))        = 0.61086430
  h(Normal(0, 1))          = 1.41893853   (0.5 ln(2 pi e))
  KL(p || p)               = 0.00000000
  KL([.5,.5] || [.25,.75]) = 0.14384104
  KL(N(0,1) || N(1,1))     = 0.50000000   (= 1/2)

law of large numbers -- Normal(1, 2) sample mean, one seeded stream:
  n=    10  mean=1.570574  |error|=0.570574   (sigma/sqrt(n) = 0.632456)
  n=   100  mean=0.770635  |error|=0.229365   (sigma/sqrt(n) = 0.200000)
  n=  1000  mean=0.956064  |error|=0.043936   (sigma/sqrt(n) = 0.063246)
  n= 10000  mean=1.006139  |error|=0.006139   (sigma/sqrt(n) = 0.020000)
  n= 100000  mean=1.002945  |error|=0.002945   (sigma/sqrt(n) = 0.006325)
```

## Use as a library

```python
import random
from probability_distributions_lab import Binomial, Normal, Beta, kl_normal

Binomial(10, 0.5).pmf(5)          # 0.24609375  (= 252/1024)
Normal(1.0, 2.0).cdf(1.0)         # 0.5
Beta(2.0, 5.0).mean               # 0.285714... (= 2/7)
kl_normal(0.0, 1.0, 1.0, 1.0)     # 0.5
rng = random.Random(42)
Normal().sample(rng)              # seeded, reproducible
```

## Layout

```
probability_distributions_lab/
  discrete.py     Bernoulli, Binomial, Poisson
  continuous.py   Uniform, Normal, Exponential, Beta, digamma, gamma_sample
  sampling.py     Box-Muller, inverse CDF, empirical moments, LLN table
  information.py  entropy, cross-entropy, KL (discrete + Normal)
  cli.py          analytic-vs-empirical demo
tests/            28 unittest tests, hand-computed expected values
examples/         demo.py + captured output.txt
docs/RESEARCH.md  sources, algorithm provenance, limitations
```

## Tests

Expected values are computed by hand, not copied from the code:
Binomial(10, 0.5) P(X=5) = 252/1024 = 0.24609375; Normal pdf at the mean
= 1/(σ√2π); Φ(1) = 0.8413447460685429; Poisson(3) P(X=2) = e⁻³·9/2;
Beta(2,5) pdf(0.5) = 0.9375 with B(2,5) = 1/30; Beta CDF closed forms
(x, x², 1−(1−x)³); ψ(1) = −γ; KL(p‖p) = 0; KL(N(0,1)‖N(1,1)) = ½;
H(fair coin) = ln 2. Sampling tests are seeded, so they are exact
regression checks rather than flaky statistical ones.

## Limitations

- Binomial/Poisson CDFs sum the pmf directly (O(n)/O(k)) — exact and
  clear; production code uses incomplete beta/gamma functions.
- Poisson sampling is Knuth's O(λ) algorithm; `exp(−λ)` underflows for
  λ ≳ 745.
- Differential entropy can be negative (e.g. Uniform on [0, ½] gives
  −ln 2) — correct, it is not a bit count.
- `math.erf`, `math.lgamma` and `random.Random` are stdlib primitives
  taken as given (documented in `docs/RESEARCH.md`); everything else is
  derived here. Pure Python, clarity over speed.

## References

Bishop, *Pattern Recognition and Machine Learning* (2006), ch. 2;
Murphy, *Probabilistic Machine Learning: An Introduction* (2022),
§2.6/§3.4; NIST/SEMATECH e-Handbook; Numerical Recipes §6.4 (incomplete
beta); DLMF §5.11/§8.17; Box & Muller (1958); Marsaglia & Tsang (2000);
Knuth, TAOCP Vol. 2 §3.4.1; Cover & Thomas (2006), ch. 2. Full titles
and URLs in [`docs/RESEARCH.md`](docs/RESEARCH.md).

## License

MIT — see `LICENSE`.
