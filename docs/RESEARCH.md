# Research notes

Why these seven distributions, and where each formula/algorithm in the
code comes from. Everything here is implemented from the definitions in
`probability_distributions_lab/`; the only stdlib primitives taken as
given are `math.erf`, `math.lgamma`, elementary `math` functions, and
`random.Random` (Mersenne Twister uniforms) -- see "What is *not* from
scratch" below.

## The distributions and their ML roles

- **Bernoulli(p)** -- one binary outcome. The output distribution of
  binary classification; its log-likelihood is binary cross-entropy.
  Bishop treats it (and its conjugate Beta prior) in PRML §2.1.
- **Binomial(n, p)** -- successes in n Bernoulli trials. Count data,
  A/B-test conversions. Log-pmf via `lgamma` because C(1000, 500) and
  1000! overflow float64 while `lgamma(1001) ≈ 5905` does not.
- **Poisson(λ)** -- event counts in a window; mean = variance = λ is its
  signature. Count regression, queueing, spike trains. Knuth's
  product-of-uniforms sampler is TAOCP Vol. 2, §3.4.1.
- **Uniform(a, b)** -- the base randomness every other sampler is built
  from (inverse CDF), and the maximum-entropy distribution on a bounded
  interval.
- **Normal(μ, σ²)** -- CLT limit, Gaussian likelihoods, weight init,
  VAE latents. CDF has no elementary form; Φ(z) = ½(1 + erf(z/√2)) is
  the definition of erf. Sampling by Box–Muller (1958): polar transform
  of two uniforms.
- **Exponential(rate)** -- waiting times, memoryless; inverse CDF is the
  textbook closed form x = −ln(1−U)/rate. Its median ln2/rate is a test.
- **Beta(α, β)** -- distribution over probabilities in [0, 1]; conjugate
  prior for Bernoulli/Binomial (PRML §2.1.1, Murphy PML1 §3.4). CDF is
  the regularised incomplete beta I_x(α, β), evaluated by the continued
  fraction of Numerical Recipes (`betacf`, §6.4) with the symmetry
  I_x(a,b) = 1 − I_{1−x}(b,a) for fast convergence. Entropy needs the
  digamma function ψ = (log Γ)′, implemented by recurrence
  ψ(x) = ψ(x+1) − 1/x plus the Bernoulli-number asymptotic series
  (DLMF §5.11). Sampling uses X/(X+Y) with X, Y Gamma draws
  (Marsaglia–Tsang rejection sampler, 2000); a bisection inverse-CDF
  sampler is kept for comparison.

## Entropy, cross-entropy, KL

H(p) = −Σ p log p, H(p, q) = −Σ p log q, KL(p‖q) = Σ p log(p/q), with
H(p, q) = H(p) + KL(p‖q) -- so minimising cross-entropy loss over q is
minimising KL to the label distribution (Cover & Thomas, ch. 2; Murphy
PML1 §2.6). KL is asymmetric and infinite when q_i = 0 < p_i, which is
why epsilon floors / label smoothing exist in practice. The Normal
closed form KL(N(μ_p,σ_p²)‖N(μ_q,σ_q²)) = log(σ_q/σ_p) +
(σ_p² + (μ_p−μ_q)²)/(2σ_q²) − ½ is the VAE regulariser when q = N(0, 1);
the tests pin KL(N(0,1)‖N(1,1)) = ½ and the VAE form.

## Moments: analytic vs empirical

Each class exposes exact `mean`/`var`; `sampling.lln_table` shows one
seeded stream's sample mean converging at the σ/√n rate (law of large
numbers + standard error). The CLI compares both at n = 20,000 with
seed 42 so the numbers in `examples/output.txt` are reproducible
exactly, not illustrative.

## What is *not* from scratch (and why)

- `math.erf`, `math.lgamma` -- special functions whose machine-precision
  implementations are numerical-analysis projects of their own; the lab
  derives everything around them and says so in the module docstrings.
- `random.Random` -- Mersenne Twister uniform generator. Building a PRNG
  is a different lab; every sampler here transforms its uniforms.
- No NumPy/SciPy anywhere: `scipy.stats` would make this a wrapper, not
  a lab.

## Limitations

- Binomial/Poisson CDFs sum the pmf directly: exact and clear, O(n) /
  O(k); production code uses the incomplete beta/gamma instead.
- Poisson sampling (Knuth) is O(λ) uniforms and `exp(−λ)` underflows
  for λ ≳ 745; fine for lab rates, not for λ = 10⁶.
- Beta pdf at the endpoints follows the α, β < 1 / = 1 / > 1 cases
  explicitly; differential entropy can be negative (that is correct,
  not a bug -- it is not a count of bits).
- Single-threaded pure Python: clarity over speed.

## References

1. C. M. Bishop, *Pattern Recognition and Machine Learning*, Springer,
   2006 -- ch. 2 (Bernoulli, Beta, Binomial, Gaussian).
   https://www.microsoft.com/en-us/research/publication/pattern-recognition-machine-learning/
2. K. P. Murphy, *Probabilistic Machine Learning: An Introduction*,
   MIT Press, 2022 -- §2.6 (entropy/KL), §3.4 (Beta–Bernoulli).
   https://probml.github.io/pml-book/book1.html
3. NIST/SEMATECH, *e-Handbook of Statistical Methods* -- distribution
   definitions, moments, and CDFs.
   https://www.itl.nist.gov/div898/handbook/
4. W. H. Press et al., *Numerical Recipes* -- §6.4 incomplete beta
   continued fraction (`betacf`). https://numerical.recipes/
5. NIST Digital Library of Mathematical Functions -- §5.11 digamma
   asymptotics, §8.17 incomplete beta.
   https://dlmf.nist.gov/5.11 and https://dlmf.nist.gov/8.17
6. G. E. P. Box, M. E. Muller, "A Note on the Generation of Random
   Normal Deviates", *Annals of Mathematical Statistics* 29(2), 1958.
   https://doi.org/10.1214/aoms/1177706645
7. G. Marsaglia, W. W. Tsang, "A Simple Method for Generating Gamma
   Variables", *ACM Transactions on Mathematical Software* 26(3), 2000.
   https://doi.org/10.1145/358407.358414
8. D. E. Knuth, *The Art of Computer Programming*, Vol. 2, §3.4.1 --
   Poisson product-of-uniforms sampler.
   https://www-cs-faculty.stanford.edu/~knuth/taocp.html
9. T. M. Cover, J. A. Thomas, *Elements of Information Theory*, 2nd ed.,
   Wiley, 2006 -- ch. 2 (entropy, KL, Gibbs' inequality).
   https://www.wiley.com/en-us/Elements+of+Information+Theory%2C+2nd+Edition-p-9780471241959
