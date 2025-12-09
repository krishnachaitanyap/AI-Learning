# Statistics & Probability for AI Engineers

This comprehensive guide covers probability theory and statistics essential for machine learning and AI.

## 📑 Table of Contents

1. [Probability Theory](#probability-theory)
2. [Random Variables](#random-variables)
3. [Statistical Distributions](#statistical-distributions)
4. [Hypothesis Testing](#hypothesis-testing)
5. [Bayesian Inference](#bayesian-inference)
6. [Information Theory](#information-theory)

---

## 1. Probability Theory

Probability quantifies uncertainty - fundamental for machine learning where we deal with uncertain data and predictions.

### 1.1 Basic Concepts

**Sample Space (Ω)**: The set of all possible outcomes.

**Event**: A subset of the sample space.

**Probability Function P**: Maps events to [0, 1] such that:
- `P(Ω) = 1`
- `P(∅) = 0`
- For disjoint events: `P(A ∪ B) = P(A) + P(B)`

**Example - Coin Toss**:
```
Ω = {Heads, Tails}
P(Heads) = 0.5
P(Tails) = 0.5
```

### 1.2 Conditional Probability

**Definition**: Probability of A given B has occurred:
```
P(A|B) = P(A ∩ B) / P(B)
```

**Visual Representation** (Venn Diagram):
```
     ┌─────────────┐
     │      Ω      │
     │  ┌──────┐   │
     │  │ A∩B │   │
     │  └──────┘   │
     │             │
     └─────────────┘
     
P(A|B) = area(A∩B) / area(B)
```

**Example**:
```
P(Rain|Cloudy) = P(Rain ∩ Cloudy) / P(Cloudy)
```

### 1.3 Bayes' Theorem

**Formula**:
```
P(A|B) = P(B|A) · P(A) / P(B)
```

**Derivation**:
```
P(A|B) = P(A ∩ B) / P(B)
P(B|A) = P(A ∩ B) / P(A)

Therefore: P(A ∩ B) = P(B|A) · P(A)
Substitute: P(A|B) = P(B|A) · P(A) / P(B)
```

**Components**:
- **Prior**: `P(A)` - initial belief
- **Likelihood**: `P(B|A)` - probability of evidence given hypothesis
- **Posterior**: `P(A|B)` - updated belief after evidence
- **Evidence**: `P(B)` - probability of evidence

**Example - Medical Test**:
```
P(Disease) = 0.01 (1% prevalence)
P(Test+|Disease) = 0.99 (99% sensitivity)
P(Test-|No Disease) = 0.95 (95% specificity)

Find: P(Disease|Test+)

P(Disease|Test+) = P(Test+|Disease) · P(Disease) / P(Test+)
                 = 0.99 · 0.01 / [0.99·0.01 + 0.05·0.99]
                 = 0.0099 / 0.0594
                 ≈ 0.167 (16.7%)
```

### 1.4 Independence

**Definition**: Events A and B are independent if:
```
P(A ∩ B) = P(A) · P(B)
```

**Equivalent**: `P(A|B) = P(A)` (knowing B doesn't change probability of A)

**Example**:
```
Two coin tosses:
P(Heads₁ ∩ Heads₂) = P(Heads₁) · P(Heads₂) = 0.5 · 0.5 = 0.25
```

### 1.5 Law of Total Probability

For partition of Ω into disjoint events B₁, B₂, ..., Bₙ:
```
P(A) = Σᵢ P(A|Bᵢ) · P(Bᵢ)
```

**Visual Representation**:
```
     ┌─────────────┐
     │      Ω      │
     │  ┌──────┐   │
     │  │  A   │   │
     │  └──────┘   │
     │  B₁  B₂  B₃ │
     └─────────────┘
     
P(A) = P(A|B₁)P(B₁) + P(A|B₂)P(B₂) + P(A|B₃)P(B₃)
```

---

## 2. Random Variables

A random variable maps outcomes to numbers.

### 2.1 Discrete Random Variables

**Definition**: Takes countable values.

**Probability Mass Function (PMF)**:
```
p(x) = P(X = x)
```

**Properties**:
- `p(x) ≥ 0` for all x
- `Σₓ p(x) = 1`

**Example - Dice Roll**:
```
X = outcome of fair die
p(1) = p(2) = ... = p(6) = 1/6
```

### 2.2 Continuous Random Variables

**Definition**: Takes uncountable values (real numbers).

**Probability Density Function (PDF)**:
```
f(x) such that: P(a ≤ X ≤ b) = ∫ₐᵇ f(x) dx
```

**Properties**:
- `f(x) ≥ 0` for all x
- `∫₋∞^∞ f(x) dx = 1`

**Note**: For continuous RV, `P(X = x) = 0` (probability at a point is zero)

**Cumulative Distribution Function (CDF)**:
```
F(x) = P(X ≤ x) = ∫₋∞ˣ f(t) dt
```

**Properties**:
- `F(-∞) = 0`, `F(∞) = 1`
- Non-decreasing
- `f(x) = dF(x)/dx`

### 2.3 Expected Value (Mean)

**Discrete**:
```
E[X] = Σₓ x · p(x)
```

**Continuous**:
```
E[X] = ∫₋∞^∞ x · f(x) dx
```

**Interpretation**: Center of mass of the distribution.

**Properties**:
- `E[aX + b] = aE[X] + b` (linearity)
- `E[X + Y] = E[X] + E[Y]`

**Example**:
```
Fair die: E[X] = 1·(1/6) + 2·(1/6) + ... + 6·(1/6) = 3.5
```

### 2.4 Variance

**Definition**: Measures spread of distribution.
```
Var(X) = E[(X - E[X])²] = E[X²] - (E[X])²
```

**Standard Deviation**:
```
σ = √Var(X)
```

**Properties**:
- `Var(aX + b) = a²Var(X)`
- `Var(X + Y) = Var(X) + Var(Y)` (if X, Y independent)

**Example**:
```
Fair die:
E[X²] = 1²·(1/6) + 2²·(1/6) + ... + 6²·(1/6) = 91/6
Var(X) = 91/6 - (3.5)² = 35/12 ≈ 2.92
σ ≈ 1.71
```

### 2.5 Covariance and Correlation

**Covariance**:
```
Cov(X, Y) = E[(X - E[X])(Y - E[Y])] = E[XY] - E[X]E[Y]
```

**Interpretation**:
- Positive: X and Y tend to increase together
- Negative: X increases when Y decreases
- Zero: No linear relationship

**Correlation**:
```
ρ(X, Y) = Cov(X, Y) / (σₓ · σᵧ)
```

**Properties**:
- `-1 ≤ ρ ≤ 1`
- `ρ = 1`: Perfect positive linear relationship
- `ρ = -1`: Perfect negative linear relationship
- `ρ = 0`: No linear relationship

**Visual Representation**:
```
ρ = 1:        ρ = -1:       ρ = 0:
  •              •              •  •  •
  •              •            •      •
  •              •              •  •
```

---

## 3. Statistical Distributions

Common probability distributions used in machine learning.

### 3.1 Discrete Distributions

#### Bernoulli Distribution

**Definition**: Single trial with two outcomes (success/failure).

**PMF**:
```
P(X = 1) = p
P(X = 0) = 1 - p = q
```

**Parameters**: p (probability of success)

**Mean**: `E[X] = p`

**Variance**: `Var(X) = p(1-p)`

**Example**: Coin toss, binary classification

#### Binomial Distribution

**Definition**: Number of successes in n independent Bernoulli trials.

**PMF**:
```
P(X = k) = C(n, k) · pᵏ · (1-p)ⁿ⁻ᵏ
         = (n!)/(k!(n-k)!) · pᵏ · (1-p)ⁿ⁻ᵏ
```

**Parameters**: n (trials), p (success probability)

**Mean**: `E[X] = np`

**Variance**: `Var(X) = np(1-p)`

**Example**: Number of heads in 10 coin tosses

**Visual Representation**:
```
P(X=k)
  |
  |     ╱╲
  |    ╱  ╲
  |   ╱    ╲
  |  ╱      ╲
  | ╱        ╲
  └────────────→ k
```

#### Poisson Distribution

**Definition**: Number of events in fixed time interval.

**PMF**:
```
P(X = k) = (λᵏ · e⁻λ) / k!
```

**Parameters**: λ (rate parameter)

**Mean**: `E[X] = λ`

**Variance**: `Var(X) = λ`

**Example**: Number of emails per hour, website visits per minute

### 3.2 Continuous Distributions

#### Uniform Distribution

**PDF**:
```
f(x) = 1/(b-a) for a ≤ x ≤ b
     = 0 otherwise
```

**Mean**: `E[X] = (a+b)/2`

**Variance**: `Var(X) = (b-a)²/12`

**Visual Representation**:
```
f(x)
  |
  |  ┌─────────┐
  |  │         │
  |  │         │
  |  └─────────┘
  └──────────────→ x
   a            b
```

#### Normal (Gaussian) Distribution

**PDF**:
```
f(x) = (1/σ√(2π)) · e^(-(x-μ)²/(2σ²))
```

**Parameters**: 
- μ (mean)
- σ (standard deviation)

**Notation**: `X ~ N(μ, σ²)`

**Standard Normal**: `Z ~ N(0, 1)`

**Properties**:
- Symmetric about mean
- 68-95-99.7 Rule:
  - 68% within 1σ
  - 95% within 2σ
  - 99.7% within 3σ

**Visual Representation**:
```
f(x)
  |
  |      ╱╲
  |     ╱  ╲
  |    ╱    ╲
  |   ╱      ╲
  |  ╱        ╲
  └──────────────→ x
      μ-σ  μ  μ+σ
```

**Central Limit Theorem**: Sum of many independent RVs → Normal distribution

**Applications**:
- Error terms in regression
- Prior distributions in Bayesian methods
- Noise modeling

#### Exponential Distribution

**PDF**:
```
f(x) = λe^(-λx) for x ≥ 0
```

**Parameters**: λ (rate parameter)

**Mean**: `E[X] = 1/λ`

**Variance**: `Var(X) = 1/λ²`

**Memoryless Property**: `P(X > s+t | X > s) = P(X > t)`

**Example**: Time between events, waiting times

### 3.3 Multivariate Distributions

#### Multivariate Normal

**PDF**:
```
f(x) = (1/√((2π)ⁿ|Σ|)) · e^(-½(x-μ)ᵀΣ⁻¹(x-μ))
```

**Parameters**:
- μ (mean vector)
- Σ (covariance matrix)

**Notation**: `X ~ N(μ, Σ)`

**Properties**:
- Marginals are normal
- Linear transformations are normal
- Independence ↔ zero covariance

### 3.4 Distributions in Machine Learning

**Loss Functions**:
- **MSE**: Assumes normal distribution of errors
- **Cross-entropy**: Assumes categorical distribution

**Prior Distributions**:
- **Gaussian**: Common prior for weights
- **Laplace**: L1 regularization (sparse solutions)

**Likelihood Functions**:
- **Bernoulli**: Binary classification
- **Categorical**: Multi-class classification
- **Gaussian**: Regression

---

## 4. Hypothesis Testing

Making decisions based on data.

### 4.1 Basic Concepts

**Null Hypothesis (H₀)**: Default assumption (e.g., no effect)

**Alternative Hypothesis (H₁)**: What we want to prove

**Type I Error (α)**: Reject H₀ when it's true (false positive)
- Significance level: `α = P(Reject H₀ | H₀ true)`

**Type II Error (β)**: Accept H₀ when it's false (false negative)
- Power: `1 - β = P(Reject H₀ | H₁ true)`

**Decision Matrix**:
```
                H₀ True    H₁ True
Accept H₀      Correct     Type II (β)
Reject H₀      Type I (α)  Correct
```

### 4.2 Test Statistics

**Definition**: Function of data used to make decision.

**Example - Z-test**:
```
Z = (x̄ - μ₀) / (σ/√n)
```

**Distribution**: Under H₀, Z ~ N(0, 1)

### 4.3 P-value

**Definition**: Probability of observing data as extreme (or more) under H₀.

**Interpretation**:
- Small p-value (< 0.05): Evidence against H₀
- Large p-value (> 0.05): No strong evidence against H₀

**Decision Rule**: Reject H₀ if `p-value < α`

**Caution**: P-value ≠ probability H₀ is true!

### 4.4 Common Tests

#### One-Sample t-test

**H₀**: `μ = μ₀`

**Test Statistic**:
```
t = (x̄ - μ₀) / (s/√n)
```

**Distribution**: t-distribution with n-1 degrees of freedom

#### Two-Sample t-test

**H₀**: `μ₁ = μ₂`

**Test Statistic**:
```
t = (x̄₁ - x̄₂) / (sₚ√(1/n₁ + 1/n₂))
```

#### Chi-Square Test

**H₀**: Variables are independent

**Test Statistic**:
```
χ² = Σᵢⱼ (Oᵢⱼ - Eᵢⱼ)² / Eᵢⱼ
```

Where O = observed, E = expected frequencies

### 4.5 Multiple Testing

**Problem**: Testing many hypotheses increases chance of Type I error.

**Bonferroni Correction**: Use `α/m` instead of `α` for m tests

**False Discovery Rate (FDR)**: Control expected proportion of false discoveries

---

## 5. Bayesian Inference

Updating beliefs with data.

### 5.1 Bayesian Framework

**Prior**: `P(θ)` - belief before seeing data

**Likelihood**: `P(D|θ)` - probability of data given parameters

**Posterior**: `P(θ|D)` - updated belief after seeing data

**Bayes' Rule**:
```
P(θ|D) = P(D|θ) · P(θ) / P(D)
       ∝ P(D|θ) · P(θ)
```

**Posterior ∝ Likelihood × Prior**

### 5.2 Conjugate Priors

**Definition**: Prior and posterior belong to same family.

**Examples**:
- **Beta-Binomial**: Beta prior for binomial likelihood
- **Normal-Normal**: Normal prior for normal likelihood
- **Gamma-Poisson**: Gamma prior for Poisson likelihood

**Beta-Binomial Example**:
```
Prior: θ ~ Beta(α, β)
Likelihood: X|θ ~ Binomial(n, θ)
Posterior: θ|X ~ Beta(α + k, β + n - k)
```

Where k = number of successes

### 5.3 Maximum A Posteriori (MAP)

**Definition**: Mode of posterior distribution.

```
θ_MAP = argmax_θ P(θ|D) = argmax_θ P(D|θ) · P(θ)
```

**Comparison with MLE**:
- **MLE**: `θ_MLE = argmax_θ P(D|θ)` (no prior)
- **MAP**: Includes prior knowledge

**Regularization Connection**:
- L2 regularization ↔ Gaussian prior
- L1 regularization ↔ Laplace prior

### 5.4 Bayesian Neural Networks

**Traditional**: Point estimates of weights
```
w* = argmin_w L(w)
```

**Bayesian**: Distribution over weights
```
P(w|D) ∝ P(D|w) · P(w)
```

**Prediction**:
```
P(y*|x*, D) = ∫ P(y*|x*, w) · P(w|D) dw
```

**Benefits**:
- Uncertainty quantification
- Better generalization
- Robust to overfitting

**Challenges**:
- Computationally expensive
- Approximations needed (variational inference, MCMC)

### 5.5 Markov Chain Monte Carlo (MCMC)

**Goal**: Sample from posterior `P(θ|D)`

**Metropolis-Hastings Algorithm**:

1. Initialize θ₀
2. For t = 1, 2, ...:
   - Propose θ' ~ q(θ'|θₜ₋₁)
   - Accept with probability:
     ```
     α = min(1, P(θ'|D)q(θₜ₋₁|θ') / P(θₜ₋₁|D)q(θ'|θₜ₋₁))
     ```
   - If accept: θₜ = θ'
   - Else: θₜ = θₜ₋₁

**Gibbs Sampling**: Special case where we sample one variable at a time.

---

## 6. Information Theory

Measuring information and uncertainty.

### 6.1 Entropy

**Definition**: Measure of uncertainty/randomness.

**Discrete**:
```
H(X) = -Σₓ p(x) log₂ p(x)
```

**Continuous**:
```
H(X) = -∫ f(x) log₂ f(x) dx
```

**Properties**:
- `H(X) ≥ 0`
- Maximum when uniform distribution
- Minimum (0) when deterministic

**Example**:
```
Fair coin: H(X) = -0.5·log₂(0.5) - 0.5·log₂(0.5) = 1 bit
Biased coin (p=0.9): H(X) ≈ 0.47 bits (less uncertainty)
```

**Interpretation**: Average number of bits needed to encode outcomes.

### 6.2 Cross-Entropy

**Definition**: Average number of bits when using wrong distribution.

```
H(P, Q) = -Σₓ p(x) log₂ q(x)
```

**Properties**:
- `H(P, Q) ≥ H(P)` (always worse than true distribution)
- `H(P, Q) = H(P)` when P = Q

**In Machine Learning**:
- Loss function for classification
- `L = -Σᵢ yᵢ log(ŷᵢ)` (cross-entropy loss)

### 6.3 Kullback-Leibler (KL) Divergence

**Definition**: Measure of difference between distributions.

```
D_KL(P||Q) = Σₓ p(x) log₂(p(x)/q(x))
            = H(P, Q) - H(P)
```

**Properties**:
- `D_KL(P||Q) ≥ 0`
- `D_KL(P||Q) = 0` if and only if P = Q
- Not symmetric: `D_KL(P||Q) ≠ D_KL(Q||P)`

**Interpretation**: Extra bits needed when using Q instead of P.

**Applications**:
- Variational inference (minimize KL divergence)
- Generative models (GANs, VAEs)
- Model comparison

### 6.4 Mutual Information

**Definition**: Amount of information one variable contains about another.

```
I(X; Y) = H(X) - H(X|Y) = H(Y) - H(Y|X)
        = D_KL(P(X,Y) || P(X)P(Y))
```

**Properties**:
- `I(X; Y) ≥ 0`
- `I(X; Y) = 0` if and only if X and Y are independent
- Symmetric: `I(X; Y) = I(Y; X)`

**Applications**:
- Feature selection
- Information bottleneck
- Measuring dependencies

### 6.5 Applications in ML

**Regularization**:
- Minimize KL divergence between model and prior

**Generative Models**:
- VAE: Minimize `D_KL(q(z|x) || p(z))`
- GAN: Minimize JS divergence (related to KL)

**Information Bottleneck**:
- Maximize `I(Y; Z)` while minimizing `I(X; Z)`
- Extract relevant information

---

## 📚 Practice Problems

1. Calculate entropy of a fair 6-sided die
2. Derive posterior for Beta-Binomial conjugate pair
3. Perform hypothesis test: Is mean significantly different from 0?
4. Compute KL divergence between two normal distributions
5. Implement MCMC sampler for simple Bayesian inference

---

## 🔗 Next Steps

- Review [Mathematics Tutorial](../mathematics/README.md)
- Practice with [Exercises](../exercises/)
- Implement algorithms in [Examples](../examples/)

---

## 📖 Key Takeaways

1. **Probability**: Foundation for uncertainty quantification
2. **Distributions**: Model different types of data
3. **Bayesian Inference**: Update beliefs with data
4. **Information Theory**: Measure and optimize information flow
5. **Hypothesis Testing**: Make decisions from data

Master these concepts to excel in machine learning and AI!

