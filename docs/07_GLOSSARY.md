# 07_GLOSSARY.md

# Glossary

**Project:** Bayesian Regime Detection
**Version:** 0.1
**Status:** Living Document
**Last Updated:** 2026-07-21

> **Role of this document.** This is the **single source of truth** for definitions and notation. When a
> term is used anywhere in the repository — code, docstrings, or docs — it must match the definition
> here. If a definition needs to change, change it here and nowhere else. New terms introduced in a
> phase are added here as part of that phase's Definition of Done
> ([04_IMPLEMENTATION_ROADMAP](04_IMPLEMENTATION_ROADMAP.md#documentation-requirements)).

---

# The Four Kinds of Quantity

The most important distinction in the whole project. These must **never** be conflated in code or prose.

| Kind | Meaning | Example |
|------|---------|---------|
| **Observed** | Directly available in the data. | A daily return `y_t`. |
| **Latent (hidden)** | Exists but is not observed; must be inferred. | The regime `z_t` at time `t`. |
| **Estimated** | Our inferred/learned value for a latent or unknown quantity. | `ẑ_t`, the decoded regime; `Â`, the learned transition matrix. |
| **True** | The real value that generated the data. Known **only** for synthetic data. | The ground-truth `z_t` from the `SyntheticGenerator`. |

Rule of thumb: on real data, *true* quantities are unknowable; we only ever have *observed* and
*estimated*. Synthetic data is the only place *true* latent values exist for comparison (D-002 in
[05_DECISION_LOG](05_DECISION_LOG.md)).

---

# Notation Conventions

Used consistently across code and docs. Rendered as LaTeX — see
[10_MATHEMATICAL_FOUNDATIONS](10_MATHEMATICAL_FOUNDATIONS.md) for the "viewing the math" note (D-014).
Array layout is $(T, N)$ — time as the outer axis — resolved in [D-012](05_DECISION_LOG.md).

| Symbol | Meaning |
|--------|---------|
| $T$ | Number of time steps (length of the sequence). |
| $N$ | Number of hidden states / regimes. |
| $t$ | A time index, $1 \leq t \leq T$. |
| $y_t$ | The observation (return) at time $t$. |
| $z_t$ | The hidden state at time $t$. |
| $\pi$ | Initial state distribution, $\pi_i = P(z_1 = i)$. |
| $A$ | Transition matrix, $A_{ij} = P(z_{t+1} = j \mid z_t = i)$. |
| $b_i(y_t)$ | Emission probability (density) of observation $y_t$ under state $i$. |
| $\alpha_t(i)$ | Forward variable (see **Forward algorithm**, [10_MATHEMATICAL_FOUNDATIONS](10_MATHEMATICAL_FOUNDATIONS.md)). |
| $\beta_t(i)$ | Backward variable (see **Backward algorithm**). |
| $\gamma_t(i)$ | Posterior $P(z_t = i \mid y_{1:T})$ (see **Posterior / smoothing**). |
| $\hat{\cdot}$ (hat) | Denotes an **estimated** quantity, e.g. $\hat{A}$, $\hat{z}_t$. |

---

# Core Terms

### Regime
A latent state governing the statistical behavior of the observed financial variables. A regime is
**not** directly observable, **not** manually labeled, and **not** defined by calendar dates — it is
inferred probabilistically. In the first implementation there are two regimes: **Low Volatility** and
**High Volatility**. (See [02_PROJECT_CONTEXT](02_PROJECT_CONTEXT.md#what-is-a-regime).)

### Hidden Markov Model (HMM)
A probabilistic model in which an unobserved sequence of latent states evolves according to a Markov
process and generates the observed data through state-dependent probability distributions. This is the
authoritative definition for the repository.

### Markov property (first-order)
The next state depends only on the current state, not on the full history:
`P(z_{t+1} \| z_1, …, z_t) = P(z_{t+1} \| z_t)`.

### Transition matrix (`A`)
An `N × N` row-stochastic matrix whose entry `A_ij` is the probability of moving from state `i` to state
`j` in one step. Each row sums to 1. Represented by the `TransitionMatrix` class.

### Emission distribution
The state-dependent distribution that generates observations: `b_i(y) = P(y \| z = i)`. In the first
implementation each state has its own Gaussian (`GaussianEmission`), with its own mean and variance.
Accessed through the `EmissionDistribution` abstraction (D-005 in [05_DECISION_LOG](05_DECISION_LOG.md)).

### Persistence
The tendency of a regime to remain in the same state, governed by the diagonal of `A`. High persistence
means long-lived regimes (long expected state durations).

---

# Inference Terms

### Filtering
Estimating the current hidden state using observations **up to now**: `P(z_t \| y_{1:t})`. Produced by
the Forward algorithm.

### Smoothing
Estimating a past hidden state using the **entire** sequence, past and future: `P(z_t \| y_{1:T})`.
Produced by combining Forward and Backward. Distinguish carefully from filtering.

### Forward algorithm
A recursion computing `α_t(i) = P(y_{1:t}, z_t = i)` — the joint probability of the observations up to
`t` and being in state `i`. Provides filtering and the total sequence likelihood. Class:
`ForwardAlgorithm`.

### Backward algorithm
A recursion computing `β_t(i) = P(y_{t+1:T} \| z_t = i)` — the probability of the future observations
given the current state. Class: `BackwardAlgorithm`.

### Posterior (smoothing probabilities, `γ`)
`γ_t(i) = P(z_t = i \| y_{1:T})`, obtained by combining `α` and `β` and normalizing. Expresses regime
uncertainty at each time step. Class: `PosteriorDecoder`. For each `t`, `γ` sums to 1 over states.

### Viterbi algorithm
Dynamic-programming decoder that recovers the single **most probable state sequence**
`argmax_z P(z_{1:T} \| y_{1:T})`. Distinct from posterior decoding, which maximizes each state
independently. Class: `ViterbiDecoder`.

### Likelihood / log-likelihood
The probability the model assigns to the observed sequence, `P(y_{1:T})`, obtained from the Forward
pass. In practice the **log**-likelihood is used for numerical stability. Baum-Welch must never decrease
it across iterations.

---

# Learning Terms

### Baum-Welch (Expectation Maximization)
The EM algorithm specialized to HMMs. Iteratively estimates `π`, `A`, and the emission parameters by
alternating an **E-step** (compute `γ` and the pairwise posteriors using Forward/Backward) and an
**M-step** (re-estimate parameters). Class: `BaumWelchTrainer`. Guarantees the likelihood does not
decrease, but converges only to a local optimum.

### Convergence
Baum-Welch is considered converged when the increase in log-likelihood between iterations falls below a
chosen tolerance.

---

# Financial Terms

### TRM (Tasa Representativa del Mercado)
The official Colombian peso / US dollar exchange rate. The initial real-world application of the
framework (Phase 11).

### Log return
`r_t = log(p_t) − log(p_{t-1})`, the log-difference of consecutive prices. The primary observed variable
for the TRM application.

### Volatility regime
A regime distinguished mainly by the variance (magnitude) of returns rather than their mean. The
interpretation used for the two states in the first implementation (D-003 in
[05_DECISION_LOG](05_DECISION_LOG.md)).

---

# Bayesian Terms (future stages — Phase 12)

Listed here for consistency once the Bayesian stage begins; not yet in use.

- **Prior** — distribution over parameters *before* observing data.
- **Posterior (Bayesian sense)** — distribution over parameters *after* observing data. Note: distinct
  from the *state* posterior `γ` above; context disambiguates, but prefer "state posterior" vs
  "parameter posterior" when both are in play.
- **MCMC** — sampling method to approximate parameter posteriors.
- **Credible interval** — a Bayesian interval containing the parameter with a stated probability.
- **Posterior predictive** — distribution of new data implied by the parameter posterior.
