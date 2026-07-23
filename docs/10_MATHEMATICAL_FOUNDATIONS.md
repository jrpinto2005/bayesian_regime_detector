# 10_MATHEMATICAL_FOUNDATIONS.md

# Mathematical Foundations

**Project:** Bayesian Regime Detection
**Version:** 0.1
**Status:** Living Document
**Last Updated:** 2026-07-22

> **Role of this document.** This is the mathematical reference for every algorithm implemented in this
> repository: the formulation, the derivation, and the reasoning behind non-obvious implementation
> choices — numerical stability tricks, in particular. It fills the "Mathematical intuition" and
> "Mathematical formulation" steps of the Learning Strategy defined in
> [00_PROJECT_CHARTER](00_PROJECT_CHARTER.md#learning-strategy) — a gap that neither the
> [Decision Log](05_DECISION_LOG.md) (records *why a choice was made*) nor the
> [Glossary](07_GLOSSARY.md) (records *definitions and notation*) is meant to fill.
>
> Entries are added incrementally, one algorithm at a time, as each phase of
> [04_IMPLEMENTATION_ROADMAP](04_IMPLEMENTATION_ROADMAP.md) is built — ideally *before* the
> implementation, matching the roadmap's own pipeline. Notation follows
> [07_GLOSSARY](07_GLOSSARY.md) throughout.

---

# Gaussian Emission

## Motivation

Each hidden regime needs a rule for "how likely is this observed return, given that I'm in this
regime?" That rule is the emission distribution `b_i(y)`. The first, simplest choice is a Gaussian: each
regime has its own mean and standard deviation.

## Formulation

For state `i` with mean `μ_i` and standard deviation `σ_i`:

```
b_i(y) = 1/(σ_i·√(2π)) · exp( -(y - μ_i)² / (2σ_i²) )
```

Implemented via `scipy.stats.norm.pdf` rather than typed out by hand — see [D-010](05_DECISION_LOG.md)
for why.

## Why `log_pdf` exists separately from `log(pdf(x))`

Algebraically:

```
log b_i(y) = -(y - μ_i)² / (2σ_i²) - log(σ_i) - (1/2)·log(2π)
```

No exponential ever appears in this computation, so it can never underflow, no matter how far `y` is
from `μ_i`. Computing it as `log(b_i(y))` instead — evaluate the exponential-based `pdf` first, then take
its log — throws that property away: `pdf(y)` can underflow to exactly `0.0` for extreme `y`, and
`log(0.0) = -∞`, which carries no information about *how* unlikely `y` was. `scipy.stats.norm.logpdf`
uses the algebraic form directly, never passing through the raw density. See [D-012](05_DECISION_LOG.md).

---

# Transition Matrix and the Markov Property

## Motivation

The hidden regime does not jump around unpredictably — it tends to persist, and when it changes, the
*next* regime only depends on the *current* one, not on the full history. That single assumption is what
makes the recursive structure of the Forward algorithm (below) possible: without it, computing
`P(z_t | y_1..t)` would require accounting for every possible full history, which grows exponentially
with `t`.

## Formulation

```
P(z_{t+1} = j | z_t = i, z_{t-1}, ..., z_1) = P(z_{t+1} = j | z_t = i) = A_ij
```

`A` is `N × N`, each row summing to 1 (from state `i`, you go *somewhere* with probability 1). The
diagonal `A_ii` is what the code calls `persistence(i)`.

---

# The Forward Algorithm

## Motivation

Given an observed sequence `y_1, ..., y_T`, we want `P(z_t = i | y_1, ..., y_t)` — how likely each regime
is *right now*, using only what's been observed *so far*. This is **filtering**, as opposed to
**smoothing** (which also uses future observations — see the Backward algorithm, Phase 5).

Computed directly, this requires summing over every possible sequence of hidden states up to time `t` —
`N^t` of them. The Forward algorithm turns this into `T` steps of `O(N²)` work each, using the Markov
property above.

## The forward variable

```
α_t(i) = P(y_1, ..., y_t, z_t = i)
```

This is a **joint** probability (observations *and* being in state `i`), not `P(z_t = i | y_1..t)`
directly — that is why `α_t(i)` does not sum to 1 across `i`. The actual filtered probability is the
normalized version:

```
P(z_t = i | y_1, ..., y_t) = α_t(i) / Σ_k α_t(k)
```

This is exactly what `ForwardTable.filtered_probabilities` computes.

## Recursion

**Base case** (`t = 1`): before any transition has happened, the joint probability of starting in state
`i` and observing `y_1` is just the prior times the emission:

```
α_1(i) = π_i · b_i(y_1)
```

**Recursive case** (`t > 1`): to be in state `j` at time `t` having observed `y_1..t`, sum over every
state `i` you could have been in at `t-1` — weighted by how likely each was (`α_{t-1}(i)`) and how likely
the transition `i → j` is (`A_ij`) — then account for how well `y_t` matches state `j`:

```
α_t(j) = [ Σ_i α_{t-1}(i) · A_ij ] · b_j(y_t)
```

The bracketed sum is exactly why the Markov property matters: it lets the entire history before `t-1` be
summarized in the single number `α_{t-1}(i)`, instead of re-examining it at every step.

## Why this needs log-space

`α_t(i)` is a product of `t` terms, each `< 1`. It shrinks geometrically and underflows to exactly `0.0`
in double-precision floating point for `t` in the low hundreds, depending on how small the individual
terms are. The fix is to track `log α_t(i)` instead of `α_t(i)` — see [D-012](05_DECISION_LOG.md).

## `log_sum_exp`: adding numbers that are stored as logarithms

The recursive case sums `α_{t-1}(i) · A_ij` over `i` — but everything is stored as a logarithm, and
`log(a + b) ≠ log(a) + log(b)`. Given `x_i = log(α_{t-1}(i)) + log(A_ij)` for each `i`, the needed
quantity is:

```
log( Σ_i exp(x_i) )
```

Computed naively (`log(sum(exp(x)))`), this **still underflows or overflows**: if every `x_i` is very
negative, `exp(x_i)` underflows to `0.0` for *all* of them before the sum ever happens, and
`log(0.0) = -∞` — exactly the problem log-space was meant to avoid.

`log_sum_exp` fixes this by factoring out the largest term first:

```
log( Σ_i exp(x_i) ) = m + log( Σ_i exp(x_i - m) )     where m = max_i(x_i)
```

This is an exact algebraic identity (factor `exp(m)` out of the sum; it cancels back in via the outer
`+ m`), not an approximation — what changes is *stability*. Every `x_i - m ≤ 0`, so every
`exp(x_i - m) ∈ (0, 1]` — no overflow — and the term where `x_i = m` contributes exactly `exp(0) = 1`, so
the sum can never underflow to `0` either. At least one term is always well-behaved, which is what keeps
the whole expression finite regardless of how extreme the original values were.

## What `ForwardTable` and `ForwardAlgorithm` each own

- **`ForwardTable`** stores `log_alpha` (shape `(T, n_states)`) and derives `log_likelihood` (via
  `log_sum_exp` on the final row) and `filtered_probabilities` (each row normalized via `log_sum_exp`,
  then exponentiated).
- **`ForwardAlgorithm`** executes the recursion above, one time step at a time, writing into a
  `ForwardTable`.
