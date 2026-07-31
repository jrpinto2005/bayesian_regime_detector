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
>
> **Viewing the math:** formulas below use LaTeX (`$...$` inline, `$$...$$` block), rendered via KaTeX.
> Open this file with VS Code's Markdown Preview (`Cmd+Shift+V`) or view it on GitHub — reading the raw
> source will show literal `$` characters. See [D-014](05_DECISION_LOG.md) for why this format was
> chosen.

---

# Gaussian Emission

## Motivation

Each hidden regime needs a rule for "how likely is this observed return, given that I'm in this
regime?" That rule is the emission distribution $b_i(y)$. The first, simplest choice is a Gaussian: each
regime has its own mean and standard deviation.

## Formulation

For state $i$ with mean $\mu_i$ and standard deviation $\sigma_i$:

$$
b_i(y) = \frac{1}{\sigma_i \sqrt{2\pi}} \exp\left( -\frac{(y - \mu_i)^2}{2\sigma_i^2} \right)
$$

Implemented via `scipy.stats.norm.pdf` rather than typed out by hand — see [D-010](05_DECISION_LOG.md)
for why.

## Why `log_pdf` exists separately from `log(pdf(x))`

Algebraically:

$$
\log b_i(y) = -\frac{(y - \mu_i)^2}{2\sigma_i^2} - \log(\sigma_i) - \frac{1}{2}\log(2\pi)
$$

No exponential ever appears in this computation, so it can never underflow, no matter how far $y$ is
from $\mu_i$. Computing it as $\log(b_i(y))$ instead — evaluate the exponential-based `pdf` first, then
take its log — throws that property away: $\text{pdf}(y)$ can underflow to exactly $0.0$ for extreme
$y$, and $\log(0.0) = -\infty$, which carries no information about *how* unlikely $y$ was.
`scipy.stats.norm.logpdf` uses the algebraic form directly, never passing through the raw density. See
[D-012](05_DECISION_LOG.md).

## Peak density can exceed 1 — and why that makes accumulated log-likelihood go up, not just down

A density is not a probability: nothing bounds it by $1$. The Gaussian's density at its own mean (its
maximum) is:

$$
b_i(\mu_i) = \frac{1}{\sigma_i \sqrt{2\pi}}
$$

This exceeds $1$ whenever $\sigma_i < 1/\sqrt{2\pi} \approx 0.399$. Since samples drawn from a Gaussian
cluster near its mean by construction, a narrow $\sigma_i$ means most *real* observations land where the
density is highest — so $\log b_i(y_t)$ is positive on average for narrow emissions, negative on average
for wide ones (empirically: mean `log_pdf` over 10,000 samples is $-1.417$ for $\sigma=1$, $+3.192$ for
$\sigma=0.01$).

This directly determines whether `ForwardTable.cumulative_log_likelihood` (below) trends up or down over
time: it sums a `log_pdf` term at every step, so a model with narrow emissions accumulates a rising curve,
and one with wide emissions accumulates a falling curve — for reasons entirely about $\sigma$, unrelated
to how well the model is "learning" (nothing is being learned yet — see [L-005](09_LEARNING_LOG.md)).

---

# Transition Matrix and the Markov Property

## Motivation

The hidden regime does not jump around unpredictably — it tends to persist, and when it changes, the
*next* regime only depends on the *current* one, not on the full history. That single assumption is what
makes the recursive structure of the Forward algorithm (below) possible: without it, computing
$P(z_t \mid y_{1:t})$ would require accounting for every possible full history, which grows exponentially
with $t$.

## Formulation

$$
P(z_{t+1} = j \mid z_t = i, z_{t-1}, \ldots, z_1) = P(z_{t+1} = j \mid z_t = i) = A_{ij}
$$

$A$ is $N \times N$, each row summing to 1 (from state $i$, you go *somewhere* with probability 1). The
diagonal $A_{ii}$ is what the code calls `persistence(i)`.

---

# The Forward Algorithm

## Motivation

Given an observed sequence $y_1, \ldots, y_T$, we want $P(z_t = i \mid y_1, \ldots, y_t)$ — how likely
each regime is *right now*, using only what's been observed *so far*. This is **filtering**, as opposed
to **smoothing** (which also uses future observations — see the Backward algorithm, Phase 5).

Computed directly, this requires summing over every possible sequence of hidden states up to time $t$ —
$N^t$ of them. The Forward algorithm turns this into $T$ steps of $O(N^2)$ work each, using the Markov
property above.

## The forward variable

$$
\alpha_t(i) = P(y_1, \ldots, y_t, z_t = i)
$$

This is a **joint** probability (observations *and* being in state $i$), not $P(z_t = i \mid y_{1:t})$
directly — that is why $\alpha_t(i)$ does not sum to 1 across $i$. The actual filtered probability is the
normalized version:

$$
P(z_t = i \mid y_1, \ldots, y_t) = \frac{\alpha_t(i)}{\sum_k \alpha_t(k)}
$$

This is exactly what `ForwardTable.filtered_probabilities` computes.

**Why $\alpha_1(i)$ does not sum to 1, even though $\pi$ does.** $\pi$ is a genuine probability
distribution over a discrete event (which state you start in), so it sums to 1 by construction. But
$\alpha_1(i) = \pi_i \cdot b_i(y_1)$ multiplies $\pi$ by a *different* density value $b_i(y_1)$ for each
state — and nothing constrains those densities to sum to anything in particular (they can be far above
or below 1, and differ wildly between states depending on how well each one explains $y_1$). Multiplying
a distribution that sums to 1 by per-state factors that don't preserves nothing. $\sum_i \alpha_1(i)$ is
instead $P(y_1)$ — the marginal probability of the observation itself, under the model — not 1. Only
after dividing by that sum (normalizing) does the result become a genuine probability distribution again:
`filtered_probabilities`.

## Recursion

**Base case** ($t = 1$): before any transition has happened, the joint probability of starting in state
$i$ and observing $y_1$ is just the prior times the emission:

$$
\alpha_1(i) = \pi_i \cdot b_i(y_1)
$$

**Recursive case** ($t > 1$): to be in state $j$ at time $t$ having observed $y_{1:t}$, sum over every
state $i$ you could have been in at $t-1$ — weighted by how likely each was ($\alpha_{t-1}(i)$) and how
likely the transition $i \to j$ is ($A_{ij}$) — then account for how well $y_t$ matches state $j$:

$$
\alpha_t(j) = \left[ \sum_i \alpha_{t-1}(i) \cdot A_{ij} \right] \cdot b_j(y_t)
$$

The bracketed sum is exactly why the Markov property matters: it lets the entire history before $t-1$ be
summarized in the single number $\alpha_{t-1}(i)$, instead of re-examining it at every step.

## Why this needs log-space

$\alpha_t(i)$ is a product of $t$ terms, each $< 1$. It shrinks geometrically and underflows to exactly
$0.0$ in double-precision floating point for $t$ in the low hundreds, depending on how small the
individual terms are. The fix is to track $\log \alpha_t(i)$ instead of $\alpha_t(i)$ — see
[D-012](05_DECISION_LOG.md).

## `log_sum_exp`: adding numbers that are stored as logarithms

The recursive case sums $\alpha_{t-1}(i) \cdot A_{ij}$ over $i$ — but everything is stored as a
logarithm, and $\log(a + b) \neq \log(a) + \log(b)$. Given $x_i = \log(\alpha_{t-1}(i)) + \log(A_{ij})$
for each $i$, the needed quantity is:

$$
\log\left( \sum_i \exp(x_i) \right)
$$

Computed naively (`log(sum(exp(x)))`), this **still underflows or overflows**: if every $x_i$ is very
negative, $\exp(x_i)$ underflows to $0.0$ for *all* of them before the sum ever happens, and
$\log(0.0) = -\infty$ — exactly the problem log-space was meant to avoid.

`log_sum_exp` fixes this by factoring out the largest term first:

$$
\log\left( \sum_i \exp(x_i) \right) = m + \log\left( \sum_i \exp(x_i - m) \right), \qquad m = \max_i(x_i)
$$

This is an exact algebraic identity (factor $\exp(m)$ out of the sum; it cancels back in via the outer
$+\, m$), not an approximation — what changes is *stability*. Every $x_i - m \leq 0$, so every
$\exp(x_i - m) \in (0, 1]$ — no overflow — and the term where $x_i = m$ contributes exactly
$\exp(0) = 1$, so the sum can never underflow to $0$ either. At least one term is always well-behaved,
which is what keeps the whole expression finite regardless of how extreme the original values were.

## What `ForwardTable` and `ForwardAlgorithm` each own

- **`ForwardTable`** stores `log_alpha` (shape $(T, N)$) and derives:
  - `log_likelihood` — $\log P(y_1, \ldots, y_T)$, via `log_sum_exp` on the *final* row only.
  - `cumulative_log_likelihood` — $\log P(y_1, \ldots, y_t)$ for *every* $t$, i.e. `log_sum_exp` applied
    to each row independently. `log_likelihood` is just this array's last element. Collapses each row of
    $\alpha_t(i)$ — the joint plausibility of "state $i$ AND the data so far" — into a single number:
    the plausibility of the data so far, full stop, regardless of which state path produced it. Whether
    this trends up or down over time is explained above ("Peak density can exceed 1...").
  - `filtered_probabilities` — each row normalized via `log_sum_exp`, then exponentiated (this is what
    sums to 1; `log_alpha` and `cumulative_log_likelihood` do not).
- **`ForwardAlgorithm`** executes the recursion above, one time step at a time, writing into a
  `ForwardTable`.

---

# The Backward Algorithm

## Motivation

Forward's $\alpha_t(i)$ only uses observations up to $t$ — it answers "what's likely *right now*, given
the past" (filtering). To eventually answer "what was likely *at time $t$*, given the *entire* sequence,
including what happened afterward" (smoothing — Phase 6), the model also needs to summarize what the
*future* observations imply. That is the backward variable.

## The backward variable

$$
\beta_t(i) = P(y_{t+1}, \ldots, y_T \mid z_t = i)
$$

Unlike $\alpha_t(i)$ (a *joint* probability), $\beta_t(i)$ is a probability *conditioned on* being in
state $i$ at time $t$ — and it only concerns observations *strictly after* $t$. It says nothing about how
you got to state $i$; that's exactly why the recursion below never needs $\pi$.

## Recursion

**Base case** ($t = T$): there are no observations after the last one, so there is nothing to condition
on — the probability of "no future data" is trivially certain:

$$
\beta_T(i) = 1 \quad \text{for every } i
$$

(in log-space: $\log \beta_T(i) = 0$).

**Recursive case** ($t < T$): to know how likely the future is from state $i$ at time $t$, sum over every
state $j$ you could transition *into* next — weighted by the transition probability $A_{ij}$, how well
$y_{t+1}$ matches state $j$, and *that* state's own view of everything still further in the future:

$$
\beta_t(i) = \sum_j A_{ij} \cdot b_j(y_{t+1}) \cdot \beta_{t+1}(j)
$$

This is structurally the mirror image of Forward's recursion, propagating backward in time instead of
forward. It needs the same `log_sum_exp` stabilization, for the same reason (D-012).

## Why `BackwardAlgorithm` never takes `π`

Forward's base case needs $\pi_i$ because $\alpha_1(i)$ asks "how did I start". Backward's base case
needs nothing beyond "there's no future left" — $\beta_t(i)$ is defined *starting from* being in state
$i$, never asking how you arrived there. This is why `BackwardAlgorithm`'s constructor takes only the
transition matrix and the emissions, not an initial distribution.

## Combining Forward and Backward: a coherence check, not smoothing yet

A useful identity holds for **every** $t$, not just $t=T$:

$$
P(y_1, \ldots, y_T) = \sum_i \alpha_t(i) \cdot \beta_t(i)
$$

The total likelihood of the whole sequence can be recovered by combining $\alpha$ and $\beta$ at *any*
meeting point $t$, and every choice of $t$ must agree on the same value. This is a strong correctness
check: it links "everything explained by the past" and "everything explained by the future" at a chosen
instant, and they have to reconstruct the same whole. If this disagrees for some $t$, the recursion (in
either direction) has a bug.

This identity does **not** yet give the smoothing probability $\gamma_t(i) = P(z_t = i \mid y_{1:T})$ —
that requires normalizing $\alpha_t(i) \cdot \beta_t(i)$ by the sum above, which is
[Phase 6](04_IMPLEMENTATION_ROADMAP.md)'s job (`PosteriorDecoder`), not Backward's.

---

# Posterior (Smoothing) Probabilities

## Motivation

Filtering ($\alpha$, Forward alone) answers "how likely is state $i$ at time $t$" using only
observations up to $t$. **Smoothing** asks the exact same question, but now allowed to use the
**entire** sequence — past *and* future. Since $\alpha_t(i)$ already summarizes the past and
$\beta_t(i)$ already summarizes the future, combining them answers it directly.

## Formulation

$$
\gamma_t(i) = P(z_t = i \mid y_1, \ldots, y_T) = \frac{\alpha_t(i) \cdot \beta_t(i)}{\sum_k \alpha_t(k) \cdot \beta_t(k)}
$$

The denominator is exactly the quantity from the Backward section's coherence check — it equals
$P(y_1, \ldots, y_T)$, the same value for every $t$. Computed in log-space: add `log_alpha` and
`log_beta` element-wise, then apply the same per-row `log_sum_exp`-and-subtract normalization already
used for `ForwardTable.filtered_probabilities`.

## A consistency check: smoothing must equal filtering at the final time step

At $t = T$, $\beta_T(i) = 1$ for *every* $i$ (Backward's base case) — the same constant in every term of
both numerator and denominator, so it cancels out completely:

$$
\gamma_T(i) = \frac{\alpha_T(i) \cdot 1}{\sum_k \alpha_T(k) \cdot 1} = \frac{\alpha_T(i)}{\sum_k \alpha_T(k)} = P(z_T = i \mid y_{1:T})
$$

— which is exactly `filtered_probabilities` evaluated at the last time step. This makes sense on its own
terms too: at the very last observation, there *is* no future left to incorporate, so smoothing and
filtering have nothing left to disagree about. If `PosteriorTable.gamma[-1]` does not exactly match
`ForwardTable.filtered_probabilities[-1]`, something in either recursion is wrong.

---

# The Viterbi Algorithm

## Motivation

Forward and Posterior both answer "how likely is state $i$ *at time $t$*" — independently, one time step
at a time. Neither answers a genuinely different question: "what is the single most likely **complete
sequence** of regimes, taken together, that explains the whole dataset?" These are not the same thing.
Picking $\arg\max_i \gamma_t(i)$ at every $t$ independently and gluing the choices together can produce a
sequence that is not even valid under the model — nothing in that per-timestep argmax checks that
consecutive picks are reachable from each other via $A$. Viterbi finds the single best *joint* path.

## The Viterbi variable

$$
\delta_t(j) = \max_{z_1, \ldots, z_{t-1}} P(z_1, \ldots, z_{t-1}, z_t = j, y_1, \ldots, y_t)
$$

The probability of the *single best* path ending in state $j$ at time $t$, together with the
observations. Structurally identical to $\alpha_t(j)$, with one change: **max** instead of **sum** over
the incoming states.

## Recursion

**Base case** ($t=1$): identical to Forward's — no path exists yet to choose among:

$$
\delta_1(i) = \pi_i \cdot b_i(y_1)
$$

**Recursive case** ($t>1$): instead of summing over every possible previous state $i$ (Forward), keep
only the *best* one:

$$
\delta_t(j) = \left[ \max_i \delta_{t-1}(i) \cdot A_{ij} \right] \cdot b_j(y_t)
$$

Alongside $\delta$, track **which** $i$ achieved that max — this is what makes backtracking possible:

$$
\psi_t(j) = \arg\max_i \left[ \delta_{t-1}(i) \cdot A_{ij} \right]
$$

## Termination and backtracking

The best final state is whichever has the highest $\delta_T(i)$. Every earlier state in the optimal path
is then recovered by walking $\psi$ backward — each state "remembers" which previous state produced it:

$$
z^*_T = \arg\max_i \delta_T(i), \qquad z^*_t = \psi_{t+1}(z^*_{t+1}) \text{ for } t = T-1, \ldots, 1
$$

## Log-space: simpler here than for Forward/Backward

$$
\log \delta_t(j) = \max_i \left[ \log \delta_{t-1}(i) + \log A_{ij} \right] + \log b_j(y_t)
$$

No `log_sum_exp` is needed — $\max$ commutes with the monotonic $\log$ directly
($\log(\max_i x_i) = \max_i(\log x_i)$), unlike $\log(\sum_i x_i)$, which does not equal
$\sum_i \log(x_i)$. Viterbi's recursion is arguably *simpler* to make numerically stable than Forward's,
precisely because it never needs to add probabilities together — only compare them.

---

# Baum-Welch (Expectation Maximization)

## Motivation

Every algorithm so far has *assumed* $\pi$, $A$, and the emission parameters are given. Baum-Welch removes
that assumption: it estimates them directly from data by alternating between (1) using the *current*
parameter guesses to infer the hidden states — exactly Forward + Backward + Posterior, already built —
and (2) using that inference to produce *better* parameter guesses. Repeat until the guesses stop
changing meaningfully.

## The missing statistic: $\xi$ (pairwise posterior)

Posterior already gives $\gamma_t(i) = P(z_t = i \mid y_{1:T})$. Re-estimating $A$ additionally requires
knowing how often each *specific transition* happened, in expectation:

$$
\xi_t(i, j) = P(z_t = i, z_{t+1} = j \mid y_{1:T})
$$

"How likely is it that I was in state $i$ at time $t$ **and** moved to state $j$ at $t+1$, given
everything observed?" This is a genuinely new quantity — Forward, Backward, and $\gamma$ alone do not
provide it.

$$
\xi_t(i, j) = \frac{\alpha_t(i) \cdot A_{ij} \cdot b_j(y_{t+1}) \cdot \beta_{t+1}(j)}{P(y_{1:T})}
$$

In log-space (defined for $t = 1, \ldots, T-1$, since $t+1$ must be a valid time step):

$$
\log \xi_t(i, j) = \log \alpha_t(i) + \log A_{ij} + \log b_j(y_{t+1}) + \log \beta_{t+1}(j) - \log P(y_{1:T})
$$

Two consistency checks, both provable from the definition: summing $\xi_t(i,j)$ over *every* $i$ and $j$
gives exactly $1$ (it is a genuine joint distribution over the pair $(z_t, z_{t+1})$); summing only over
$j$ (marginalizing out the next state) recovers $\gamma_t(i)$ exactly, for every $t < T$.

## E-step and M-step

**E-step:** given the current $(\pi, A, \text{emissions})$, compute $\gamma$ and $\xi$ for the whole
sequence via Forward + Backward.

**M-step:** use $\gamma$ and $\xi$ to produce new parameter estimates:

$$
\hat{\pi}_i = \gamma_1(i)
$$

$$
\hat{A}_{ij} = \frac{\sum_{t=1}^{T-1} \xi_t(i,j)}{\sum_{t=1}^{T-1} \gamma_t(i)}
$$

(expected transitions from $i$ to $j$, divided by expected total time spent in $i$ — excluding the last
time step, since there is no "transition out of" it)

$$
\hat{\mu}_i = \frac{\sum_t \gamma_t(i) \cdot y_t}{\sum_t \gamma_t(i)}, \qquad
\hat{\sigma}_i^2 = \frac{\sum_t \gamma_t(i) \cdot (y_t - \hat{\mu}_i)^2}{\sum_t \gamma_t(i)}
$$

Each is a weighted average: every observation "votes" for each state's parameters in proportion to how
likely it is (per $\gamma_t(i)$) that the observation actually came from that state.

## Why likelihood never decreases

This is a general property of EM, of which Baum-Welch is the HMM-specific case: every M-step is
guaranteed to produce parameters whose total log-likelihood is at least as high as the previous
iteration's. This is the roadmap's key unit test — the log-likelihood sequence across iterations must be
non-decreasing. (The full proof, via Jensen's inequality, is out of scope here; it is verified empirically
by testing, not re-derived.)

---

# Student-t Emission

## Motivation

Phase 11's TRM analysis found that Gaussian emissions, even *after* conditioning on the regime, still
leave meaningful excess kurtosis in both regimes (Fisher excess kurtosis $1.01$ and $2.14$; AIC strongly
favors Student-t over Gaussian by $161.5$ and $142.7$; fitted degrees of freedom $6.0$ and $7.7$ — far
from the $\nu \to \infty$ limit where Student-t converges to Gaussian). Regime-switching alone does not
explain this; a heavier-tailed emission does. This motivates a second `EmissionDistribution`.

## Formulation

The Student-t location-scale density, for degrees of freedom $\nu_i$, location $\mu_i$, scale $\sigma_i$:

$$
b_i(y) = \frac{\Gamma\!\left(\frac{\nu_i+1}{2}\right)}{\Gamma\!\left(\frac{\nu_i}{2}\right)\sqrt{\nu_i \pi}\,\sigma_i} \left(1 + \frac{1}{\nu_i}\left(\frac{y-\mu_i}{\sigma_i}\right)^2\right)^{-\frac{\nu_i+1}{2}}
$$

$\nu_i$ controls tail weight: as $\nu_i \to \infty$, this converges exactly to $\mathcal{N}(\mu_i,
\sigma_i^2)$; small $\nu_i$ (below ~10) gives markedly heavier tails — matching what Phase 11 found in
both TRM regimes. Implemented via `scipy.stats.t`, same reasoning as [D-010](05_DECISION_LOG.md) for
`GaussianEmission`: the density formula itself is standard, not project-specific learning value.

## Why `fit()` needs numerical optimization, unlike `GaussianEmission`

`GaussianEmission.fit()`'s weighted MLE has a closed form (weighted mean, weighted variance) *because*
the Gaussian log-likelihood is quadratic in its parameters — differentiating and solving gives an
explicit formula directly. The Student-t log-likelihood is **not** quadratic in $(\mu_i, \sigma_i,
\nu_i)$ — no closed-form weighted MLE exists for it.

`StudentTEmission.fit()` instead numerically maximizes the weighted log-likelihood

$$
\sum_t w_t \log b_i(y_t)
$$

via `scipy.optimize.minimize` (minimizing the negative). This is not a shortcut around understanding —
it is the actual, standard way Student-t (and most non-Gaussian distributions) are fit in practice.
Gaussian's closed form is the special case among distributions, not the norm.
