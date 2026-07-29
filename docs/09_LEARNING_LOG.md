# 09_LEARNING_LOG.md

# Learning Log

**Project:** Bayesian Regime Detection
**Version:** 0.1
**Status:** Living Document (append-only)
**Last Updated:** 2026-07-21

> **Role of this document.** The Decision Log ([05](05_DECISION_LOG.md)) records *what was chosen and
> why*. This document records *what went wrong, what surprised us, and what was learned* — the
> "Reflection" and "Lessons Learned" steps required by every phase
> ([00_PROJECT_CHARTER](00_PROJECT_CHARTER.md#learning-strategy),
> [04_IMPLEMENTATION_ROADMAP](04_IMPLEMENTATION_ROADMAP.md#definition-of-done)). A decision is a fork in
> the road; a lesson is what the road taught us after taking it.

---

# How to Use This Log

- Append-only, like the Decision Log. Never rewrite a past entry's meaning — add a follow-up entry if
  understanding later changes.
- Log an entry whenever: a bug revealed a wrong mental model, a mathematical intuition turned out to be
  incomplete, a numerical/implementation surprise occurred (over/underflow, non-convergence, a sign
  error), or a synthetic-vs-real-data assumption broke.
- Do **not** log routine typos or trivial fixes — only things that changed how you understand the
  problem or the code.
- Every completed phase reviews this log as part of its Definition of Done.

## Entry Template

```markdown
## L-XXX — <short title>

- **Date:** YYYY-MM-DD
- **Phase:** <roadmap phase>
- **What happened:** The symptom — what broke, what looked wrong, what was surprising.
- **Why it happened:** The actual root cause (mathematical or implementation).
- **What was learned:** The corrected mental model or rule of thumb going forward.
- **Follow-up:** Any Decision Log entry, glossary term, or code-style rule this produced, if any.
```

---

# Entries

## L-001 — A missing `@abstractmethod` silently breaks the contract it's supposed to enforce

- **Date:** 2026-07-21
- **Phase:** 2
- **What happened:** `EmissionDistribution.pdf()` was correctly decorated with `@abstractmethod`, but
  `EmissionDistribution.sample()` was not. A subclass implementing only `pdf()` instantiated without
  error, and calling its inherited `sample()` silently returned `None` instead of failing.
- **Why it happened:** Python's `ABC` only blocks instantiation for methods actually decorated with
  `@abstractmethod`. Marking one method of an interface abstract does not protect the others — each
  method meant to be part of the contract needs its own decorator, individually. There is no way to
  declare "this whole interface is abstract" in one place.
- **What was learned:** A test like `test_cannot_be_instantiated_directly` is not sufficient on its own
  to prove an abstract base class is fully enforced — instantiability can still pass while one of
  several intended-abstract methods is silently concrete. Every method meant to be required must be
  checked (and ideally tested) individually, not assumed from the class's general shape.
- **Follow-up:** No new rule needed — this is the concrete incident that
  [01_ENGINEERING_PHILOSOPHY's Error Philosophy](01_ENGINEERING_PHILOSOPHY.md#error-philosophy)
  ("silent failures are discouraged") already exists to prevent.

## L-002 — A test that only checks a total can pass even when per-category logic is broken

- **Date:** 2026-07-21
- **Phase:** 3
- **What happened:** `plot_state_duration_histogram` called `ax.hist()` once, *outside* the per-state
  loop, combining every regime's run-lengths into a single, mislabeled series. The original test suite
  (returns axes, uses provided axes, includes a legend, bar heights sum to the total number of runs) all
  passed anyway.
- **Why it happened:** The "sum" test only checked the *total* run count across all regimes — a quantity
  that is identical whether the runs are combined into one series or correctly split into one series per
  regime. Testing an aggregate is a strictly weaker property than testing the structure that produces it;
  a completely wrong computation can still land on the right total.
- **What was learned:** For any function whose entire purpose is "distinguish between N groups," at least
  one test must verify that N *separate* results exist (e.g., one legend entry or one histogram series
  per regime), not just an aggregate over all of them combined. `plot_observations_by_regime`'s tests
  already did this correctly (`len(ax.patches) == n_states * bins`); that should be the default pattern
  for any "one series per category" plot, written before the aggregate test, not as an afterthought.
- **Follow-up:** No new documented rule — a testing habit to apply directly the next time a "per-group"
  visualization is built.

## L-003 — `log_sum_exp`'s max-subtraction is the entire reason log-space works, not a style choice

- **Date:** 2026-07-22
- **Phase:** 4
- **What happened:** Implementing `ForwardAlgorithm`'s recursive step required combining log-space
  forward variables through the transition matrix, and it wasn't initially clear why a hand-rolled
  `log_sum_exp` was necessary at all instead of, say, `log(sum(exp(x)))` computed directly.
- **Why it happened:** The whole point of working in log-space is to avoid underflow — but naively
  exponentiating, summing, and re-logging reintroduces the *exact same* underflow/overflow problem it was
  meant to solve: if every value being summed is very negative, every `exp(x_i)` underflows to `0.0`
  before the sum ever happens, and `log(0.0) = -∞`. This isn't obvious from the formula alone; it only
  becomes clear by tracing through what happens numerically when the inputs are extreme.
  `log_sum_exp`'s trick — subtract the max before exponentiating, add it back after — is what actually
  prevents this, and is not optional or stylistic.
- **What was learned:** Any summation that happens *inside* a log-space computation must go through this
  stabilization; "it's just a logarithm" is not enough reasoning to trust a log-space algorithm is
  actually numerically safe. The correctness of the whole Forward recursion depends on every such sum
  using `log_sum_exp`, not a subset of them.
- **Follow-up:** Already documented mathematically in
  [10_MATHEMATICAL_FOUNDATIONS](10_MATHEMATICAL_FOUNDATIONS.md#log_sum_exp-adding-numbers-that-are-stored-as-logarithms).
  This entry records that internalizing *why* took real back-and-forth, not that new material was needed.

## L-004 — Confusing "no previous timestep" with "no initial distribution needed"

- **Date:** 2026-07-22
- **Phase:** 4
- **What happened:** Implementing the base case `α_1(i) = π_i · b_i(y_1)` caused real confusion: since
  there is no `t=0` to transition from, it wasn't clear where `π` (the initial distribution) fits in, or
  why `α_1(i)` doesn't simply sum to 1 the way a normal probability distribution would.
- **Why it happened:** The transition matrix `A` only makes sense as "coming from a previous state" — but
  `π` isn't a transition at all. It is a separate, independent input to the model (a length-`N` vector,
  not a row of `A`), answering "what's the probability of each starting state" without reference to any
  prior step. Because every test so far had already constructed `π` for you, it was never obvious that
  `π` is just as much a value *you supply* as `A` is — not something the recursion derives on its own.
- **What was learned:** An HMM needs three independent pieces of information — `π`, `A`, and the emission
  distributions — none derivable from the others. `α_1(i)` does not sum to 1 because multiplying a
  genuine probability distribution (`π`, which does sum to 1) by state-dependent density values (`b_i`,
  which do not) breaks that property; only the normalized `filtered_probabilities` recovers it.
- **Follow-up:** Documented in
  [10_MATHEMATICAL_FOUNDATIONS](10_MATHEMATICAL_FOUNDATIONS.md#the-forward-variable) ("Why $\alpha_1(i)$
  does not sum to 1..."). Where `π`'s value ultimately comes from (fixed vs. estimated) is
  [Open Decision OD-C](05_DECISION_LOG.md), for Phase 8.

## L-005 — Whether `cumulative_log_likelihood` rises or falls depends on `std`, not "model quality"

- **Date:** 2026-07-22
- **Phase:** 4
- **What happened:** Seeing `cumulative_log_likelihood` increase over time (in a `std=0.01` example) was
  read as "the estimation is improving" — conflating it with a completely different concept (Baum-Welch's
  guarantee that likelihood never decreases across parameter-fitting *iterations*, Phase 8). Several
  explanation attempts didn't land — including, unhelpfully, contrasting it with Baum-Welch itself, a
  concept not yet built. What finally worked was going one level *more* concrete, not more abstract: the
  peak density of a Gaussian is $1/(\sigma\sqrt{2\pi})$, which exceeds $1$ once
  $\sigma < 1/\sqrt{2\pi} \approx 0.399$; since samples drawn from a Gaussian cluster near its mean by
  construction, a narrow $\sigma$ means most real observations land where density is highest, so their
  $\log b_i(y_t)$ is positive on average — confirmed empirically (mean `log_pdf` over 10,000 samples:
  $-1.417$ for $\sigma=1$, $+3.192$ for $\sigma=0.01$).
- **Why it happened:** `cumulative_log_likelihood` accumulates over **time**, within one Forward pass,
  under **fixed** parameters — nothing trains or updates. Whether it trends up or down is pure arithmetic
  (whether typical `log_pdf` terms are positive or negative, which depends only on $\sigma$ relative to
  the threshold above), with zero relationship to "how good" the model is or whether it is learning
  anything. Baum-Welch's "likelihood never decreases" is a genuinely different quantity along a different
  axis (iteration, not time) — bringing it up as a contrast added confusion instead of removing it.
- **What was learned:** (1) An abstract fact ("a density has no upper bound of 1, unlike a probability")
  only became intuitive once tied to a concrete, checkable number — the peak-density formula plus an
  empirical average over real samples settled it, where restating the idea in new words did not. (2) When
  an explanation isn't landing, reaching for a comparison to an unfamiliar, not-yet-built concept is more
  likely to compound confusion than resolve it — better to stay inside already-understood concrete
  material (here, the `log_alpha` table already walked through) and go one level *more* concrete, not one
  level more abstract.
- **Follow-up:** Documented in
  [10_MATHEMATICAL_FOUNDATIONS](10_MATHEMATICAL_FOUNDATIONS.md#gaussian-emission) — the $\sigma$ vs.
  peak-density threshold and its effect on `cumulative_log_likelihood`'s direction.

## L-006 — In a summed recursion, every factor that varies with the sum's index must be recomputed per term

- **Date:** 2026-07-23
- **Phase:** 5
- **What happened:** The first attempt at `BackwardAlgorithm.run()` computed a single emission `log_pdf`
  value using the *current* (source) state and added it **outside** the `log_sum_exp`, instead of
  computing one emission value per *destination* state $j$ and including it **inside** each term of the
  sum. This produced silently wrong numbers for short sequences (no crash — the test comparing against a
  hand-derived reference is what caught it) and only crashed with an `IndexError` on long sequences,
  because an unrelated second bug (indexing the transition matrix by time `t` instead of by state) was
  present at the same time and masked the first.
- **Why it happened:** The recursion $\beta_t(i) = \sum_j A_{ij} \cdot b_j(y_{t+1}) \cdot \beta_{t+1}(j)$
  has three factors inside the sum over $j$, and *all three* depend on $j$ — not just the ones that look
  like they obviously should. It's tempting to compute "the" emission once using whichever state variable
  is already in scope (here, the source state, called `state`) — valid only if that term doesn't actually
  vary with the thing being summed over. Here it does: $b_j(y_{t+1})$ differs for every destination $j$,
  so it must be recomputed once per term of the sum, not once per outer state.
- **What was learned:** Before coding any formula with a $\Sigma$, check explicitly which of the summed
  factors vary with the sum's index — every one that does must be represented as a vector matching that
  index's range, not a scalar borrowed from a different, already-in-scope variable. A wrong-but-plausible
  scalar substitution can look fine at a glance and even produce *some* number without erroring, revealing
  itself as wrong only through numeric comparison against an independent reference, or on inputs large
  enough to expose a second, unrelated bug.
- **Follow-up:** No new rule — reinforces why `test_matches_manual_computation_for_a_small_toy_example`
  (comparison against a hand-derived reference) catches recursion bugs that produce a number without
  crashing, which a "does it run" check alone would miss.

## L-007 — Understanding the math does not guarantee correctly wiring already-built pieces together

- **Date:** 2026-07-23
- **Phase:** 8
- **What happened:** Implementing `BaumWelchTrainer` took considerably longer and hit more bugs than any
  previous phase, despite the underlying theory (EM, the E-step/M-step split) being genuinely understood
  going in. Almost none of the bugs were mathematical: a stray `from sklearn.covariance import
  log_likelihood` (an uninstalled, irrelevant dependency) that would have crashed the module on import; a
  keyword argument name mismatch calling `ForwardAlgorithm`; `PosteriorDecoder.decode()` called with an
  extra, unsupported `observations` argument; `GaussianEmission.fit()` called with the wrong keyword
  (`gamma` instead of `weights`) and, separately, passed the whole `ObservationSequence` container instead
  of its underlying `.observations` array; and a full E-step computation (`PairwisePosterior`) duplicated
  needlessly. Every one of these was a previously-solved, independently-tested component being called
  incorrectly, not a misunderstanding of what Baum-Welch computes.
- **Why it happened:** Baum-Welch is the first algorithm in this project that is purely *orchestration* —
  it does not introduce new mathematical machinery so much as call four already-built, already-correct
  components (`ForwardAlgorithm`, `BackwardAlgorithm`, `PosteriorDecoder`, `PairwisePosterior`) plus
  `GaussianEmission.fit()`, in the right order, with the right argument names and the right types, inside
  a loop. That is a different skill from deriving or implementing any one of those pieces individually,
  and it has its own distinct failure mode: passing a container object where the code inside expects the
  array it wraps, or a keyword name that was never verified against the callee's actual signature.
- **What was learned:** "I understand the math" and "I can correctly wire multiple independently-correct
  components together" are separate competencies — get the second wrong and every symptom still shows up
  as a runtime error, indistinguishable at a glance from an actual algorithmic mistake, until each call
  site is checked against the real signature of what it's calling.
- **Follow-up:** No new rule — a reminder to check actual call signatures (not the shape of the formula)
  first when integrating multiple already-tested components, since that is where this phase's bugs
  concentrated.
