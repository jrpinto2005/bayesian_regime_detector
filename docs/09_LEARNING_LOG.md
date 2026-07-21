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
