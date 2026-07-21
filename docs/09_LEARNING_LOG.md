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
