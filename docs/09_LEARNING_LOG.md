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

None yet. The project has completed documentation scaffolding (Phase 0) but no algorithmic code has
been written. The first entries are expected during **Phase 1 (Synthetic World)**, most likely around:

- Reproducibility surprises with random seeds across `numpy.random.Generator` instances.
- Transition-matrix sampling edge cases (e.g., near-absorbing states when persistence is very high).

This section will be updated as real lessons are learned — entries are not pre-written speculatively.
