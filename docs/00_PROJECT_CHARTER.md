# 00_PROJECT_CHARTER.md

# Bayesian Regime Detection — Project Charter

**Version:** 0.2
**Status:** Living Document
**Last Updated:** 2026-07-21

> **Role of this document.** The charter answers **what** this project is and **why** it exists.
> How engineering decisions are made lives in [01_ENGINEERING_PHILOSOPHY](01_ENGINEERING_PHILOSOPHY.md).
> The mathematical problem lives in [02_PROJECT_CONTEXT](02_PROJECT_CONTEXT.md).
> To avoid contradictions, principles are defined in exactly one document and referenced elsewhere.

---

# Purpose

The objective is **not** to implement a Hidden Markov Model.

The objective is to **learn, understand, implement, document and extend** probabilistic regime detection models from first principles.

The final product should become a reusable probabilistic modeling library capable of detecting hidden regimes in financial time series, with an initial focus on the Colombian exchange rate (TRM).

The repository is expected to evolve naturally:

```
Synthetic Hidden Markov Models
  → Classical HMM
    → Markov Switching Models
      → Bayesian Hidden Markov Models
        → Financial Regime Detection
          → Probabilistic Forecasting
```

**The learning process is considered as important as the final implementation.** Implementation is treated as *evidence* that understanding has been achieved — not as the goal itself.

---

# Primary Goal

Build a complete Bayesian Regime Detection framework while understanding every mathematical and computational component involved.

This project intentionally avoids black-box learning. Every algorithm must be understood before it is used.

---

# Educational Principle

The repository is built around one rule:

> **Never implement something that is not understood.**

If a mathematical concept is unclear, implementation stops until the concept is understood. Learning has priority over coding speed.

---

# Learning Strategy

Every new algorithm follows the same pipeline:

1. **Motivation** — Why does this algorithm exist? What problem does it solve?
2. **Mathematical intuition** — Understand the idea without equations.
3. **Mathematical formulation** — Study the equations.
4. **Software architecture** — Design the implementation before writing code.
5. **Implementation** — Write the code.
6. **Validation** — Verify correctness on synthetic data first (see [02_PROJECT_CONTEXT](02_PROJECT_CONTEXT.md#why-synthetic-data-comes-first)).
7. **Documentation** — Record what was learned.
8. **Reflection** — Document mistakes; improve the architecture if necessary.

The per-phase execution of this pipeline is detailed in [04_IMPLEMENTATION_ROADMAP](04_IMPLEMENTATION_ROADMAP.md).

---

# Scope

**Current scope**

- ✔ Hidden Markov Models
- ✔ Gaussian emissions
- ✔ Synthetic data
- ✔ Forward algorithm
- ✔ Backward algorithm
- ✔ Viterbi algorithm
- ✔ Baum-Welch (Expectation Maximization)
- ✔ Financial regime detection (TRM)

**Future scope**

- ☐ Bayesian HMM
- ☐ PyMC implementation
- ☐ Hidden Semi-Markov Models
- ☐ Student-t emissions
- ☐ Markov Switching Autoregressive models
- ☐ Regime-aware forecasting
- ☐ TRM production model

---

# What This Project Is NOT

- It is **not** a wrapper around `hmmlearn`.
- It is **not** a tutorial.
- It is **not** code copied from textbooks.
- It is **not** focused on obtaining results as quickly as possible.

The objective is to understand and build every important component.

---

# Success Criteria

The project is successful if:

- The implementation works.
- The mathematics is understood.
- The architecture remains extensible.
- The documentation explains every important decision (see [05_DECISION_LOG](05_DECISION_LOG.md)).
- Another contributor can continue the project without any external explanation.

That last point is load-bearing: every document must be **self-contained** and must never assume a previous conversation.

---

# Guiding Principle

```
Understanding > Implementation > Optimization > Performance
```

Performance improvements are meaningless if the mathematical foundations are not fully understood.

---

# Document Index

| Doc | Role |
|-----|------|
| [00_PROJECT_CHARTER](00_PROJECT_CHARTER.md) | What the project is and why it exists (this document). |
| [01_ENGINEERING_PHILOSOPHY](01_ENGINEERING_PHILOSOPHY.md) | How engineering decisions are made. Normative. |
| [02_PROJECT_CONTEXT](02_PROJECT_CONTEXT.md) | The mathematical problem, independent of implementation. |
| [03_ARCHITECTURE](03_ARCHITECTURE.md) | Software structure, module responsibilities, dependency rules. |
| [04_IMPLEMENTATION_ROADMAP](04_IMPLEMENTATION_ROADMAP.md) | Phase-by-phase implementation plan. |
| [05_DECISION_LOG](05_DECISION_LOG.md) | Record of every important decision and its rationale. |
| [07_GLOSSARY](07_GLOSSARY.md) | Single source of truth for definitions and notation. |
| [09_LEARNING_LOG](09_LEARNING_LOG.md) | Record of mistakes, surprises, and lessons learned. |
| [10_MATHEMATICAL_FOUNDATIONS](10_MATHEMATICAL_FOUNDATIONS.md) | Derivations and mathematical justification for every implemented algorithm. |
