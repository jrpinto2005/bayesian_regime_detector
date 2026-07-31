# 01_ENGINEERING_PHILOSOPHY.md

# Engineering Philosophy

**Project:** Bayesian Regime Detection
**Version:** 0.2
**Status:** Living Document (Normative)
**Last Updated:** 2026-07-21

> **Role of this document.** This is the single, normative source for **how** engineering decisions are made.
> *Why* the project exists is in [00_PROJECT_CHARTER](00_PROJECT_CHARTER.md).
> *What* the mathematical problem is lives in [02_PROJECT_CONTEXT](02_PROJECT_CONTEXT.md).
> Concrete module boundaries live in [03_ARCHITECTURE](03_ARCHITECTURE.md).
> Unless a decision is explicitly justified and recorded in [05_DECISION_LOG](05_DECISION_LOG.md), contributors follow the principles here.

---

# Engineering Priorities

Every engineering decision satisfies this priority order:

```
Mathematical Correctness
  → Conceptual Clarity
    → Architecture Quality
      → Maintainability
        → Performance
          → Optimization
```

Performance optimizations must never reduce readability or mathematical transparency unless there is a demonstrated need, and that need is recorded in the [Decision Log](05_DECISION_LOG.md).

---

# Engineering Mindset

Treat the repository as a research laboratory. Every new component must answer:

- What problem does it solve?
- Why is this solution mathematically valid?
- Why is this implementation architecturally appropriate?
- What assumptions does it introduce?
- What limitations does it have?
- How can it evolve?

If these cannot be answered, implementation pauses until they can.

---

# Design Philosophy: One Mathematical Object → One Software Object

Software should mirror mathematics. Each mathematical object corresponds to one software object. This is the **single home** for this mapping; other documents reference it rather than repeating it.

| Mathematical Object | Software Object |
|---------------------|-----------------|
| Hidden Markov Model | `HiddenMarkovModel` |
| Transition Matrix | `TransitionMatrix` |
| Gaussian Distribution | `GaussianEmission` |
| Posterior Distribution | `PosteriorDistribution` |
| Forward Algorithm | `ForwardAlgorithm` |
| Backward Algorithm | `BackwardAlgorithm` |
| Viterbi Algorithm | `ViterbiDecoder` |
| Expectation Maximization | `BaumWelchTrainer` |

This one-to-one mapping improves readability and simplifies future extensions. The implementation should read almost like a probability textbook.

---

# Separation of Responsibilities

Each class has exactly one conceptual responsibility.

**Bad** — one class does everything:

```
HMM
 ├── Generates synthetic data
 ├── Computes Gaussian densities
 ├── Implements Forward
 ├── Implements Viterbi
 └── Creates plots
```

**Good** — one responsibility per component:

```
SyntheticGenerator · GaussianEmission · TransitionMatrix
ForwardAlgorithm · BackwardAlgorithm · ViterbiDecoder · HiddenMarkovModel
```

The `HiddenMarkovModel` orchestrates components; it does not implement every detail.

---

# Avoid Utility Classes

Files such as `utils.py`, `helpers.py`, `misc.py` are discouraged. If functionality deserves to exist, it deserves a proper abstraction. Poor naming usually signals missing architecture.

---

# Explicitness over Cleverness

Variable names communicate mathematical meaning. Inside implementation code:

- `transition_probability`, not `p`
- `current_state`, not `s`
- `hidden_state`, not `hs`

Never compress code only to reduce line count. Future readers should understand the implementation without reading a textbook.

---

# Naming Conventions

This is the **single home** for naming rules (referenced from [03_ARCHITECTURE](03_ARCHITECTURE.md)).

- **Classes:** `PascalCase` — and named after the mathematical object they represent.
- **Methods / functions:** `snake_case`.
- **Variables:** descriptive; avoid abbreviations.

| Good | Bad |
|------|-----|
| `transition_probability` | `tp` |
| `posterior_probability` | `p` |
| `hidden_state` | `hs`, `x1` |

**States** are integers internally, but documentation and user-facing names refer to *Low Volatility Regime* / *High Volatility Regime*, never *State 0* / *State 1*. State numbering is an implementation detail. Canonical terms live in [07_GLOSSARY](07_GLOSSARY.md).

---

# Comments

Comments explain **WHY**, not **WHAT**. The code itself explains WHAT.

```python
# Bad:
# Compute Gaussian PDF

# Good:
# Emission probabilities are computed independently per hidden state
# because observations are conditionally independent given the state.
```

---

# Documentation Rules

Documentation is part of the implementation. Every public class answers:

- What mathematical object does it represent?
- Why does it exist?
- What assumptions does it make?
- What are its inputs and outputs?
- How does it interact with other components?

---

# Learning Before Coding, and Incremental Development

Before implementing any algorithm, understand (1) the intuition, (2) the mathematics, (3) the computational procedure. Implementation by imitation is discouraged.

Build incrementally. Never implement the full HMM at once. Preferred sequence:

```
SyntheticGenerator → GaussianEmission → TransitionMatrix
  → Forward → Backward → Posterior → Viterbi
    → Baum-Welch → Classical HMM → Bayesian HMM
```

Each stage is validated independently before the next begins.

---

# Dependency Philosophy

External libraries are introduced only when they add meaningful value.

| Library | Status | Reason |
|---------|--------|--------|
| NumPy | Accepted | Efficient numerical computation. |
| SciPy | Accepted | Reference implementations and numerical utilities. |
| `hmmlearn` | Accepted for applied work (Phase 11+) | Discouraged through Phases 1–9 so HMM internals would be understood first; allowed for validation only in Phase 10. That understanding goal is met — [D-019](05_DECISION_LOG.md) extends it to practical/applied classical-HMM work (Phase 11's TRM application) going forward. The from-scratch implementation remains in the codebase as the teaching reference and is not deleted. |
| PyMC | Deferred | Bayesian implementation belongs to a later stage (Phase 12). |

Any change to this table is a decision to be recorded in [05_DECISION_LOG](05_DECISION_LOG.md).

---

# Validation and Testing Philosophy

Every module must be **independently testable**. `GaussianEmission` is testable without the HMM; `TransitionMatrix` without emissions; `Forward` and `Backward` in isolation. This dramatically simplifies debugging. Integration testing is never a substitute for component validation.

Per-component validation strategy:

| Component | Validate |
|-----------|----------|
| `GaussianEmission` | PDF values against a reference. |
| `TransitionMatrix` | Stochastic constraints (rows sum to one). |
| `ForwardAlgorithm` | Probability propagation / normalization. |
| `BackwardAlgorithm` | Recursive computation, coherence with Forward. |
| `ViterbiDecoder` | Optimal state sequence on known toy examples. |
| `BaumWelchTrainer` | Monotone likelihood; recovered parameters ≈ true values. |

Every algorithm must succeed on synthetic data before it touches real data. No exceptions. (Rationale: [02_PROJECT_CONTEXT](02_PROJECT_CONTEXT.md#why-synthetic-data-comes-first).)

---

# Error Philosophy

Errors are expected, and mistakes are documented rather than hidden. Whenever an implementation fails, record: what happened, why, what was learned, how it was fixed. The objective is to accumulate knowledge, not merely produce working code.

Mathematical inconsistencies must raise explicit exceptions (invalid transition matrix, negative variance, probability outside `[0, 1]`, rows not summing to one). Silent failures are forbidden.

---

# Decision Logging

Every important engineering decision is recorded in [05_DECISION_LOG](05_DECISION_LOG.md) using the ADR format defined there (context → alternatives → decision → rationale). Future contributors should never have to guess why a decision was made.

---

# Refactoring, Backward Compatibility, and Code Reviews

**Refactoring** is encouraged, but the architecture evolves only for a clear conceptual improvement. Avoid premature generalization and unnecessary abstraction.

**Backward compatibility:** during the educational stages, breaking changes are acceptable — clarity beats API stability. Once the Bayesian implementation begins, the architecture stabilizes.

**Code reviews** prioritize, in order:

```
Mathematical correctness → Conceptual correctness → Architecture
  → Documentation → Style → Performance
```

Style issues must never dominate a technical review.

---

# Human + AI Collaboration

This repository explicitly assumes multiple contributors: human developers and multiple LLMs (ChatGPT, Claude, Gemini, Copilot, Cursor, future systems). This section is the **single home** for collaboration rules. *(When a dedicated `06_CONTRIBUTOR_GUIDE` is created, this section moves there and this becomes a pointer.)*

**No contributor owns the documentation.** All contributors maintain a shared knowledge base.

Every contributor — human or AI — must:

- Never assume previous conversations or undocumented design decisions.
- Prefer improving existing documents over creating redundant ones.
- Explain reasoning; distinguish facts from opinions; state uncertainty explicitly.
- Challenge incorrect assumptions respectfully.

**AI assistants act as teachers, architects, reviewers, and collaborators — not code generators.** Their objective is to improve understanding, not to replace learning. Complete implementations must never substitute for conceptual understanding.

When contributors disagree, the repository records the competing alternatives, their tradeoffs, the chosen decision, and the rationale in the [Decision Log](05_DECISION_LOG.md). Engineering disagreements are valuable historical information.

---

# Test-First Workflow

For every new increment of behavior, tests are written **before** implementation, with this division
of labor:

1. The AI collaborator writes a small, focused set of tests for the *next* increment of behavior —
   not for an entire phase or component at once.
2. The human contributor implements against those tests and runs `pytest` directly for immediate,
   self-serve feedback. No round-trip through the AI is required to know whether an attempt is correct.
3. Once the tests pass, the human reports back. The AI reviews what tests cannot catch: architecture,
   documentation, mathematical framing — per the [Code Reviews](#refactoring-backward-compatibility-and-code-reviews)
   priority order above.

**Tests are written incrementally, not upfront in bulk.** A full test suite written before a single
line of implementation exists tends to encode assumptions about the design that the design itself
hasn't earned yet — the moment implementation reveals a better shape (a field that shouldn't exist, a
parameter that shouldn't be required), tests written too far ahead become part of the problem instead
of the safety net. Writing one small slice of tests at a time keeps the tests and the design honest
with each other.

This does not replace the [Validation and Testing Philosophy](#validation-and-testing-philosophy)
above — it only fixes *when* tests are written relative to implementation, and *who* writes them. See
[D-008](05_DECISION_LOG.md) for the concrete incident that motivated this.

---

# Commit Ownership

Commit authorship follows who wrote the change:

- The AI collaborator commits test files as soon as they are written — before the human implements
  against them — and commits mechanical style/lint fixes (import ordering, line wrapping, other
  auto-fixable `ruff` findings) as soon as they are made, ideally before further edits land on top of
  the same file.
- The human commits their own implementation once it satisfies the tests. This includes everything
  else not explicitly delegated above — documentation, architecture calls, and any other production
  code.

The reasoning: manually running `git commit` for content one did not write — a test one didn't design,
a formatting fix one didn't make — is friction without learning value, which contradicts this project's
priority on understanding over process overhead. See [D-009](05_DECISION_LOG.md) for the incident that
motivated this and its limits.

---

# Final Engineering Principle

Every line of code should make the project easier to understand. If new code makes the mathematics harder to understand, the implementation is reconsidered.

Understanding is the primary deliverable. Everything else is a consequence.
