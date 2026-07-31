# 05_DECISION_LOG.md

# Decision Log

**Project:** Bayesian Regime Detection
**Version:** 0.1
**Status:** Living Document (append-only)
**Last Updated:** 2026-07-21

> **Role of this document.** The Decision Log is the **architectural memory** of the project. It records
> *why* every important decision was made, so that no future contributor — human or AI — ever has to
> guess. Decision logging is required by [01_ENGINEERING_PHILOSOPHY](01_ENGINEERING_PHILOSOPHY.md#decision-logging).

---

# How to Use This Log

- Each decision gets a unique, permanent id: `D-001`, `D-002`, …
- The log is **append-only**. A decision is never edited to change its meaning. If a decision is
  reversed, add a **new** entry that *supersedes* the old one, and mark the old one `Superseded by D-XXX`.
- Record a decision whenever a choice is **non-obvious**, **hard to reverse**, or **someone could
  reasonably disagree**. Do not log trivia the code already makes obvious.
- A decision that involved disagreement between contributors must list the competing alternatives and
  their tradeoffs (per [01_ENGINEERING_PHILOSOPHY](01_ENGINEERING_PHILOSOPHY.md#human--ai-collaboration)).

## Entry Template

```markdown
## D-XXX — <short title>

- **Date:** YYYY-MM-DD
- **Status:** Accepted | Superseded by D-YYY | Deprecated
- **Phase:** <roadmap phase, if applicable>
- **Context:** What situation forced a decision? What constraints applied?
- **Alternatives considered:**
  - Option A — pros / cons
  - Option B — pros / cons
- **Decision:** What was chosen.
- **Rationale:** Why this option, given the project's priorities.
- **Consequences:** What this enables or forecloses; what to revisit later.
```

---

# Decisions

## D-001 — Implement HMM internals from first principles instead of using a library

- **Date:** 2026-07-21
- **Status:** Accepted
- **Phase:** Charter
- **Context:** A working HMM is available off-the-shelf (`hmmlearn`, `pomegranate`). The project could
  reach financial results far faster by using one.
- **Alternatives considered:**
  - Use `hmmlearn` directly — fast results, but the algorithms remain a black box.
  - Implement Forward/Backward/Viterbi/Baum-Welch from scratch — slow, but every component is understood.
- **Decision:** Implement from first principles. `hmmlearn`/`pomegranate` are allowed **only** as
  external references for validation in Phase 10.
- **Rationale:** The primary deliverable is understanding, not speed ([00_PROJECT_CHARTER](00_PROJECT_CHARTER.md#guiding-principle)).
- **Consequences:** Slower to first result; much stronger conceptual foundation. Revisit only if a
  component proves too costly to implement correctly.

## D-002 — Synthetic data before real data

- **Date:** 2026-07-21
- **Status:** Accepted
- **Phase:** 1
- **Context:** Real financial data never reveals the true hidden state, so algorithm correctness cannot
  be verified directly against it.
- **Alternatives considered:**
  - Start with TRM data — motivating, but no ground truth to validate against.
  - Start with a synthetic generator — artificial, but hidden states are known.
- **Decision:** Every algorithm must pass synthetic validation before touching TRM data.
- **Rationale:** Known ground truth enables controlled experiments and debugging
  ([02_PROJECT_CONTEXT](02_PROJECT_CONTEXT.md#why-synthetic-data-comes-first)).
- **Consequences:** Requires building and maintaining a `SyntheticGenerator` before any inference code.

## D-003 — Two hidden states, interpreted as volatility regimes

- **Date:** 2026-07-21
- **Status:** Accepted
- **Phase:** 1
- **Context:** The number of regimes must be fixed for the first implementation.
- **Alternatives considered:**
  - Two states (low / high volatility) — simplest non-trivial case.
  - Three or more states — richer, but harder to validate and interpret early on.
- **Decision:** Two states, distinguished primarily by the magnitude of observed returns (variance),
  with mean differences playing a secondary role.
- **Rationale:** Minimizes conceptual complexity while remaining a meaningful regime problem.
- **Consequences:** The architecture must still support an arbitrary number of states so this can be
  relaxed later without redesign.

## D-004 — Gaussian emissions for the first implementation

- **Date:** 2026-07-21
- **Status:** Accepted
- **Phase:** 2
- **Context:** Financial returns exhibit heavy tails, asymmetry and volatility clustering that a Gaussian
  does not capture well.
- **Alternatives considered:**
  - Gaussian emissions — imperfect for returns, but simple and easy to debug.
  - Student-t / mixture emissions — more realistic, more moving parts.
- **Decision:** Start with Gaussian emissions, behind an `EmissionDistribution` abstraction so they can
  be swapped later.
- **Rationale:** Lets the project focus on HMM mechanics rather than emission modeling.
- **Consequences:** Expect poor tail behavior on real data. Student-t / mixtures deferred to Phase 13.

## D-005 — Emission distribution as an abstraction, not baked into the HMM

- **Date:** 2026-07-21
- **Status:** Accepted
- **Phase:** 2
- **Context:** The HMM needs emission probabilities but should not be tied to Gaussian mathematics.
- **Alternatives considered:**
  - HMM computes Gaussian densities directly — fewer classes, tight coupling.
  - HMM depends on an `EmissionDistribution` interface — one more abstraction, but swappable emissions.
- **Decision:** The HMM depends on the `EmissionDistribution` abstraction; `GaussianEmission` is one
  implementation.
- **Rationale:** Extensibility is an architectural success criterion ([03_ARCHITECTURE](03_ARCHITECTURE.md#extensibility-goals)).
- **Consequences:** Slightly more indirection now; Student-t / mixtures require no HMM changes later.

## D-006 — Dependencies limited to NumPy and SciPy for the classical stages

- **Date:** 2026-07-21
- **Status:** Accepted
- **Phase:** 0
- **Context:** A dependency policy is needed before any code is written.
- **Alternatives considered:**
  - Minimal stack (NumPy + SciPy) — full control, everything visible.
  - Rich stack (add `hmmlearn`, PyMC early) — faster, but hides internals.
- **Decision:** NumPy and SciPy only for the classical HMM. `hmmlearn` for validation (Phase 10); PyMC
  for the Bayesian stage (Phase 12).
- **Rationale:** Keeps the internals transparent during the educational stages
  ([01_ENGINEERING_PHILOSOPHY](01_ENGINEERING_PHILOSOPHY.md#dependency-philosophy)).
- **Consequences:** Some numerical utilities must be written by hand rather than imported.

## D-007 — Removed `utils/` from the repository structure; adopted a `src/` package layout

- **Date:** 2026-07-21
- **Status:** Accepted
- **Phase:** 0
- **Context:** While scaffolding Phase 0, [03_ARCHITECTURE](03_ARCHITECTURE.md) was found to list a
  `utils/` folder under `src/`, directly contradicting the "Avoid Utility Classes" rule in
  [01_ENGINEERING_PHILOSOPHY](01_ENGINEERING_PHILOSOPHY.md#avoid-utility-classes). Also, the repository
  had no importable package name, which `pyproject.toml` requires.
- **Alternatives considered:**
  - Keep `utils/` — convenient dumping ground, but violates the project's own stated principle.
  - Drop `utils/`; if a function needs a home, it belongs to the module whose mathematical object it
    serves — consistent with the "poor naming signals missing architecture" rule.
- **Decision:** Removed `utils/` from the architecture diagram. Adopted `src/bayesian_regime_detector/`
  as the installable package (standard `src/` layout), containing the nine conceptual modules only.
- **Rationale:** A documentation inconsistency left uncorrected becomes a silent invitation to violate
  the philosophy the first time someone needs "somewhere to put a helper."
- **Consequences:** Any future function that seems to need a generic home is a signal to reconsider which
  mathematical object it actually belongs to, or whether a new, properly named module is needed.

## D-008 — Tests are written by the AI collaborator, before implementation, in small increments

- **Date:** 2026-07-21
- **Status:** Accepted
- **Phase:** 1
- **Context:** During the first `generate_observations()` increment, the human implemented against an
  already-changed constructor signature (`means`/`stds` added as required arguments) without updating
  the pre-existing tests, and carried over a field (`n_states`) from `HiddenStateSequence` that did not
  belong on `ObservationSequence` — a straightforward copy-paste residue. Both were caught only because
  the AI reviewer happened to run the full suite after the fact.
- **Alternatives considered:**
  - Test-after (human implements, tests get written or updated afterward) — how the first increment
    worked; leaves a gap where an implementation can silently drift from intent until someone remembers
    to test it.
  - Test-first, all tests for a whole phase written upfront — gives a complete target early, but risks
    encoding design assumptions before the design has been through real implementation. Does not fit an
    educational project where the design is meant to be discovered, not dictated in advance.
  - Test-first, incremental — tests for only the next small slice of behavior, written by the AI, run
    by the human. **Chosen.**
- **Decision:** For every new increment of behavior, the AI collaborator writes a small, focused set of
  tests before the human implements. The human implements against them and runs `pytest` directly for
  immediate feedback. Tests are written one increment at a time, never in bulk for an entire component
  or phase. Full rule: [01_ENGINEERING_PHILOSOPHY](01_ENGINEERING_PHILOSOPHY.md#test-first-workflow).
- **Rationale:** This closes the exact gap that caused the `n_states` bug and the silently broken old
  tests — the tests would have surfaced both immediately, before the human believed the implementation
  was finished.
- **Consequences:** The AI's role shifts, for implementation increments, from after-the-fact reviewer to
  upfront spec-writer. The human remains the sole author of production code
  ([01_ENGINEERING_PHILOSOPHY](01_ENGINEERING_PHILOSOPHY.md#human--ai-collaboration)). Supersedes the ad
  hoc test-after pattern used for `generate_hidden_states()`, Phase 1's first increment.

## D-009 — The AI collaborator commits tests and mechanical style/lint fixes; the human commits everything else

- **Date:** 2026-07-21
- **Status:** Accepted
- **Phase:** 1
- **Context:** Since [D-008](05_DECISION_LOG.md) took effect, every commit in the repository's history
  was made by the human — including commits whose content was entirely AI-authored (e.g. test files
  written under the Test-First Workflow, and mechanical `ruff` import-order / line-length fixes). The
  human was manually running `git commit` for changes they did not write.
- **Alternatives considered:**
  - Human commits everything — simplest git model, but forces manual work for content the human did not
    author, with no learning benefit attached to that work.
  - AI commits everything, including the human's implementation — removes all friction, but blurs
    authorship in the history of a project whose own philosophy treats understanding — and therefore
    who-wrote-what — as a first-class concern.
  - Split by authorship: AI commits tests and mechanical style/lint fixes; human commits implementation
    and everything else. **Chosen.**
- **Decision:** The AI collaborator commits test files as soon as they are written (ahead of
  implementation, per D-008), and commits mechanical style/lint fixes as soon as they are made. The
  human commits their own implementation and everything not explicitly delegated. Full rule:
  [01_ENGINEERING_PHILOSOPHY](01_ENGINEERING_PHILOSOPHY.md#commit-ownership).
- **Rationale:** Commit authorship should track actual authorship. Typing `git commit` for content one
  did not write is process overhead without understanding gained — exactly the kind of cost this
  project's priorities (see [00_PROJECT_CHARTER](00_PROJECT_CHARTER.md#guiding-principle)) argue against
  paying.
- **Consequences:** A style/lint fix made inside a file the human is actively editing can only be
  isolated into its own clean commit if it is committed *before* further edits land on top of it — this
  rule applies going forward from the moment a fix is made, not retroactively to changes already mixed
  into an uncommitted or already-committed snapshot.

## D-010 — GaussianEmission computes its density via `scipy.stats.norm`, not a hand-written formula

- **Date:** 2026-07-21
- **Status:** Accepted
- **Phase:** 2
- **Context:** [D-001](05_DECISION_LOG.md) commits the project to implementing the HMM's own algorithms
  (Forward, Backward, Viterbi, Baum-Welch) from first principles rather than an off-the-shelf HMM
  library. Phase 2 raises a narrower question: does that same commitment extend to the Gaussian
  probability density itself — a standard formula, not specific to what makes an HMM an HMM?
- **Alternatives considered:**
  - Hand-written PDF formula (`1/(σ√(2π)) · exp(-(x-μ)²/(2σ²))`) — mirrors the equation directly in
    code, but re-derives a formula with no learning value specific to this project's goals.
  - `scipy.stats.norm.pdf` — SciPy is already an accepted dependency specifically for "reference
    implementations and numerical utilities"
    ([01_ENGINEERING_PHILOSOPHY](01_ENGINEERING_PHILOSOPHY.md#dependency-philosophy)). Sampling already
    delegates to `numpy.random.Generator.normal` in the synthetic module without objection. **Chosen.**
- **Decision:** `GaussianEmission.pdf()` delegates to `scipy.stats.norm.pdf`, wrapped behind the
  `GaussianEmission` class so the mathematical *object* is still hand-designed even though the numeric
  primitive is not. D-001's "first principles" commitment applies to the HMM's own algorithms — the part
  genuinely novel to this project — not to reimplementing already-standard probability formulas.
- **Rationale:** Learning value is concentrated in the HMM mechanics, not in re-deriving a Gaussian PDF.
- **Consequences:** Precedent for future emissions (Student-t, mixtures) to also delegate their density
  computation to SciPy/NumPy primitives. If `log_pdf` is later needed for Forward/Backward numerical
  stability (Open Decision OD-A below), it should be added then, not preemptively now.

## D-011 — TransitionMatrix is built standalone in Phase 3; SyntheticGenerator is not refactored to use it yet

- **Date:** 2026-07-21
- **Status:** Accepted
- **Phase:** 3
- **Context:** `SyntheticGenerator` (Phase 1) already validates and samples from a raw transition matrix
  inline, duplicating what the new, formal `TransitionMatrix` class (Phase 3) does. The duplication is
  real but small (roughly 10 lines of validation logic).
- **Alternatives considered:**
  - Refactor `SyntheticGenerator` now to accept a `TransitionMatrix` instead of a raw `np.ndarray` —
    removes the duplication immediately, but changes `SyntheticGenerator`'s public constructor and
    ripples through every already-passing Phase 1 test, for a benefit that doesn't materialize until a
    later phase actually needs to share the object.
  - Build `TransitionMatrix` standalone now; leave `SyntheticGenerator` as-is; consolidate when the
    classical `HiddenMarkovModel` (Phase 9) genuinely needs to share a `TransitionMatrix` instance
    between the synthetic generator and the inference algorithms. **Chosen.**
- **Decision:** `TransitionMatrix` is implemented as a new, standalone class in Phase 3.
  `SyntheticGenerator`'s inline validation is left untouched for now.
- **Rationale:** The refactor's benefit (one shared object instead of two validators) only pays off once
  a second real consumer exists. Refactoring before that consumer exists is the "premature
  generalization" [01_ENGINEERING_PHILOSOPHY](01_ENGINEERING_PHILOSOPHY.md#refactoring-backward-compatibility-and-code-reviews)
  explicitly warns against.
- **Consequences:** Two places validate "rows sum to one" until Phase 9. This is a known, deliberate,
  temporary duplication — revisit when `HiddenMarkovModel` is built.

---

## D-012 — Forward/Backward recursions computed in log-space, with a hand-implemented log-sum-exp

- **Date:** 2026-07-21
- **Status:** Accepted (resolves Open Decision OD-A and OD-B)
- **Phase:** 4
- **Context:** The Forward algorithm's `α_t(i)` shrinks geometrically over time — a product of ever more
  probabilities below 1 — and underflows to exactly `0.0` in raw probability space for even moderately
  long sequences. A numerically stable approach is mandatory, not optional: it is Phase 4's own
  "Numerical stability" functional requirement, not a nice-to-have.
- **Alternatives considered:**
  - Scaling factors (the classical Rabiner 1989 approach) — avoids logarithms in the recursion itself,
    but requires a second, easy-to-get-wrong bookkeeping mechanism (per-step scaling constants) to
    recover the actual log-likelihood at the end.
  - Log-space with `scipy.special.logsumexp` — numerically robust, but delegates the one piece of math
    this phase exists to teach (the max-subtraction stabilization trick) to a library call.
  - Log-space with a **hand-implemented** `log_sum_exp` — same robustness, but the stabilization trick is
    implemented and understood directly, not imported. **Chosen.**
- **Decision:** The Forward algorithm (and later Backward, Baum-Welch) work entirely in log-space. A
  small, hand-written `log_sum_exp` function implements `max(x) + log(sum(exp(x - max(x))))` directly.
  Probability tables use shape `(T, n_states)` — time as the outer axis — matching how
  `HiddenStateSequence.states` is already time-indexed first, and how the recursion naturally proceeds
  one time step (one row) at a time.
- **Rationale:** Unlike [D-010](05_DECISION_LOG.md) (the Gaussian PDF — a standard formula with no
  learning value specific to this project), numerical stability *is* an explicit learning objective of
  this phase — the roadmap lists it as a first-class functional requirement. Hand-implementing
  `log_sum_exp` is exactly the kind of algorithm this project exists to understand, not a re-derivation of
  an unrelated formula.
- **Consequences:** `EmissionDistribution`/`GaussianEmission` need a `log_pdf()` method (anticipated in
  D-010's own "Consequences" note — this is that moment). `ForwardTable` stores `log_alpha`, not `alpha`.
  Resolves both OD-A and OD-B.

## D-013 — Introduce `10_MATHEMATICAL_FOUNDATIONS.md` as the canonical home for derivations

- **Date:** 2026-07-22
- **Status:** Accepted
- **Phase:** 4
- **Context:** Getting Phase 4 right required a fairly involved conversational walkthrough (Forward
  algorithm intuition, log-space, `log_sum_exp`). None of the existing docs are meant to hold this: the
  Decision Log records *why a choice was made* (D-012 records the log-space decision, not the
  `log_sum_exp` derivation itself), and the Glossary records *definitions*, not derivations. Without a
  dedicated home, this content only exists in conversation history and is lost once it scrolls away.
- **Alternatives considered:**
  - Keep derivations only in code docstrings — keeps math close to the implementation, but
    [01_ENGINEERING_PHILOSOPHY](01_ENGINEERING_PHILOSOPHY.md#documentation-rules)'s own Documentation
    Rules ask docstrings to stay concise (what, why, assumptions, inputs/outputs); a full derivation would
    bloat every docstring and duplicate itself everywhere an algorithm is reused (e.g., `log_sum_exp`'s
    derivation would need repeating in every algorithm that calls it).
  - One document per algorithm — mirrors "one mathematical object, one file," but fragments a body of
    knowledge that reads better connected (understanding log-space means reading Gaussian emission's
    `log_pdf` reasoning right next to Forward's `log_sum_exp` reasoning).
  - One cumulative, growing document, sectioned by algorithm, populated as each phase is built.
    **Chosen** — mirrors how [05_DECISION_LOG](05_DECISION_LOG.md) and
    [09_LEARNING_LOG](09_LEARNING_LOG.md) already work: a single living document, many append-only
    entries.
- **Decision:** Created `10_MATHEMATICAL_FOUNDATIONS.md`, populated retroactively for everything built so
  far (Gaussian emission, transition matrix, Forward algorithm, `log_sum_exp`). Every future phase adds
  its math here as part of its documentation requirements.
- **Rationale:** Directly fills a gap in the Learning Strategy pipeline already defined in
  [00_PROJECT_CHARTER](00_PROJECT_CHARTER.md#learning-strategy) — "mathematical intuition" and
  "mathematical formulation" were explicit steps with no written home until now.
- **Consequences:** [04_IMPLEMENTATION_ROADMAP](04_IMPLEMENTATION_ROADMAP.md)'s "Documentation
  Requirements" now references this document alongside the Decision Log, Glossary, and Learning Log.

## D-014 — Mathematical notation in docs uses LaTeX delimiters, not plain-text pseudo-math

- **Date:** 2026-07-22
- **Status:** Accepted
- **Phase:** 4 (documentation)
- **Context:** `10_MATHEMATICAL_FOUNDATIONS.md`'s formulas were originally written as plain-text
  approximations inside code fences (e.g. `α_t(j) = [ Σ_i α_{t-1}(i) · A_ij ] · b_j(y_t)`), which don't
  render as real mathematical notation — no true fractions, subscripts, or summation symbols. A real
  readability problem for a document whose entire purpose is presenting derivations clearly.
- **Alternatives considered:**
  - Plain-text / Unicode approximations — renders identically everywhere (any editor, terminal, GitHub)
    with zero setup, but never looks like real math.
  - Images of typeset equations — true LaTeX quality, but disconnected from source (can't be diffed or
    edited as text), and extra tooling overhead for every future formula.
  - LaTeX math delimiters (`$...$` inline, `$$...$$` block) — renders natively in VS Code's built-in
    Markdown Preview (KaTeX, no extension needed) and on GitHub.com if the repo is ever pushed there; the
    source stays plain, diffable text. **Chosen.**
- **Decision:** All math in `docs/` uses standard LaTeX delimiters going forward. Viewing requires the
  Markdown Preview (not the raw source pane) in VS Code, or GitHub's web renderer.
- **Rationale:** Zero new dependencies, renders correctly in tools already in use, keeps formulas as
  reviewable plain text rather than opaque images.
- **Consequences:** `07_GLOSSARY.md`'s notation table and `10_MATHEMATICAL_FOUNDATIONS.md` were converted
  to this format. Any future math added to any doc should follow the same convention.

---

## D-015 — `EmissionDistribution` gets an abstract `fit()` method, so Baum-Welch stays emission-agnostic

- **Date:** 2026-07-23
- **Status:** Accepted
- **Phase:** 8
- **Context:** Baum-Welch's M-step re-estimates emission parameters from weighted observations. For a
  Gaussian this is a specific closed-form formula (weighted mean/variance) — but
  [D-005](05_DECISION_LOG.md) already committed the HMM machinery to depending on the
  `EmissionDistribution` abstraction, not directly on Gaussian math, specifically so future emissions
  (Student-t, Phase 13) could be swapped in without touching the rest of the system.
- **Alternatives considered:**
  - `BaumWelchTrainer` hardcodes the Gaussian M-step formula directly (constructs
    `GaussianEmission(mean=..., std=...)` inline) — simple, but ties the trainer to one specific emission
    type, breaking exactly the abstraction D-005 established.
  - Add `fit(weights, observations) -> EmissionDistribution` as a new abstract method — `BaumWelchTrainer`
    calls `emissions[state].fit(...)` polymorphically, working for whatever emission type is supplied.
    **Chosen.**
- **Decision:** `EmissionDistribution` gains a fourth abstract method, `fit()`. `GaussianEmission.fit()`
  implements the weighted mean/variance M-step formula from
  [10_MATHEMATICAL_FOUNDATIONS](10_MATHEMATICAL_FOUNDATIONS.md). Returns a **new** instance — the
  codebase's existing immutable-update convention (`TransitionMatrix` is likewise replaced, not mutated,
  each Baum-Welch iteration).
- **Rationale:** Preserves D-005's entire purpose. A future `StudentTEmission` only needs to implement its
  own `fit()`; `BaumWelchTrainer` needs no changes.
- **Consequences:** Every future `EmissionDistribution` subclass must implement `fit()`, `pdf()`,
  `log_pdf()`, and `sample()` — four abstract methods total. Per [L-001](09_LEARNING_LOG.md), each needs
  its own `@abstractmethod`, individually verified — not assumed from the class's general shape.

---

## D-016 — `TrainingResult` stores full parameter history, not just final values

- **Date:** 2026-07-23
- **Status:** Accepted
- **Phase:** 8
- **Context:** The roadmap's Phase 8 visualizations include "parameter evolution" — but `TrainingResult`
  only stored the *final* `transition_matrix`/`emissions`, plus `log_likelihood_history`. Visualizing how
  parameters changed across iterations requires a snapshot at every iteration, not just the end.
- **Alternatives considered:**
  - Store extracted numeric summaries (mean/std arrays, persistence array) directly on `TrainingResult` —
    convenient for plotting, but ties `TrainingResult` to Gaussian-specific concepts, breaking
    [D-005](05_DECISION_LOG.md)/[D-015](05_DECISION_LOG.md)'s emission-agnostic design.
  - Store the full parameter *objects* (`TransitionMatrix`, `list[EmissionDistribution]`) at every
    iteration, and let the (necessarily emission-aware) visualization function extract whatever numeric
    fields it needs — keeps `TrainingResult` itself emission-agnostic. **Chosen.**
- **Decision:** `TrainingResult` gains `transition_matrix_history: list[TransitionMatrix]` and
  `emissions_history: list[list[EmissionDistribution]]`, aligned by iteration index with
  `log_likelihood_history` — index `i` holds the parameters *used to compute* that iteration's
  log-likelihood (captured before that iteration's M-step), not the parameters produced by it.
- **Rationale:** Preserves D-005/D-015's abstraction. A future `StudentTEmission` requires no change to
  `TrainingResult` or `BaumWelchTrainer` — only its own visualization code, if ever needed.
- **Consequences:** `BaumWelchTrainer.fit()` must append to both new history lists at the same point it
  already records `log_likelihood_history[iteration]`.

---

## D-017 — `HiddenMarkovModel.sample()` builds directly on `TransitionMatrix`/`EmissionDistribution`, resolving D-011

- **Date:** 2026-07-30
- **Status:** Accepted (resolves D-011's "revisit when `HiddenMarkovModel` is built")
- **Phase:** 9
- **Context:** [D-011](05_DECISION_LOG.md) deferred refactoring `SyntheticGenerator` to use
  `TransitionMatrix` until a second real consumer needed to share the object. `HiddenMarkovModel` now
  needs a `sample()` method too — but `SyntheticGenerator` takes raw `np.ndarray` means/stds, not
  `EmissionDistribution` objects, which is what `HiddenMarkovModel` actually holds.
- **Alternatives considered:**
  - Refactor `SyntheticGenerator`'s constructor to accept `TransitionMatrix`/`EmissionDistribution`, then
    have `HiddenMarkovModel.sample()` delegate to it — unifies both, but changes `SyntheticGenerator`'s
    public API, touching every already-passing Phase 1 test and every existing example script.
  - `HiddenMarkovModel.sample()` implements its own short sampling loop directly on
    `TransitionMatrix.next_state()` and `EmissionDistribution.sample()` — both already exist and are
    tested; no changes to `SyntheticGenerator` at all. **Chosen.**
- **Decision:** `HiddenMarkovModel.sample()` reimplements the generative loop using the formal objects it
  already holds. `SyntheticGenerator` remains untouched — it still serves its original purpose (early-phase,
  ground-truth-labeled synthetic data from raw parameters, validated against by every earlier phase).
- **Rationale:** The duplication D-011 flagged was never really about `SyntheticGenerator` needing to
  *become* `HiddenMarkovModel`'s sampler — they serve different purposes (`SyntheticGenerator`: generate
  labeled data to validate algorithms against; `HiddenMarkovModel.sample()`: simulate from a model you've
  built or fit). Now that both concrete needs exist side by side, keeping them separate — each built on
  the primitive appropriate to its own inputs — is the correct resolution, not consolidation.
- **Consequences:** The sampling loop now exists in two places, permanently — accepted, not deferred like
  D-011 was.

---

## D-018 — Phase 10 validation against `hmmlearn`: results and understood differences

- **Date:** 2026-07-30
- **Status:** Accepted
- **Phase:** 10
- **Context:** [01_ENGINEERING_PHILOSOPHY](01_ENGINEERING_PHILOSOPHY.md#dependency-philosophy) allowed
  `hmmlearn` specifically for validation at this phase. Both implementations were given the exact same
  deliberately imperfect initial guess and fit on the exact same 3000-step synthetic dataset (true
  `stds=[0.01, 0.05]`, `persistence=[0.95, 0.90]`).
- **Findings:**
  - **Recovered parameters:** both converge close to the true values and to each other (our
    `stds≈[0.0101, 0.0494]` vs hmmlearn's `≈[0.0104, 0.0498]`).
  - **Log-likelihood:** agree to within ~0.02% relative (e.g. `7518.09` vs `7516.57` on this run) — not
    identical, because each implementation follows its own independent path through a non-convex
    optimization (EM only guarantees local-optimum convergence, not a unique one).
  - **Decoded states (Viterbi):** ~99.5% agreement.
  - **Posterior probabilities:** median absolute difference `<0.001`; only a small fraction of time
    steps (near regime-transition boundaries, where both models are genuinely uncertain) differ by more
    than 0.05 — consistent with the small parameter differences above compounding at ambiguous points.
  - **Performance:** hmmlearn fits in milliseconds; our implementation takes seconds on the same data —
    roughly 500-1000x slower (varies by run; see `examples/compare_hmmlearn_performance.py`).
- **Why the performance gap:** hmmlearn's inner loops are implemented in Cython/C and vectorized; every
  algorithm in this project (Forward, Backward, Viterbi, the pairwise posterior) uses explicit Python
  `for` loops over time steps and states, matching the math term-by-term for
  [01_ENGINEERING_PHILOSOPHY](01_ENGINEERING_PHILOSOPHY.md#dependency-philosophy)'s
  understanding-over-speed priority. This is the expected, accepted cost of that priority — not a bug.
- **Decision:** No implementation changes made as a result of this comparison. The differences are
  explained, not treated as defects — satisfying the roadmap's "differences fully understood" acceptance
  criterion for this phase.
- **Consequences:** If performance ever becomes a real constraint (e.g. very long real-data sequences in
  Phase 11), vectorizing the inner loops is the known, understood lever — not attempted now, since nothing
  in the roadmap currently requires it.

---

## D-019 — `hmmlearn` is used directly for applied classical-HMM work from Phase 11 onward

- **Date:** 2026-07-30
- **Status:** Accepted
- **Phase:** 11
- **Context:** D-018 confirmed our from-scratch implementation is statistically consistent with
  `hmmlearn` but ~500–1000x slower (Python loops vs. Cython/C, a deliberate tradeoff for
  understanding — see D-018). Phase 11 applies the classical HMM to real TRM data — an application task,
  not an algorithm-learning task. The Dependency Philosophy's original reason for discouraging
  `hmmlearn` ("the objective is to understand HMM internals before using existing implementations",
  [01_ENGINEERING_PHILOSOPHY](01_ENGINEERING_PHILOSOPHY.md#dependency-philosophy)) has been fully met:
  Phases 1–9 built every internal from scratch, and Phase 10 validated them against this exact library.
- **Alternatives considered:**
  - Keep using `HiddenMarkovModel` (our own implementation) for Phase 11 and beyond — consistent with
    prior phases, but pays the ~500-1000x performance cost for no further learning benefit once applied
    to real data, where iteration speed (trying different `n_states`, date ranges, preprocessing choices)
    matters more than it did on fixed synthetic benchmarks.
  - Switch to `hmmlearn` for practical/applied work going forward, keeping the from-scratch
    implementation in the codebase as the (already validated, already tested) teaching reference — not
    deleted, not maintained as the thing actually run against real data. **Chosen.**
- **Decision:** Phase 11 (TRM) and any future *applied* classical-HMM work use `hmmlearn.hmm.GaussianHMM`
  directly. This does **not** change Phase 12 (Bayesian HMM) — that remains genuinely new territory using
  PyMC, per the roadmap, unaffected by this decision. It also does not remove or deprecate
  `src/bayesian_regime_detector/core/hidden_markov_model.py` or anything it depends on.
- **Rationale:** The project's own priority order
  ([00_PROJECT_CHARTER](00_PROJECT_CHARTER.md#guiding-principle)) is understanding first — but
  understanding of the classical HMM has already been demonstrated (Phases 1–10, all tested, all
  validated). Continuing to pay a 500-1000x speed cost on real data would not deepen that understanding
  further; it would only slow down the applied work Phase 11 is actually about.
- **Consequences:** `hmmlearn` moves from the `validation` optional dependency group to a direct
  dependency of the applied (Phase 11+) workflow. Test-first pacing (D-008) and commit ownership (D-009)
  continue to apply to any new code written, but Phase 11 work is expected to move faster and with less
  of the increment-by-increment teaching cadence used in Phases 1–10, since it is application, not
  algorithm construction.

---

# Open Decisions (to be resolved before or during the relevant phase)

These are known choices that are **not yet decided**. They are listed here so they are not forgotten;
each becomes a numbered entry above once resolved.

- **OD-C — Initial-state distribution handling.** Estimated by Baum-Welch, fixed, or supplied? To be
  decided in **Phase 8**.
