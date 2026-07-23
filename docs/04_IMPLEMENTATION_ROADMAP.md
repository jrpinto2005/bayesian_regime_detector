# 04_IMPLEMENTATION_ROADMAP.md

# Implementation Roadmap

**Project:** Bayesian Regime Detection

**Version:** 0.1

**Status:** Living Document

**Last Updated:** 2026-07-21

---

# Purpose

This document defines the implementation strategy for the Bayesian Regime Detection project.

Unlike a traditional software roadmap, this document is **learning-driven** rather than feature-driven.

The order of implementation is intentionally chosen to maximize conceptual understanding while minimizing unnecessary complexity.

Every phase builds directly on the previous one.

No phase should begin until the acceptance criteria of the previous phase have been satisfied.

---

# Guiding Principles

The roadmap follows six principles.

1. Learn before implementing.

2. Build from first principles.

3. Validate every mathematical concept independently.

4. Never treat the HMM as a black box.

5. Every implementation must be testable.

6. Every completed phase must improve the project documentation.

---

# Development Philosophy

The objective is **not** to build an HMM as quickly as possible.

The objective is to progressively construct a probabilistic modeling framework while understanding every algorithm involved.

At every stage, contributors should be able to answer:

* What problem does this component solve?
* Why does it exist?
* How will future components depend on it?
* How can we verify that it works correctly?

---

# Global Development Pipeline

Every phase follows the same workflow.

```text
Study
    ↓
Architecture
    ↓
Unit Testing        (written first — see 01_ENGINEERING_PHILOSOPHY.md, "Test-First Workflow")
    ↓
Implementation
    ↓
Visualization
    ↓
Validation
    ↓
Documentation
    ↓
Lessons Learned
```

Skipping stages is discouraged.

---

# Phase 0 — Repository Initialization

## Objective

Create a clean project structure that will remain stable throughout the project.

---

## Deliverables

Repository structure

Initial documentation

Development environment

Testing framework

Formatting tools

Linting

Version control

---

## Acceptance Criteria

* Repository compiles.
* Tests execute.
* Documentation exists.
* Folder structure is finalized.

---

# Phase 1 — Synthetic World

## Objective

Create an artificial financial market with known hidden regimes.

This phase intentionally avoids Hidden Markov Models.

The objective is only to generate realistic synthetic data.

---

## Mathematical Concepts

Random variables

Gaussian distributions

Markov chains

State persistence

---

## Components

SyntheticGenerator

SyntheticDataset

ObservationSequence

HiddenStateSequence

---

## Functional Requirements

Generate hidden states.

Generate observations.

Support reproducibility through random seeds.

Allow configurable transition matrices.

Allow configurable emission parameters.

Store hidden truth.

---

## Visualizations

Hidden state timeline.

Observation timeline.

Histogram of observations.

Histogram by regime.

Transition matrix visualization.

---

## Unit Tests

Transition probabilities sum to one.

Generated observations match expected dimensions.

State sequence length is correct.

Random seed reproducibility.

---

## Acceptance Criteria

Synthetic data visually resembles financial regimes.

Hidden states are known.

Transition behavior is correct.

Synthetic generator passes all unit tests.

---

# Phase 2 — Gaussian Emission Model

## Objective

Implement the probability distribution used by hidden states.

At this stage the project still does **not** perform inference.

---

## Mathematical Concepts

Gaussian distribution

Probability density

Likelihood

Mean

Variance

---

## Components

EmissionDistribution

GaussianEmission

---

## Functional Requirements

Compute probability density.

Sample observations.

Store parameters.

Validate variance.

---

## Visualizations

Gaussian curves.

Effect of variance.

Effect of mean.

Comparison between regimes.

---

## Unit Tests

Known PDF values.

Numerical stability.

Sampling consistency.

Parameter validation.

---

## Acceptance Criteria

GaussianEmission reproduces expected probability densities.

---

# Phase 3 — Transition Matrix

## Objective

Implement the hidden Markov chain.

---

## Mathematical Concepts

Markov property.

Transition probabilities.

Persistence.

Stationary behavior.

---

## Components

TransitionMatrix

MarkovChain

---

## Functional Requirements

Validate transition matrices.

Sample transitions.

Compute persistence.

Support arbitrary number of states.

---

## Visualizations

Transition graph.

Heatmap.

State duration histogram.

---

## Unit Tests

Rows sum to one.

Invalid matrices rejected.

State transitions follow probabilities.

---

## Acceptance Criteria

Hidden state evolution matches expected behavior.

---

# Phase 4 — Forward Algorithm

## Objective

Compute filtered probabilities using past observations.

---

## Mathematical Concepts

Conditional probability.

Recursive inference.

Likelihood propagation.

Filtering.

---

## Components

ForwardAlgorithm

ForwardTable

---

## Functional Requirements

Recursive computation.

Numerical stability.

Support arbitrary number of states.

---

## Visualizations

Forward probability evolution.

Likelihood accumulation.

---

## Unit Tests

Simple toy examples.

Comparison with manual calculations.

Probability normalization.

---

## Acceptance Criteria

Forward probabilities are mathematically correct.

---

# Phase 5 — Backward Algorithm

## Objective

Propagate information backwards through time.

---

## Mathematical Concepts

Backward recursion.

Future evidence.

Smoothing.

---

## Components

BackwardAlgorithm

BackwardTable

---

## Functional Requirements

Backward recursion.

Numerical stability.

Compatibility with Forward results.

---

## Acceptance Criteria

Forward and Backward produce coherent smoothing probabilities.

---

# Phase 6 — Posterior Probabilities

## Objective

Combine Forward and Backward information.

---

## Mathematical Concepts

Posterior inference.

Bayesian updating.

State uncertainty.

---

## Components

PosteriorDecoder

PosteriorTable

---

## Functional Requirements

Compute posterior probabilities.

Normalize probabilities.

Support visualization.

---

## Visualizations

Posterior probability curves.

Regime confidence.

---

## Acceptance Criteria

Posterior probabilities sum to one.

Posterior behaves intuitively on synthetic data.

---

# Phase 7 — Viterbi Algorithm

## Objective

Recover the most probable hidden state sequence.

---

## Mathematical Concepts

Dynamic programming.

Optimal path.

Maximum likelihood decoding.

---

## Components

ViterbiDecoder

DecodedPath

---

## Functional Requirements

Most probable path.

Backtracking.

Probability computation.

---

## Visualizations

True states.

Decoded states.

Comparison plot.

---

## Unit Tests

Toy examples.

Known solutions.

Synthetic validation.

---

## Acceptance Criteria

Decoded states closely match synthetic ground truth.

---

# Phase 8 — Baum-Welch (Expectation Maximization)

## Objective

Estimate HMM parameters automatically.

---

## Mathematical Concepts

Expectation Maximization.

Maximum Likelihood.

Latent variables.

Convergence.

---

## Components

BaumWelchTrainer

TrainingResult

---

## Functional Requirements

Estimate emissions.

Estimate transitions.

Estimate initial probabilities.

Monitor convergence.

---

## Visualizations

Log-likelihood.

Parameter evolution.

Convergence diagnostics.

---

## Unit Tests

Likelihood never decreases.

Recovered parameters approximate true values.

---

## Acceptance Criteria

Recovered model closely matches synthetic generator.

---

# Phase 9 — Classical Hidden Markov Model

## Objective

Integrate all previous components.

---

## Components

HiddenMarkovModel

---

## Functional Requirements

fit()

decode()

posterior()

sample()

score()

---

## Acceptance Criteria

Complete pipeline executes on synthetic data.

---

# Phase 10 — Validation Against Existing Libraries

## Objective

Compare our implementation with established libraries.

---

## Candidate Libraries

hmmlearn

pomegranate

---

## Validation Goals

Likelihood.

Decoded states.

Posterior probabilities.

Recovered parameters.

Performance.

---

## Acceptance Criteria

Behavior consistent with reference implementations.

Differences fully understood.

---

# Phase 11 — TRM Dataset Integration

## Objective

Apply the framework to the Colombian exchange rate.

---

## Initial Assumptions

Daily log returns.

Two hidden regimes.

Gaussian emissions.

---

## Validation Questions

Do inferred regimes correspond to known economic events?

How persistent are volatility regimes?

Are posterior probabilities economically meaningful?

Can regime information improve forecasting?

---

## Deliverables

Clean dataset.

Inference results.

Regime timeline.

Economic interpretation.

---

# Phase 12 — Bayesian Hidden Markov Model

## Objective

Replace point estimates with posterior distributions.

---

## Candidate Framework

PyMC

---

## Mathematical Concepts

Bayesian inference.

Prior distributions.

Posterior distributions.

MCMC.

Credible intervals.

---

## Deliverables

Bayesian parameter estimates.

Posterior uncertainty.

Posterior predictive sampling.

---

# Phase 13 — Advanced Models

Potential extensions include

Student-t emissions.

Hidden Semi-Markov Models.

Time-varying transitions.

Covariate-dependent transitions.

Markov Switching AR.

Multivariate HMM.

Hierarchical HMM.

Online inference.

Particle filtering.

---

# Documentation Requirements

Every completed phase must update, where relevant:

* [02_PROJECT_CONTEXT](02_PROJECT_CONTEXT.md) — if the conceptual framing changed.
* [03_ARCHITECTURE](03_ARCHITECTURE.md) — if module boundaries changed.
* [05_DECISION_LOG](05_DECISION_LOG.md) — for every non-obvious decision made during the phase.
* [07_GLOSSARY](07_GLOSSARY.md) — for every new term or notation introduced.
* [09_LEARNING_LOG](09_LEARNING_LOG.md) — lessons learned and mistakes, per entry template.
* [10_MATHEMATICAL_FOUNDATIONS](10_MATHEMATICAL_FOUNDATIONS.md) — the derivation and justification for
  any new algorithm, ideally written before its implementation.

Documentation is considered a mandatory deliverable.

---

# Definition of Done

A phase is considered complete only if all of the following are true:

✓ Code executes correctly.

✓ Unit tests pass.

✓ Mathematical reasoning is understood.

✓ Visualizations validate expected behavior.

✓ Documentation has been updated.

✓ Lessons learned have been recorded.

Completion requires understanding, not only implementation.

---

# Expected Evolution

This roadmap is intentionally iterative.

Future discoveries may change implementation details.

However, changes should preserve the project's core philosophy:

**Build probabilistic models that are mathematically correct, educationally transparent, architecturally extensible, and scientifically reproducible.**
