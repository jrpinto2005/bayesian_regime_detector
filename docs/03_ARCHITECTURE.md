# 03_ARCHITECTURE.md

# Software Architecture

**Project:** Bayesian Regime Detection

Version: 0.1

Status: Living Document

Last Updated: 2026-07-21

---

# Purpose

This document defines the software architecture of the repository.

Unlike implementation notes, this document focuses on responsibilities, dependencies and conceptual organization.

The architecture is intentionally designed to mirror the mathematical structure of probabilistic graphical models.

The implementation should never dictate the architecture.

The mathematics should.

---

# Architectural Principles

The architecture follows five principles.

1. Mathematical correspondence.

2. Single responsibility.

3. Loose coupling.

4. High cohesion.

5. Incremental extensibility.

Every future component should respect these principles.

---

# Conceptual Layers

The project is divided into conceptual layers rather than technical layers.

```
Financial Problem

↓

Synthetic Data

↓

Probability

↓

Markov Chain

↓

Emission Model

↓

Inference

↓

Learning

↓

Visualization

↓

Applications
```

Each layer depends only on lower layers.

Higher layers should never introduce circular dependencies.

---

# Repository Structure

```
BayesianRegimeDetection/

│

├── docs/

│

├── src/
│   └── bayesian_regime_detector/

│       ├── core/

│       ├── distributions/

│       ├── markov/

│       ├── inference/

│       ├── learning/

│       ├── synthetic/

│       ├── visualization/

│       ├── datasets/

│       └── evaluation/

│

├── tests/

│

├── notebooks/

│

├── experiments/

│

└── examples/
```

The repository organization should communicate concepts rather than implementation details.

---

# High-Level Dependency Graph

```
Synthetic Generator
        │
        ▼
Observation Sequence
        │
        ▼
Emission Model
        │
        ▼
Transition Matrix
        │
        ▼
Forward / Backward
        │
        ▼
Viterbi
        │
        ▼
Baum-Welch
        │
        ▼
HiddenMarkovModel
        │
        ▼
Financial Applications
```

Dependencies should always flow downward.

---

# Core Components

The architecture currently revolves around nine major components.

Synthetic data generation.

Probability distributions.

Markov chain.

Inference algorithms.

Learning algorithms.

Core HMM model.

Visualization.

Evaluation.

Applications.

Each component owns one mathematical idea.

---

# Synthetic Module

Purpose

Generate artificial data with known hidden states.

Responsibilities

Generate hidden state sequences.

Generate observations.

Store ground truth.

Support reproducible experiments.

Must NOT

Perform inference.

Estimate parameters.

Plot results.

---

Suggested classes

```
SyntheticGenerator

SyntheticDataset

ObservationSequence

HiddenStateSequence
```

---

# Distribution Module

Purpose

Represent emission distributions.

Responsibilities

Compute probability densities.

Store parameters.

Sample observations.

Future extensions

Student-t

Gaussian Mixture

Poisson

Custom emissions

Current implementation

```
EmissionDistribution

↓

GaussianEmission
```

The HMM should never depend directly on Gaussian mathematics.

It should depend on the abstraction.

---

# Markov Module

Purpose

Represent hidden state dynamics.

Responsibilities

Store transition probabilities.

Validate stochastic constraints.

Sample state transitions.

Compute persistence statistics.

Suggested classes

```
TransitionMatrix

MarkovChain
```

---

# Inference Module

Purpose

Infer latent states.

Responsibilities

Forward algorithm.

Backward algorithm.

Posterior probabilities.

State smoothing.

State filtering.

This module should never estimate model parameters.

Its only responsibility is inference.

Suggested classes

```
ForwardAlgorithm

BackwardAlgorithm

PosteriorDecoder

StateProbability
```

---

# Decoding Module

Purpose

Compute the most probable hidden state sequence.

Current algorithm

Viterbi.

Future algorithms

Beam Search.

Particle Decoding.

Suggested class

```
ViterbiDecoder
```

---

# Learning Module

Purpose

Estimate model parameters.

Current algorithm

Baum-Welch (Expectation Maximization)

Future algorithms

Bayesian estimation

MCMC

Variational Inference

Suggested classes

```
BaumWelchTrainer

TrainingResult
```

The learning module should not perform decoding.

---

# Core Model

Purpose

Coordinate every component.

The HiddenMarkovModel should orchestrate.

It should not implement every algorithm internally.

Responsibilities

Own transition matrix.

Own emission distributions.

Expose fit().

Expose predict().

Expose decode().

Expose posterior().

Internally delegate work to specialized components.

---

Suggested API

```python
model = HiddenMarkovModel(...)

model.fit(...)

model.decode(...)

model.posterior(...)

model.sample(...)
```

---

# Visualization Module

Purpose

Visualize probabilistic behavior.

Possible plots

Hidden states.

Observations.

Posterior probabilities.

Transition matrix.

State persistence.

Learning convergence.

Visualization must never contain inference logic.

---

# Evaluation Module

Purpose

Evaluate model quality.

Current metrics

Log-likelihood.

State accuracy (synthetic only).

Confusion matrix.

Posterior calibration.

Future metrics

Predictive likelihood.

Information criteria.

Bayesian diagnostics.

---

# Experiment Module

Experiments are temporary.

They exist to answer questions.

Successful experiments should produce

documentation,

engineering decisions,

or improvements.

Experiment code should not become production code.

---

# Notebook Philosophy

Notebooks are exploratory.

Core algorithms belong in src/.

Notebook cells should primarily

run experiments,

visualize results,

document findings.

Algorithms should never live exclusively inside notebooks.

---

# Class Relationships

```
HiddenMarkovModel

├── TransitionMatrix

├── EmissionDistribution[]

├── ForwardAlgorithm

├── BackwardAlgorithm

├── ViterbiDecoder

└── BaumWelchTrainer
```

Every component owns a single responsibility.

---

# Dependency Rules

Allowed

HiddenMarkovModel

↓

TransitionMatrix

Allowed

Forward

↓

TransitionMatrix

Forbidden

TransitionMatrix

↓

Forward

Forbidden

GaussianEmission

↓

HiddenMarkovModel

Dependencies should always point toward more abstract coordination.

Never toward higher-level models.

---

# Naming Conventions

Naming rules (classes, methods, variables, and regime naming) are defined once in
[01_ENGINEERING_PHILOSOPHY](01_ENGINEERING_PHILOSOPHY.md#naming-conventions). This document does not
duplicate them. Canonical domain terms are defined in [07_GLOSSARY](07_GLOSSARY.md).

---

# State Representation

The implementation may internally use integer labels, but documentation and public names refer to
the *Low Volatility Regime* / *High Volatility Regime*, never *State 0* / *State 1*. State numbering
is an implementation detail. See [01_ENGINEERING_PHILOSOPHY](01_ENGINEERING_PHILOSOPHY.md#naming-conventions).

---

# Error Handling

Mathematical inconsistencies should raise explicit exceptions.

Examples

Invalid transition matrix.

Negative variance.

Probability larger than one.

Probability smaller than zero.

Rows not summing to one.

Silent failures are discouraged.

---

# Extensibility Goals

The architecture should support future additions without redesign.

Examples

Replace GaussianEmission

↓

StudentTEmission

No change required elsewhere.

Replace BaumWelch

↓

BayesianTrainer

Minimal architectural impact.

Increase hidden states

↓

No redesign required.

---

# Architectural Success Criteria

The architecture is considered successful if

new probability distributions can be added independently,

new inference algorithms can coexist,

Bayesian methods integrate naturally,

financial applications remain separate from mathematical code,

and contributors can understand the repository by reading the architecture alone.

---

# Guiding Architectural Principle

The repository should read like a probability textbook expressed in software.

Mathematics defines the architecture.

Software merely implements it.
