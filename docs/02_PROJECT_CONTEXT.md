# 02_PROJECT_CONTEXT.md

# Project Context

**Project:** Bayesian Regime Detection

Version: 0.1

Status: Living Document

Last Updated: 2026-07-21

---

# Purpose

This document provides the conceptual context required to understand the project.

Unlike the Engineering Philosophy, this document focuses on the mathematical problem rather than software engineering.

Any contributor should be able to read this document and immediately understand

* what problem is being solved,
* why the problem is important,
* what assumptions are currently accepted,
* what is intentionally ignored,
* and how the project is expected to evolve.

This document should always remain implementation-independent.

---

# Project Vision

Financial markets do not behave uniformly over time.

Instead, they alternate between different behavioral regimes.

Examples include

* periods of stability,
* financial crises,
* speculative bubbles,
* recovery periods,
* monetary tightening,
* high uncertainty.

These regimes cannot usually be observed directly.

Instead, only market observations are available.

Examples

exchange rates,

returns,

interest rates,

volatility,

inflation,

credit spreads,

commodity prices.

The objective of this project is to infer the hidden regime responsible for generating the observed data.

---

# Why Hidden Regimes Matter

Many statistical models assume that a single data generating process explains the entire time series.

Financial markets rarely satisfy this assumption.

A model estimated during a stable period often performs poorly during a crisis.

Likewise,

a model estimated during a crisis tends to overestimate future uncertainty once markets stabilize.

Ignoring regime changes forces a single statistical model to explain multiple economic environments simultaneously.

Regime detection attempts to solve this problem.

---

# Initial Financial Motivation

The initial application of this project is the Colombian exchange rate (TRM).

The objective is not merely to classify periods.

Instead,

the long-term objective is to improve probabilistic forecasting by conditioning predictions on the inferred market regime.

Regime detection therefore becomes an intermediate layer between

historical observations

↓

hidden economic state

↓

forecasting model.

---

# What Is a Regime?

Within this repository,

a regime is defined as

> A latent state governing the statistical behavior of observed financial variables.

A regime is **not** directly observable.

A regime is **not** manually labeled.

A regime is **not** defined by calendar dates.

A regime is inferred probabilistically.

---

# Current Interpretation of Regimes

During the initial implementation,

regimes are interpreted primarily as volatility regimes.

Two regimes are assumed.

Low volatility.

High volatility.

The distinction is based primarily on the magnitude of observed returns.

Mean differences are expected to play a secondary role.

Future versions may redefine regimes according to richer dynamics.

---

# Current Statistical Assumption

The first implementation assumes

each hidden state generates observations according to a Gaussian distribution.

Mathematically,

each regime possesses

its own mean,

its own variance.

The hidden state determines which Gaussian distribution generates each observation.

This assumption is intentionally simple.

It is not expected to perfectly represent financial returns.

Its purpose is educational.

---

# Why Gaussian Emissions?

Financial returns often exhibit

heavy tails,

asymmetry,

volatility clustering,

extreme events.

Therefore,

Gaussian emissions are known to be imperfect.

Nevertheless,

Gaussian emissions remain the preferred starting point because they

minimize conceptual complexity,

simplify implementation,

facilitate debugging,

allow focus on Hidden Markov mechanics.

Future versions may replace Gaussian emissions with

Student-t distributions,

mixture distributions,

non-parametric emissions.

---

# Hidden States

The hidden state is the central object of the project.

At every observation,

two things exist.

Observed variable

Hidden regime

Only the observation is visible.

The regime must be inferred.

This distinction is fundamental.

Throughout the repository,

contributors should carefully distinguish between

observed quantities,

latent quantities,

estimated quantities,

true quantities.

These concepts must never be mixed.

---

# The Fundamental Inference Problem

Given

a sequence of observed returns

infer

the most probable sequence of hidden regimes.

This single sentence summarizes the entire objective of the Hidden Markov Model.

Everything else exists only to solve this inference problem.

---

# Why Synthetic Data Comes First

Real financial data never reveals the true hidden state.

Therefore,

algorithm correctness cannot be directly verified.

Synthetic data solves this problem.

When generating artificial observations,

the true hidden regimes are known.

This allows

algorithm validation,

debugging,

performance evaluation,

controlled experimentation.

Synthetic experiments are therefore considered mandatory before using real financial data.

---

# Learning Philosophy

The project intentionally separates

understanding

from

implementation.

Understanding is considered the primary objective.

Implementation is treated as evidence that understanding has been achieved.

---

# What Contributors Should Assume

At the current project stage,

contributors may assume

two hidden states,

Gaussian emissions,

time-homogeneous transition probabilities,

first-order Markov property,

complete observations,

fully observed returns,

fixed number of hidden states.

Contributors should avoid introducing additional complexity unless explicitly discussed.

---

# What Contributors Should NOT Assume

Contributors should not assume

Bayesian inference,

Student-t emissions,

autoregressive emissions,

time-varying transition probabilities,

covariate-dependent transitions,

continuous-time models,

deep learning,

particle filters,

variational inference.

These topics belong to future stages.

---

# Mathematical Objects

The project currently revolves around the following conceptual objects.

Observation

↓

Return

Hidden State

↓

Regime

Emission Distribution

↓

Gaussian

Transition Matrix

↓

Markov Chain

Inference Algorithm

↓

Forward-Backward

Decoder

↓

Viterbi

Trainer

↓

Baum-Welch

Posterior

↓

State probabilities

Future contributors should preserve these conceptual distinctions.

---

# Expected Learning Progression

The project intentionally follows the following educational sequence.

Financial intuition

↓

Probability

↓

Markov Chains

↓

Hidden Markov Models

↓

Inference

↓

Expectation Maximization

↓

Bayesian Statistics

↓

Bayesian Hidden Markov Models

↓

Financial Applications

Skipping intermediate stages is discouraged.

---

# Long-Term Vision

This repository is expected to evolve into a complete probabilistic modeling framework.

Possible future capabilities include

Bayesian Hidden Markov Models,

Markov Switching Regression,

Markov Switching Autoregressive Models,

regime-aware forecasting,

macroeconomic regime detection,

multivariate regime inference,

dynamic transition probabilities,

online regime detection,

probabilistic decision support.

Current engineering decisions should preserve this possibility.

---

# Project Philosophy

The repository is not intended to answer

"What happened?"

Instead,

it attempts to answer

"What hidden process most likely generated what we observed?"

This distinction defines the identity of the project.

---

# Working Definition

For the remainder of the repository,

the following definition should be considered authoritative.

> A Hidden Markov Model is a probabilistic model in which an unobserved sequence of latent states evolves according to a Markov process and generates the observed data through state-dependent probability distributions.

Every future algorithm,

class,

experiment,

or document

should remain consistent with this definition.

---

# Closing Statement

This repository is fundamentally about probabilistic reasoning under uncertainty.

The objective is not merely to classify observations.

The objective is to infer invisible structure from visible evidence.

Every engineering decision,

mathematical derivation,

and software component

should ultimately contribute to this single purpose.
