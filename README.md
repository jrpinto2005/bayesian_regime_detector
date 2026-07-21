# Bayesian Regime Detection

A probabilistic regime detection framework built from first principles — synthetic Hidden Markov Models
through Bayesian HMMs — applied to the Colombian exchange rate (TRM).

This is an educational, research-oriented project: understanding every mathematical and computational
component takes priority over shipping results quickly.

**Start here:** [`docs/00_PROJECT_CHARTER.md`](docs/00_PROJECT_CHARTER.md) — it indexes every other
document in the repository.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

## Running tests

```bash
pytest
```

## Project structure

```
docs/     — project philosophy, architecture, decisions, glossary (see docs/00_PROJECT_CHARTER.md)
src/      — the bayesian_regime_detector package
tests/    — unit tests, one module at a time (see 01_ENGINEERING_PHILOSOPHY.md)
notebooks/ — exploratory work only; algorithms never live exclusively here
experiments/ — disposable; insights get promoted into docs/
examples/ — runnable end-to-end usage examples
```
