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
pip install -e ".[dev,viz]"
```

The `viz` extra installs `matplotlib`, needed to run anything under `examples/` or to plot in a
notebook. `dev` installs `pytest` and `ruff`.

## Running tests

```bash
pytest
```

`tests/conftest.py` forces matplotlib's headless `Agg` backend for the whole test session, so plotting
tests never try to open a window. That backend override only applies inside `pytest` — it does not
affect scripts run directly.

## Visualizing plots

Every plotting function lives in `src/bayesian_regime_detector/visualization/` and follows the same
shape: it takes the data to plot plus an optional `ax` (draws into it if given, creates a new figure if
not) and returns the `Axes`. To actually *see* a plot, run it as a normal script — outside `pytest` —
and either call `plt.show()` for a live window or `plt.savefig(...)` to save it and open the file.

Each function under `visualization/` has a matching runnable example under `examples/` that generates a
synthetic dataset, calls the plotting function, and saves the result to `examples/output/` (gitignored —
these are disposable, regenerate them anytime):

```bash
source .venv/bin/activate
python3 examples/plot_synthetic_hidden_states.py    # hidden state timeline
python3 examples/plot_observation_timeline.py       # observed returns over time
python3 examples/plot_observation_histogram.py      # distribution of all observations
python3 examples/plot_observations_by_regime.py     # distribution split by regime
python3 examples/plot_transition_matrix.py          # transition matrix heatmap
open examples/output/<file>.png                     # macOS; use your OS's image viewer otherwise
```

When you add a new plotting function, add its matching example script the same way — same synthetic
parameters (`initial_distribution`, `transition_matrix`, `means`, `stds`, `seed=7`) as the existing
examples, so results are easy to compare side by side.

## Project structure

```
docs/     — project philosophy, architecture, decisions, glossary (see docs/00_PROJECT_CHARTER.md)
src/      — the bayesian_regime_detector package
tests/    — unit tests, one module at a time (see 01_ENGINEERING_PHILOSOPHY.md)
notebooks/ — exploratory work only; algorithms never live exclusively here
experiments/ — disposable; insights get promoted into docs/
examples/ — runnable end-to-end usage examples; see "Visualizing plots" above
```
