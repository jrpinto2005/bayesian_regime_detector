import matplotlib.pyplot as plt

from bayesian_regime_detector.synthetic.hidden_state_sequence import HiddenStateSequence
from bayesian_regime_detector.synthetic.observation_sequence import ObservationSequence


def plot_observation_histogram(
    observations: ObservationSequence, ax: plt.Axes | None = None, bins: int = 30
) -> plt.Axes:
    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 4))
    ax.hist(observations.observations, bins=bins)
    return ax

def plot_observation_timeline(
    observations: ObservationSequence, ax: plt.Axes | None = None
) -> plt.Axes:
    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 2))
    ax.step(range(len(observations.observations)), observations.observations, where='post')
    return ax

def plot_observations_by_regime(
    hidden_states: HiddenStateSequence,
    observations: ObservationSequence,
    ax: plt.Axes | None = None,
    bins: int = 30,
) -> plt.Axes:
    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 4))
    for state in range(hidden_states.n_states):
        state_observations = observations.observations[hidden_states.states == state]
        ax.hist(state_observations, bins=bins, alpha=0.6, label=f"Regime {state}")
    ax.legend()
    return ax
