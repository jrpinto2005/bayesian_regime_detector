import matplotlib.pyplot as plt
import numpy as np

from bayesian_regime_detector.synthetic.hidden_state_sequence import HiddenStateSequence
from bayesian_regime_detector.synthetic.observation_sequence import ObservationSequence
from bayesian_regime_detector.visualization.observations import plot_observations_by_regime

STATES = np.array([0, 0, 0, 1, 1, 1, 0, 1])
VALUES = np.array([0.1, 0.05, 0.12, 0.3, 0.28, 0.31, 0.09, 0.29])


def test_returns_axes():
    hidden_states = HiddenStateSequence(states=STATES, n_states=2)
    observations = ObservationSequence(observations=VALUES)
    ax = plot_observations_by_regime(hidden_states, observations)
    assert isinstance(ax, plt.Axes)


def test_uses_provided_axes_instead_of_creating_a_new_one():
    hidden_states = HiddenStateSequence(states=STATES, n_states=2)
    observations = ObservationSequence(observations=VALUES)
    _, ax = plt.subplots()
    returned_ax = plot_observations_by_regime(hidden_states, observations, ax=ax)
    assert returned_ax is ax


def test_plots_one_histogram_per_regime():
    hidden_states = HiddenStateSequence(states=STATES, n_states=2)
    observations = ObservationSequence(observations=VALUES)
    ax = plot_observations_by_regime(hidden_states, observations, bins=5)
    assert len(ax.patches) == hidden_states.n_states * 5


def test_includes_a_legend_to_distinguish_regimes():
    hidden_states = HiddenStateSequence(states=STATES, n_states=2)
    observations = ObservationSequence(observations=VALUES)
    ax = plot_observations_by_regime(hidden_states, observations)
    assert ax.get_legend() is not None
