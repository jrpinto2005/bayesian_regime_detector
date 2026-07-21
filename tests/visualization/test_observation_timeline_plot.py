import matplotlib.pyplot as plt
import numpy as np

from bayesian_regime_detector.synthetic.observation_sequence import ObservationSequence
from bayesian_regime_detector.visualization.observations import plot_observation_timeline


def test_returns_axes():
    observations = ObservationSequence(observations=np.array([0.1, -0.2, 0.05, 0.3]))
    ax = plot_observation_timeline(observations)
    assert isinstance(ax, plt.Axes)


def test_uses_provided_axes_instead_of_creating_a_new_one():
    observations = ObservationSequence(observations=np.array([0.1, 0.2]))
    _, ax = plt.subplots()
    returned_ax = plot_observation_timeline(observations, ax=ax)
    assert returned_ax is ax


def test_plots_one_point_per_observation():
    observations = ObservationSequence(observations=np.array([0.1, 0.2, -0.1, 0.05, 0.0, -0.3]))
    ax = plot_observation_timeline(observations)
    line = ax.lines[0]
    assert len(line.get_xdata()) == len(observations)
