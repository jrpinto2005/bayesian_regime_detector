import matplotlib.pyplot as plt
import numpy as np
import pytest

from bayesian_regime_detector.synthetic.observation_sequence import ObservationSequence
from bayesian_regime_detector.visualization.observations import plot_observation_histogram


def test_returns_axes():
    observations = ObservationSequence(observations=np.array([0.1, -0.2, 0.05, 0.3]))
    ax = plot_observation_histogram(observations)
    assert isinstance(ax, plt.Axes)


def test_uses_provided_axes_instead_of_creating_a_new_one():
    observations = ObservationSequence(observations=np.array([0.1, 0.2]))
    _, ax = plt.subplots()
    returned_ax = plot_observation_histogram(observations, ax=ax)
    assert returned_ax is ax


def test_histogram_bin_counts_sum_to_number_of_observations():
    values = np.array([0.1, 0.2, 0.15, -0.1, -0.2, 0.05, 0.3, -0.05, 0.0, 0.12])
    observations = ObservationSequence(observations=values)
    ax = plot_observation_histogram(observations)
    total_count = sum(patch.get_height() for patch in ax.patches)
    assert total_count == pytest.approx(len(observations))
