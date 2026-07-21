import matplotlib.pyplot as plt
import numpy as np
import pytest

from bayesian_regime_detector.synthetic.hidden_state_sequence import HiddenStateSequence
from bayesian_regime_detector.visualization.hidden_states import plot_state_duration_histogram


def test_returns_axes():
    hidden_states = HiddenStateSequence(states=np.array([0, 0, 1, 1, 1, 0]), n_states=2)
    ax = plot_state_duration_histogram(hidden_states)
    assert isinstance(ax, plt.Axes)


def test_uses_provided_axes_instead_of_creating_a_new_one():
    hidden_states = HiddenStateSequence(states=np.array([0, 0, 1, 1]), n_states=2)
    _, ax = plt.subplots()
    returned_ax = plot_state_duration_histogram(hidden_states, ax=ax)
    assert returned_ax is ax


def test_includes_a_legend_to_distinguish_regimes():
    hidden_states = HiddenStateSequence(states=np.array([0, 0, 1, 1, 1, 0]), n_states=2)
    ax = plot_state_duration_histogram(hidden_states)
    assert ax.get_legend() is not None


def test_plots_a_separate_histogram_series_per_regime():
    hidden_states = HiddenStateSequence(
        states=np.array([0, 0, 1, 1, 1, 0, 0, 0, 0, 1]), n_states=2
    )
    ax = plot_state_duration_histogram(hidden_states)
    legend_labels = {text.get_text() for text in ax.get_legend().get_texts()}
    assert legend_labels == {"Regime 0", "Regime 1"}


def test_bar_heights_sum_to_total_number_of_runs():
    # Runs: [0,0] (len 2) | [1,1,1] (len 3) | [0,0,0,0] (len 4) | [1] (len 1) -> 4 runs total
    hidden_states = HiddenStateSequence(
        states=np.array([0, 0, 1, 1, 1, 0, 0, 0, 0, 1]), n_states=2
    )
    ax = plot_state_duration_histogram(hidden_states, bins=10)
    total_runs = sum(patch.get_height() for patch in ax.patches)
    assert total_runs == pytest.approx(4)
