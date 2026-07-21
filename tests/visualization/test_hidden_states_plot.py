import matplotlib.pyplot as plt
import numpy as np

from bayesian_regime_detector.synthetic.hidden_state_sequence import HiddenStateSequence
from bayesian_regime_detector.visualization.hidden_states import plot_hidden_states


def test_returns_axes():
    hidden_states = HiddenStateSequence(states=np.array([0, 0, 1, 1, 0]), n_states=2)
    ax = plot_hidden_states(hidden_states)
    assert isinstance(ax, plt.Axes)


def test_plots_one_point_per_time_step():
    hidden_states = HiddenStateSequence(states=np.array([0, 1, 1, 0, 0, 1]), n_states=2)
    ax = plot_hidden_states(hidden_states)
    line = ax.lines[0]
    assert len(line.get_xdata()) == len(hidden_states)


def test_uses_provided_axes_instead_of_creating_a_new_one():
    hidden_states = HiddenStateSequence(states=np.array([0, 1]), n_states=2)
    _, ax = plt.subplots()
    returned_ax = plot_hidden_states(hidden_states, ax=ax)
    assert returned_ax is ax
