import matplotlib.pyplot as plt
import numpy as np

from bayesian_regime_detector.inference.decoded_path import DecodedPath
from bayesian_regime_detector.synthetic.hidden_state_sequence import HiddenStateSequence
from bayesian_regime_detector.visualization.viterbi import plot_decoded_vs_true_states

TRUE_STATES = HiddenStateSequence(states=np.array([0, 0, 1, 1, 0]), n_states=2)
DECODED_PATH = DecodedPath(states=np.array([0, 1, 1, 1, 0]), log_probability=-3.2)


def test_returns_axes():
    ax = plot_decoded_vs_true_states(TRUE_STATES, DECODED_PATH)
    assert isinstance(ax, plt.Axes)


def test_uses_provided_axes_instead_of_creating_a_new_one():
    _, ax = plt.subplots()
    returned_ax = plot_decoded_vs_true_states(TRUE_STATES, DECODED_PATH, ax=ax)
    assert returned_ax is ax


def test_draws_two_lines():
    ax = plot_decoded_vs_true_states(TRUE_STATES, DECODED_PATH)
    assert len(ax.lines) == 2


def test_includes_a_legend_to_distinguish_true_from_decoded():
    ax = plot_decoded_vs_true_states(TRUE_STATES, DECODED_PATH)
    assert ax.get_legend() is not None


def test_line_values_match_true_and_decoded_states():
    ax = plot_decoded_vs_true_states(TRUE_STATES, DECODED_PATH)
    y_data = [line.get_ydata() for line in ax.lines]
    assert any(np.array_equal(y, TRUE_STATES.states) for y in y_data)
    assert any(np.array_equal(y, DECODED_PATH.states) for y in y_data)
