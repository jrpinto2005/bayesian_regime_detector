import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch

from bayesian_regime_detector.markov.transition_matrix import TransitionMatrix
from bayesian_regime_detector.visualization.transition_graph import plot_transition_graph

TWO_STATE_MATRIX = TransitionMatrix(
    np.array(
        [
            [0.95, 0.05],
            [0.10, 0.90],
        ]
    )
)


def test_returns_axes():
    ax = plot_transition_graph(TWO_STATE_MATRIX)
    assert isinstance(ax, plt.Axes)


def test_uses_provided_axes_instead_of_creating_a_new_one():
    _, ax = plt.subplots()
    returned_ax = plot_transition_graph(TWO_STATE_MATRIX, ax=ax)
    assert returned_ax is ax


def test_draws_one_node_and_one_self_loop_circle_per_state():
    ax = plot_transition_graph(TWO_STATE_MATRIX)
    circles = [patch for patch in ax.patches if isinstance(patch, Circle)]
    assert len(circles) == 2 * TWO_STATE_MATRIX.n_states


def test_draws_one_arrow_per_off_diagonal_transition():
    ax = plot_transition_graph(TWO_STATE_MATRIX)
    arrows = [patch for patch in ax.patches if isinstance(patch, FancyArrowPatch)]
    n = TWO_STATE_MATRIX.n_states
    assert len(arrows) == n * (n - 1)


def test_skips_transitions_with_negligible_probability():
    three_state_matrix = TransitionMatrix(
        np.array(
            [
                [0.9, 0.1, 0.0],
                [0.1, 0.8, 0.1],
                [0.0, 0.1, 0.9],
            ]
        )
    )
    ax = plot_transition_graph(three_state_matrix)
    arrows = [patch for patch in ax.patches if isinstance(patch, FancyArrowPatch)]
    # 6 possible off-diagonal transitions, 2 are exactly zero -> 4 arrows expected
    assert len(arrows) == 4
