import matplotlib.pyplot as plt
import numpy as np

from bayesian_regime_detector.visualization.transition_matrix import plot_transition_matrix

TRANSITION_MATRIX = np.array(
    [
        [0.95, 0.05],
        [0.10, 0.90],
    ]
)


def test_returns_axes():
    ax = plot_transition_matrix(TRANSITION_MATRIX)
    assert isinstance(ax, plt.Axes)


def test_uses_provided_axes_instead_of_creating_a_new_one():
    _, ax = plt.subplots()
    returned_ax = plot_transition_matrix(TRANSITION_MATRIX, ax=ax)
    assert returned_ax is ax


def test_creates_a_single_heatmap_image():
    ax = plot_transition_matrix(TRANSITION_MATRIX)
    assert len(ax.images) == 1


def test_annotates_every_cell_with_its_probability():
    ax = plot_transition_matrix(TRANSITION_MATRIX)
    assert len(ax.texts) == TRANSITION_MATRIX.size
