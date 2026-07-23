import matplotlib.pyplot as plt
import numpy as np

from bayesian_regime_detector.inference.posterior_table import PosteriorTable
from bayesian_regime_detector.visualization.posterior import plot_posterior_probabilities

GAMMA = np.array(
    [
        [0.9, 0.1],
        [0.2, 0.8],
        [0.05, 0.95],
    ]
)


def test_returns_axes():
    table = PosteriorTable(gamma=GAMMA)
    ax = plot_posterior_probabilities(table)
    assert isinstance(ax, plt.Axes)


def test_uses_provided_axes_instead_of_creating_a_new_one():
    table = PosteriorTable(gamma=GAMMA)
    _, ax = plt.subplots()
    returned_ax = plot_posterior_probabilities(table, ax=ax)
    assert returned_ax is ax


def test_draws_one_line_per_regime():
    table = PosteriorTable(gamma=GAMMA)
    ax = plot_posterior_probabilities(table)
    assert len(ax.lines) == GAMMA.shape[1]


def test_line_values_match_the_table():
    table = PosteriorTable(gamma=GAMMA)
    ax = plot_posterior_probabilities(table)
    for state, line in enumerate(ax.lines):
        assert np.allclose(line.get_ydata(), table.gamma[:, state])


def test_includes_a_legend_to_distinguish_regimes():
    table = PosteriorTable(gamma=GAMMA)
    ax = plot_posterior_probabilities(table)
    assert ax.get_legend() is not None
