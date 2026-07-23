import matplotlib.pyplot as plt
import numpy as np

from bayesian_regime_detector.inference.forward_table import ForwardTable
from bayesian_regime_detector.visualization.forward import (
    plot_cumulative_log_likelihood,
    plot_filtered_probabilities,
)

LOG_ALPHA = np.log(
    np.array(
        [
            [0.3, 0.1],
            [0.05, 0.2],
            [0.02, 0.4],
        ]
    )
)


def test_plot_filtered_probabilities_returns_axes():
    table = ForwardTable(log_alpha=LOG_ALPHA)
    ax = plot_filtered_probabilities(table)
    assert isinstance(ax, plt.Axes)


def test_plot_filtered_probabilities_uses_provided_axes():
    table = ForwardTable(log_alpha=LOG_ALPHA)
    _, ax = plt.subplots()
    returned_ax = plot_filtered_probabilities(table, ax=ax)
    assert returned_ax is ax


def test_plot_filtered_probabilities_draws_one_line_per_state():
    table = ForwardTable(log_alpha=LOG_ALPHA)
    ax = plot_filtered_probabilities(table)
    assert len(ax.lines) == LOG_ALPHA.shape[1]


def test_plot_filtered_probabilities_line_values_match_the_table():
    table = ForwardTable(log_alpha=LOG_ALPHA)
    ax = plot_filtered_probabilities(table)
    for state, line in enumerate(ax.lines):
        assert np.allclose(line.get_ydata(), table.filtered_probabilities[:, state])


def test_plot_cumulative_log_likelihood_returns_axes():
    table = ForwardTable(log_alpha=LOG_ALPHA)
    ax = plot_cumulative_log_likelihood(table)
    assert isinstance(ax, plt.Axes)


def test_plot_cumulative_log_likelihood_uses_provided_axes():
    table = ForwardTable(log_alpha=LOG_ALPHA)
    _, ax = plt.subplots()
    returned_ax = plot_cumulative_log_likelihood(table, ax=ax)
    assert returned_ax is ax


def test_plot_cumulative_log_likelihood_values_match_the_table():
    table = ForwardTable(log_alpha=LOG_ALPHA)
    ax = plot_cumulative_log_likelihood(table)
    assert np.allclose(ax.lines[0].get_ydata(), table.cumulative_log_likelihood)
