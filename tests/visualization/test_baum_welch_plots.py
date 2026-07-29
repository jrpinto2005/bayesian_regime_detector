import matplotlib.pyplot as plt
import numpy as np

from bayesian_regime_detector.distributions.gaussian_emission import GaussianEmission
from bayesian_regime_detector.inference.training_result import TrainingResult
from bayesian_regime_detector.markov.transition_matrix import TransitionMatrix
from bayesian_regime_detector.visualization.baum_welch import (
    plot_log_likelihood_history,
    plot_parameter_evolution,
    plot_persistence_evolution,
)

TRANSITION_MATRIX_HISTORY = [
    TransitionMatrix(np.array([[0.70, 0.30], [0.30, 0.70]])),
    TransitionMatrix(np.array([[0.85, 0.15], [0.20, 0.80]])),
    TransitionMatrix(np.array([[0.95, 0.05], [0.10, 0.90]])),
]
EMISSIONS_HISTORY = [
    [GaussianEmission(mean=0.5, std=1.5), GaussianEmission(mean=4.0, std=1.2)],
    [GaussianEmission(mean=0.1, std=1.1), GaussianEmission(mean=4.5, std=1.05)],
    [GaussianEmission(mean=0.0, std=1.0), GaussianEmission(mean=5.0, std=1.0)],
]

RESULT = TrainingResult(
    initial_distribution=np.array([0.5, 0.5]),
    transition_matrix=TRANSITION_MATRIX_HISTORY[-1],
    emissions=EMISSIONS_HISTORY[-1],
    log_likelihood_history=np.array([-100.0, -90.0, -85.0]),
    converged=True,
    transition_matrix_history=TRANSITION_MATRIX_HISTORY,
    emissions_history=EMISSIONS_HISTORY,
)


def test_log_likelihood_plot_returns_axes():
    ax = plot_log_likelihood_history(RESULT)
    assert isinstance(ax, plt.Axes)


def test_log_likelihood_plot_uses_provided_axes():
    _, ax = plt.subplots()
    returned_ax = plot_log_likelihood_history(RESULT, ax=ax)
    assert returned_ax is ax


def test_log_likelihood_plot_values_match_history():
    ax = plot_log_likelihood_history(RESULT)
    assert np.allclose(ax.lines[0].get_ydata(), RESULT.log_likelihood_history)


def test_parameter_evolution_returns_axes():
    ax = plot_parameter_evolution(RESULT, parameter_name="mean")
    assert isinstance(ax, plt.Axes)


def test_parameter_evolution_uses_provided_axes():
    _, ax = plt.subplots()
    returned_ax = plot_parameter_evolution(RESULT, parameter_name="mean", ax=ax)
    assert returned_ax is ax


def test_parameter_evolution_draws_one_line_per_regime():
    ax = plot_parameter_evolution(RESULT, parameter_name="std")
    assert len(ax.lines) == 2


def test_parameter_evolution_values_match_history():
    ax = plot_parameter_evolution(RESULT, parameter_name="mean")
    expected_regime_0 = [emissions[0].mean for emissions in EMISSIONS_HISTORY]
    expected_regime_1 = [emissions[1].mean for emissions in EMISSIONS_HISTORY]
    y_data = [line.get_ydata() for line in ax.lines]
    assert any(np.allclose(y, expected_regime_0) for y in y_data)
    assert any(np.allclose(y, expected_regime_1) for y in y_data)


def test_persistence_evolution_returns_axes():
    ax = plot_persistence_evolution(RESULT)
    assert isinstance(ax, plt.Axes)


def test_persistence_evolution_uses_provided_axes():
    _, ax = plt.subplots()
    returned_ax = plot_persistence_evolution(RESULT, ax=ax)
    assert returned_ax is ax


def test_persistence_evolution_draws_one_line_per_regime():
    ax = plot_persistence_evolution(RESULT)
    assert len(ax.lines) == 2


def test_persistence_evolution_values_match_history():
    ax = plot_persistence_evolution(RESULT)
    expected_regime_0 = [tm.persistence(0) for tm in TRANSITION_MATRIX_HISTORY]
    expected_regime_1 = [tm.persistence(1) for tm in TRANSITION_MATRIX_HISTORY]
    y_data = [line.get_ydata() for line in ax.lines]
    assert any(np.allclose(y, expected_regime_0) for y in y_data)
    assert any(np.allclose(y, expected_regime_1) for y in y_data)
