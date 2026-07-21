import matplotlib.pyplot as plt
import numpy as np
import pytest

from bayesian_regime_detector.distributions.gaussian_emission import GaussianEmission
from bayesian_regime_detector.visualization.emissions import plot_emission_pdf


def test_returns_axes():
    emission = GaussianEmission(mean=0.0, std=1.0)
    ax = plot_emission_pdf(emission)
    assert isinstance(ax, plt.Axes)


def test_uses_provided_axes_instead_of_creating_a_new_one():
    emission = GaussianEmission(mean=0.0, std=1.0)
    _, ax = plt.subplots()
    returned_ax = plot_emission_pdf(emission, ax=ax)
    assert returned_ax is ax


def test_curve_values_match_the_emission_pdf():
    emission = GaussianEmission(mean=0.02, std=0.05)
    ax = plot_emission_pdf(emission, x_range=(-0.2, 0.2))
    line = ax.lines[0]
    x = line.get_xdata()
    y = line.get_ydata()
    assert np.allclose(y, emission.pdf(x))


def test_default_x_range_is_centered_on_the_mean():
    emission = GaussianEmission(mean=0.5, std=0.1)
    ax = plot_emission_pdf(emission)
    x = ax.lines[0].get_xdata()
    assert x.min() + x.max() == pytest.approx(2 * emission.mean, abs=1e-6)


def test_multiple_calls_on_the_same_axes_overlay_curves_with_a_legend():
    low_volatility = GaussianEmission(mean=0.0, std=0.01)
    high_volatility = GaussianEmission(mean=0.0, std=0.05)
    _, ax = plt.subplots()
    plot_emission_pdf(low_volatility, ax=ax, x_range=(-0.2, 0.2), label="Low volatility")
    plot_emission_pdf(high_volatility, ax=ax, x_range=(-0.2, 0.2), label="High volatility")
    assert len(ax.lines) == 2
    assert ax.get_legend() is not None
