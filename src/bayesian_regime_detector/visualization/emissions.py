import matplotlib.pyplot as plt
import numpy as np

from bayesian_regime_detector.distributions.gaussian_emission import GaussianEmission


def plot_emission_pdf(
    emission: GaussianEmission,
    ax: plt.Axes | None = None,
    x_range: tuple[float, float] | None = None,
    label: str | None = None,) -> plt.Axes:
    """Plot the probability density function of an emission distribution."""
    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 4))
    if x_range is None:
        x_range = (emission.mean - 4 * emission.std, emission.mean + 4 * emission.std)
    x = np.linspace(x_range[0], x_range[1], 200)
    y = emission.pdf(x)
    ax.plot(x, y, label=label)
    if label is not None:
        ax.legend()
    return ax