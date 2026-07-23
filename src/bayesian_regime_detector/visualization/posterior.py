import matplotlib.pyplot as plt

from bayesian_regime_detector.inference.posterior_table import PosteriorTable


def plot_posterior_probabilities(table: PosteriorTable, ax: plt.Axes | None = None) -> plt.Axes:
    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 4))
    for state in range(table.gamma.shape[1]):
        ax.plot(table.gamma[:, state], label=f"Regime {state}")
    ax.set_xlabel('Time')
    ax.set_ylabel('Posterior Probability')
    ax.set_title('Posterior Probabilities Over Time')
    ax.legend()
    return ax