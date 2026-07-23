import matplotlib.pyplot as plt

from bayesian_regime_detector.inference.forward_table import ForwardTable


def plot_filtered_probabilities(table: ForwardTable, ax: plt.Axes | None = None) -> plt.Axes:
    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 4))
    filtered_probs = table.filtered_probabilities
    for state in range(filtered_probs.shape[1]):
        ax.plot(filtered_probs[:, state], label=f"Regime {state}")
    ax.set_xlabel('Time')
    ax.set_ylabel('Filtered Probability')
    ax.set_title('Filtered Probabilities Over Time')
    ax.legend()
    return ax

def plot_cumulative_log_likelihood(table: ForwardTable, ax: plt.Axes | None = None) -> plt.Axes:
    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(range(len(table)), table.cumulative_log_likelihood)
    return ax