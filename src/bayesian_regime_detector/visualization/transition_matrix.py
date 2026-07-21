import matplotlib.pyplot as plt
import numpy as np


def plot_transition_matrix(transition_matrix: np.ndarray, ax: plt.Axes | None = None) -> plt.Axes:
    if ax is None:
        fig, ax = plt.subplots(figsize=(6, 6))
    ax.imshow(transition_matrix, cmap='Blues', vmin=0, vmax=1)
    for i in range(transition_matrix.shape[0]):
        for j in range(transition_matrix.shape[1]):
            ax.text(j, i, f"{transition_matrix[i, j]:.2f}", ha='center', va='center')
    ax.set_xlabel('Next State')
    ax.set_ylabel('Current State')
    ax.set_title('Transition Matrix')
    return ax