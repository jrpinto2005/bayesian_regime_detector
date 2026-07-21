import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch

from bayesian_regime_detector.markov.transition_matrix import TransitionMatrix

_NEGLIGIBLE_PROBABILITY = 1e-6
_NODE_RADIUS = 0.15
_LAYOUT_RADIUS = 1.0


def plot_transition_graph(
    transition_matrix: TransitionMatrix, ax: plt.Axes | None = None
) -> plt.Axes:
    if ax is None:
        _, ax = plt.subplots(figsize=(6, 6))

    n_states = transition_matrix.n_states
    positions = _node_positions(n_states)

    for state, pos in positions.items():
        node = Circle(pos, _NODE_RADIUS, facecolor="lightsteelblue", edgecolor="black", zorder=3)
        ax.add_patch(node)
        ax.text(*pos, str(state), ha="center", va="center", zorder=4)

    for i in range(n_states):
        for j in range(n_states):
            probability = transition_matrix.matrix[i, j]
            if probability < _NEGLIGIBLE_PROBABILITY:
                continue
            if i == j:
                _draw_self_loop(ax, positions[i], probability)
            else:
                _draw_transition_arrow(ax, positions[i], positions[j], probability)

    ax.set_xlim(-1.6, 1.6)
    ax.set_ylim(-1.6, 1.6)
    ax.set_aspect("equal")
    ax.axis("off")
    return ax


def _node_positions(n_states: int) -> dict[int, np.ndarray]:
    return {
        state: _LAYOUT_RADIUS
        * np.array(
            [
                np.cos(2 * np.pi * state / n_states + np.pi / 2),
                np.sin(2 * np.pi * state / n_states + np.pi / 2),
            ]
        )
        for state in range(n_states)
    }


def _draw_self_loop(ax: plt.Axes, pos: np.ndarray, probability: float) -> None:
    direction_from_center = pos / np.linalg.norm(pos)
    loop_center = pos + direction_from_center * _NODE_RADIUS * 2.2
    ax.add_patch(Circle(loop_center, _NODE_RADIUS * 0.8, facecolor="none", edgecolor="black"))
    ax.text(*loop_center, f"{probability:.2f}", ha="center", va="center", fontsize=8)


def _draw_transition_arrow(
    ax: plt.Axes, start: np.ndarray, end: np.ndarray, probability: float
) -> None:
    direction = (end - start) / np.linalg.norm(end - start)
    arrow_start = start + direction * _NODE_RADIUS
    arrow_end = end - direction * _NODE_RADIUS
    ax.add_patch(
        FancyArrowPatch(
            arrow_start,
            arrow_end,
            connectionstyle="arc3,rad=0.3",
            arrowstyle="-|>",
            mutation_scale=15,
            color="black",
        )
    )
    midpoint = (arrow_start + arrow_end) / 2
    perpendicular = np.array([-direction[1], direction[0]]) * 0.3
    label_pos = midpoint + perpendicular
    ax.text(*label_pos, f"{probability:.2f}", ha="center", va="center", fontsize=8)
