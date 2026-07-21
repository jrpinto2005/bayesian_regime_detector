from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from bayesian_regime_detector.markov.transition_matrix import TransitionMatrix
from bayesian_regime_detector.visualization.transition_graph import plot_transition_graph

transition_matrix = TransitionMatrix(
    np.array(
        [
            [0.95, 0.05],
            [0.10, 0.90],
        ]
    )
)

plot_transition_graph(transition_matrix)

output_dir = Path(__file__).parent / "output"
output_dir.mkdir(exist_ok=True)
output_path = output_dir / "transition_graph.png"
plt.savefig(output_path, dpi=150, bbox_inches="tight")
print(f"Saved to {output_path}")
