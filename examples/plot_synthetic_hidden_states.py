from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from bayesian_regime_detector.synthetic.generator import SyntheticGenerator
from bayesian_regime_detector.visualization.hidden_states import plot_hidden_states

initial_distribution = np.array([0.5, 0.5])
transition_matrix = np.array(
    [
        [0.95, 0.05],
        [0.10, 0.90],
    ]
)
means = np.array([0.0, 0.0])
stds = np.array([0.01, 0.05])

generator = SyntheticGenerator(initial_distribution, transition_matrix, means, stds, seed=7)
dataset = generator.generate(n_steps=200)

plot_hidden_states(dataset.hidden_states)

output_dir = Path(__file__).parent / "output"
output_dir.mkdir(exist_ok=True)
output_path = output_dir / "hidden_states_timeline.png"
plt.savefig(output_path, dpi=150, bbox_inches="tight")
print(f"Saved to {output_path}")
