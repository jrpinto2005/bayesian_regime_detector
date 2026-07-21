from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from bayesian_regime_detector.synthetic.generator import SyntheticGenerator
from bayesian_regime_detector.visualization.observations import plot_observations_by_regime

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
dataset = generator.generate(n_steps=2000)

plot_observations_by_regime(dataset.hidden_states, dataset.observations)

output_dir = Path(__file__).parent / "output"
output_dir.mkdir(exist_ok=True)
output_path = output_dir / "observations_by_regime.png"
plt.savefig(output_path, dpi=150, bbox_inches="tight")
print(f"Saved to {output_path}")
