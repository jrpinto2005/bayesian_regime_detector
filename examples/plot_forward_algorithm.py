from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from bayesian_regime_detector.distributions.gaussian_emission import GaussianEmission
from bayesian_regime_detector.inference.forward_algorithm import ForwardAlgorithm
from bayesian_regime_detector.markov.transition_matrix import TransitionMatrix
from bayesian_regime_detector.synthetic.generator import SyntheticGenerator
from bayesian_regime_detector.visualization.forward import (
    plot_cumulative_log_likelihood,
    plot_filtered_probabilities,
)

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

algorithm = ForwardAlgorithm(
    initial_distribution,
    TransitionMatrix(transition_matrix),
    [GaussianEmission(mean=m, std=s) for m, s in zip(means, stds, strict=True)],
)
table = algorithm.run(dataset.observations)

fig, (ax_top, ax_bottom) = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
plot_filtered_probabilities(table, ax=ax_top)
plot_cumulative_log_likelihood(table, ax=ax_bottom)

output_dir = Path(__file__).parent / "output"
output_dir.mkdir(exist_ok=True)
output_path = output_dir / "forward_algorithm.png"
plt.savefig(output_path, dpi=150, bbox_inches="tight")
print(f"Saved to {output_path}")
