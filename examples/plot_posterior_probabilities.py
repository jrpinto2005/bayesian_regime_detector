from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from bayesian_regime_detector.distributions.gaussian_emission import GaussianEmission
from bayesian_regime_detector.inference.backward_algorithm import BackwardAlgorithm
from bayesian_regime_detector.inference.forward_algorithm import ForwardAlgorithm
from bayesian_regime_detector.inference.posterior_decoder import PosteriorDecoder
from bayesian_regime_detector.markov.transition_matrix import TransitionMatrix
from bayesian_regime_detector.synthetic.generator import SyntheticGenerator
from bayesian_regime_detector.visualization.forward import plot_filtered_probabilities
from bayesian_regime_detector.visualization.posterior import plot_posterior_probabilities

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

emissions = [GaussianEmission(mean=m, std=s) for m, s in zip(means, stds, strict=True)]
forward_table = ForwardAlgorithm(
    initial_distribution, TransitionMatrix(transition_matrix), emissions
).run(dataset.observations)
backward_table = BackwardAlgorithm(TransitionMatrix(transition_matrix), emissions).run(
    dataset.observations
)
posterior_table = PosteriorDecoder().decode(forward_table, backward_table)

fig, (ax_top, ax_bottom) = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
plot_filtered_probabilities(forward_table, ax=ax_top)
ax_top.set_title("Filtered (Forward only -- past)")
plot_posterior_probabilities(posterior_table, ax=ax_bottom)
ax_bottom.set_title("Smoothed (Forward + Backward -- past and future)")

output_dir = Path(__file__).parent / "output"
output_dir.mkdir(exist_ok=True)
output_path = output_dir / "posterior_probabilities.png"
plt.savefig(output_path, dpi=150, bbox_inches="tight")
print(f"Saved to {output_path}")
