from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from bayesian_regime_detector.distributions.gaussian_emission import GaussianEmission
from bayesian_regime_detector.inference.baum_welch_trainer import BaumWelchTrainer
from bayesian_regime_detector.markov.transition_matrix import TransitionMatrix
from bayesian_regime_detector.synthetic.generator import SyntheticGenerator
from bayesian_regime_detector.visualization.baum_welch import (
    plot_log_likelihood_history,
    plot_parameter_evolution,
    plot_persistence_evolution,
)

true_transition_matrix = np.array([[0.95, 0.05], [0.10, 0.90]])
true_means = np.array([0.0, 0.0])
true_stds = np.array([0.01, 0.05])

generator = SyntheticGenerator(
    np.array([0.5, 0.5]), true_transition_matrix, true_means, true_stds, seed=0
)
dataset = generator.generate(n_steps=3000)

# Deliberately imperfect starting guess -- Baum-Welch has to recover the true
# parameters above from this.
initial_guess_pi = np.array([0.5, 0.5])
initial_guess_transition_matrix = TransitionMatrix(np.array([[0.8, 0.2], [0.2, 0.8]]))
initial_guess_emissions = [
    GaussianEmission(mean=0.0, std=0.015),
    GaussianEmission(mean=0.0, std=0.06),
]

trainer = BaumWelchTrainer(max_iterations=50, tolerance=1e-6)
result = trainer.fit(
    dataset.observations,
    initial_guess_pi,
    initial_guess_transition_matrix,
    initial_guess_emissions,
)

print(f"Converged: {result.converged} after {len(result.log_likelihood_history)} iterations")
print(f"True stds: {sorted(true_stds)}")
print(f"Recovered stds: {sorted(e.std for e in result.emissions)}")

fig, axes = plt.subplots(2, 2, figsize=(12, 8))
plot_log_likelihood_history(result, ax=axes[0, 0])
plot_persistence_evolution(result, ax=axes[0, 1])
plot_parameter_evolution(result, parameter_name="mean", ax=axes[1, 0])
plot_parameter_evolution(result, parameter_name="std", ax=axes[1, 1])
fig.tight_layout()

output_dir = Path(__file__).parent / "output"
output_dir.mkdir(exist_ok=True)
output_path = output_dir / "baum_welch_training.png"
plt.savefig(output_path, dpi=150, bbox_inches="tight")
print(f"Saved to {output_path}")
