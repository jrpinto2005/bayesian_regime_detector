from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from bayesian_regime_detector.core.hidden_markov_model import HiddenMarkovModel
from bayesian_regime_detector.distributions.gaussian_emission import GaussianEmission
from bayesian_regime_detector.markov.transition_matrix import TransitionMatrix
from bayesian_regime_detector.synthetic.generator import SyntheticGenerator
from bayesian_regime_detector.visualization.viterbi import plot_decoded_vs_true_states

true_transition_matrix = np.array([[0.95, 0.05], [0.10, 0.90]])
true_means = np.array([0.0, 0.0])
true_stds = np.array([0.01, 0.05])

generator = SyntheticGenerator(
    np.array([0.5, 0.5]), true_transition_matrix, true_means, true_stds, seed=0
)
dataset = generator.generate(n_steps=2000)

# A deliberately rough starting guess -- the model has to learn the true parameters
# above entirely from the unlabeled observations.
model = HiddenMarkovModel(
    initial_distribution=np.array([0.5, 0.5]),
    transition_matrix=TransitionMatrix(np.array([[0.8, 0.2], [0.2, 0.8]])),
    emissions=[GaussianEmission(mean=0.0, std=0.015), GaussianEmission(mean=0.0, std=0.06)],
)

# fit() -- learn parameters from data (Baum-Welch), updating the model in place.
training_result = model.fit(dataset.observations, max_iterations=50, tolerance=1e-6)
n_iterations = len(training_result.log_likelihood_history)
print(f"Converged: {training_result.converged} after {n_iterations} iterations")
print(f"Recovered stds: {sorted(e.std for e in model.emissions)} (true: {sorted(true_stds)})")

# score() -- total log-likelihood of the data under the fitted model.
print(f"score(): {model.score(dataset.observations):.2f}")

# decode() -- most probable hidden state sequence (Viterbi).
decoded_path = model.decode(dataset.observations)
accuracy = np.mean(decoded_path.states == dataset.hidden_states.states)
print(f"Decoded-vs-true accuracy: {accuracy:.1%}")

# sample() -- simulate new data from the now-fitted model.
sampled_states, sampled_observations = model.sample(n_steps=200, rng=np.random.default_rng(1))
print(f"Sampled {len(sampled_states)} new steps from the fitted model.")

plot_decoded_vs_true_states(dataset.hidden_states, decoded_path)

output_dir = Path(__file__).parent / "output"
output_dir.mkdir(exist_ok=True)
output_path = output_dir / "hidden_markov_model.png"
plt.savefig(output_path, dpi=150, bbox_inches="tight")
print(f"Saved to {output_path}")
