from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from bayesian_regime_detector.distributions.gaussian_emission import GaussianEmission
from bayesian_regime_detector.inference.viterbi_decoder import ViterbiDecoder
from bayesian_regime_detector.markov.transition_matrix import TransitionMatrix
from bayesian_regime_detector.synthetic.generator import SyntheticGenerator
from bayesian_regime_detector.visualization.viterbi import plot_decoded_vs_true_states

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
decoder = ViterbiDecoder(initial_distribution, TransitionMatrix(transition_matrix), emissions)
path = decoder.decode(dataset.observations)

accuracy = np.mean(path.states == dataset.hidden_states.states)
print(f"Decoded accuracy vs. ground truth: {accuracy:.1%}")

plot_decoded_vs_true_states(dataset.hidden_states, path)

output_dir = Path(__file__).parent / "output"
output_dir.mkdir(exist_ok=True)
output_path = output_dir / "viterbi_decoding.png"
plt.savefig(output_path, dpi=150, bbox_inches="tight")
print(f"Saved to {output_path}")
