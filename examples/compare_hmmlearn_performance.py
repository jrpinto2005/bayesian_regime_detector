import time

import numpy as np
from hmmlearn.hmm import GaussianHMM

from bayesian_regime_detector.core.hidden_markov_model import HiddenMarkovModel
from bayesian_regime_detector.distributions.gaussian_emission import GaussianEmission
from bayesian_regime_detector.markov.transition_matrix import TransitionMatrix
from bayesian_regime_detector.synthetic.generator import SyntheticGenerator

TRUE_TRANSITION_MATRIX = np.array([[0.95, 0.05], [0.10, 0.90]])
TRUE_MEANS = np.array([0.0, 0.0])
TRUE_STDS = np.array([0.01, 0.05])

INITIAL_GUESS_PI = np.array([0.5, 0.5])
INITIAL_GUESS_TRANSITION_MATRIX = np.array([[0.8, 0.2], [0.2, 0.8]])
INITIAL_GUESS_STDS = np.array([0.015, 0.06])

generator = SyntheticGenerator(
    np.array([0.5, 0.5]), TRUE_TRANSITION_MATRIX, TRUE_MEANS, TRUE_STDS, seed=0
)
dataset = generator.generate(n_steps=3000)
observations_2d = dataset.observations.observations.reshape(-1, 1)

# --- hmmlearn: matching initial guess, matching stopping criteria ---
reference_model = GaussianHMM(
    n_components=2, covariance_type="diag", n_iter=50, tol=1e-6, init_params="", random_state=0
)
reference_model.startprob_ = INITIAL_GUESS_PI.copy()
reference_model.transmat_ = INITIAL_GUESS_TRANSITION_MATRIX.copy()
reference_model.means_ = TRUE_MEANS.reshape(-1, 1).copy()
reference_model.covars_ = (INITIAL_GUESS_STDS**2).reshape(-1, 1)

start = time.perf_counter()
reference_model.fit(observations_2d)
hmmlearn_fit_seconds = time.perf_counter() - start
hmmlearn_iterations = reference_model.monitor_.iter

# --- our implementation: same initial guess, same stopping criteria ---
our_model = HiddenMarkovModel(
    initial_distribution=INITIAL_GUESS_PI.copy(),
    transition_matrix=TransitionMatrix(INITIAL_GUESS_TRANSITION_MATRIX.copy()),
    emissions=[GaussianEmission(mean=0.0, std=s) for s in INITIAL_GUESS_STDS],
)
start = time.perf_counter()
training_result = our_model.fit(dataset.observations, max_iterations=50, tolerance=1e-6)
our_fit_seconds = time.perf_counter() - start
our_iterations = len(training_result.log_likelihood_history)

# --- report ---
print(f"{'':30}{'ours':>15}{'hmmlearn':>15}")
print(f"{'fit() wall time (s)':30}{our_fit_seconds:>15.4f}{hmmlearn_fit_seconds:>15.4f}")
print(f"{'iterations to converge':30}{our_iterations:>15}{hmmlearn_iterations:>15}")
print(f"{'time / iteration (s)':30}{our_fit_seconds / our_iterations:>15.4f}"
      f"{hmmlearn_fit_seconds / hmmlearn_iterations:>15.4f}")
speedup = our_fit_seconds / hmmlearn_fit_seconds
print(f"\nOurs is {speedup:,.0f}x slower than hmmlearn on this dataset.")

print("\n--- correctness (both started from the same deliberately imperfect guess) ---")
our_stds = sorted(e.std for e in our_model.emissions)
reference_stds = sorted(np.sqrt(reference_model.covars_.ravel()))
print(f"True stds:      {sorted(TRUE_STDS)}")
print(f"Our stds:       {[round(s, 5) for s in our_stds]}")
print(f"hmmlearn stds:  {[round(s, 5) for s in reference_stds]}")

our_score = our_model.score(dataset.observations)
reference_score = reference_model.score(observations_2d)
print(f"\nOur log-likelihood:      {our_score:.2f}")
print(f"hmmlearn log-likelihood: {reference_score:.2f}")

our_decoded = our_model.decode(dataset.observations).states
_, reference_decoded = reference_model.decode(observations_2d)
agreement = np.mean(our_decoded == reference_decoded)
print(f"\nDecoded-state agreement between the two implementations: {agreement:.1%}")
