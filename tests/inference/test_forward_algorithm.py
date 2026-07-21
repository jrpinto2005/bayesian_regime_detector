import numpy as np
import pytest

from bayesian_regime_detector.distributions.gaussian_emission import GaussianEmission
from bayesian_regime_detector.inference.forward_algorithm import ForwardAlgorithm
from bayesian_regime_detector.markov.transition_matrix import TransitionMatrix
from bayesian_regime_detector.synthetic.generator import SyntheticGenerator
from bayesian_regime_detector.synthetic.observation_sequence import ObservationSequence

INITIAL_DISTRIBUTION = np.array([0.6, 0.4])
TRANSITION_MATRIX = TransitionMatrix(np.array([[0.7, 0.3], [0.4, 0.6]]))
EMISSIONS = [GaussianEmission(mean=0.0, std=1.0), GaussianEmission(mean=5.0, std=1.0)]


def test_matches_manual_computation_for_a_small_toy_example():
    observations = ObservationSequence(observations=np.array([0.5, 5.2]))

    algorithm = ForwardAlgorithm(INITIAL_DISTRIBUTION, TRANSITION_MATRIX, EMISSIONS)
    table = algorithm.run(observations)

    # Manual computation in raw probability space -- safe here since T=2 and states are
    # well separated, so nothing underflows. This is the independent reference.
    b = np.array([[e.pdf(y) for e in EMISSIONS] for y in observations.observations])
    alpha = np.empty((2, 2))
    alpha[0] = INITIAL_DISTRIBUTION * b[0]
    for state in range(2):
        alpha[1, state] = np.sum(alpha[0] * TRANSITION_MATRIX.matrix[:, state]) * b[1, state]

    assert np.allclose(np.exp(table.log_alpha), alpha)


def test_log_likelihood_matches_sum_of_final_alpha():
    observations = ObservationSequence(observations=np.array([0.5, 5.2, 4.8]))
    algorithm = ForwardAlgorithm(INITIAL_DISTRIBUTION, TRANSITION_MATRIX, EMISSIONS)
    table = algorithm.run(observations)

    expected = np.log(np.sum(np.exp(table.log_alpha[-1])))
    assert table.log_likelihood == pytest.approx(expected)


def test_filtered_probabilities_sum_to_one_at_each_time_step():
    observations = ObservationSequence(observations=np.array([0.5, 5.2, 4.8, 0.1]))
    algorithm = ForwardAlgorithm(INITIAL_DISTRIBUTION, TRANSITION_MATRIX, EMISSIONS)
    table = algorithm.run(observations)

    row_sums = table.filtered_probabilities.sum(axis=1)
    assert np.allclose(row_sums, 1.0)


def test_log_likelihood_stays_finite_for_long_sequences():
    # Long enough that raw-probability-space forward would underflow to exactly 0.0.
    transition_matrix = TransitionMatrix(np.array([[0.95, 0.05], [0.10, 0.90]]))
    emissions = [GaussianEmission(mean=0.0, std=0.01), GaussianEmission(mean=0.0, std=0.05)]
    generator = SyntheticGenerator(
        np.array([0.5, 0.5]),
        transition_matrix.matrix,
        np.array([0.0, 0.0]),
        np.array([0.01, 0.05]),
        seed=0,
    )
    dataset = generator.generate(n_steps=2000)

    algorithm = ForwardAlgorithm(np.array([0.5, 0.5]), transition_matrix, emissions)
    table = algorithm.run(dataset.observations)

    assert np.isfinite(table.log_likelihood)


def test_rejects_mismatched_number_of_emissions():
    with pytest.raises(ValueError):
        ForwardAlgorithm(INITIAL_DISTRIBUTION, TRANSITION_MATRIX, [EMISSIONS[0]])
