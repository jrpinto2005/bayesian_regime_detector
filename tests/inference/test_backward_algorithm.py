import numpy as np
import pytest

from bayesian_regime_detector.distributions.gaussian_emission import GaussianEmission
from bayesian_regime_detector.inference.backward_algorithm import BackwardAlgorithm
from bayesian_regime_detector.inference.forward_algorithm import ForwardAlgorithm
from bayesian_regime_detector.inference.log_space import log_sum_exp
from bayesian_regime_detector.markov.transition_matrix import TransitionMatrix
from bayesian_regime_detector.synthetic.generator import SyntheticGenerator
from bayesian_regime_detector.synthetic.observation_sequence import ObservationSequence

INITIAL_DISTRIBUTION = np.array([0.6, 0.4])
TRANSITION_MATRIX = TransitionMatrix(np.array([[0.7, 0.3], [0.4, 0.6]]))
EMISSIONS = [GaussianEmission(mean=0.0, std=1.0), GaussianEmission(mean=5.0, std=1.0)]


def test_matches_manual_computation_for_a_small_toy_example():
    observations = ObservationSequence(observations=np.array([0.5, 5.2, 4.8]))
    algorithm = BackwardAlgorithm(TRANSITION_MATRIX, EMISSIONS)
    table = algorithm.run(observations)

    # Manual computation in raw probability space -- safe here since T=3 and states are
    # well separated, so nothing underflows. This is the independent reference.
    b = np.array([[e.pdf(y) for e in EMISSIONS] for y in observations.observations])
    beta = np.empty((3, 2))
    beta[2] = 1.0
    for t in (1, 0):
        for state in range(2):
            beta[t, state] = np.sum(TRANSITION_MATRIX.matrix[state, :] * b[t + 1] * beta[t + 1])

    assert np.allclose(np.exp(table.log_beta), beta)


def test_base_case_is_one_for_every_state():
    observations = ObservationSequence(observations=np.array([0.5, 5.2]))
    algorithm = BackwardAlgorithm(TRANSITION_MATRIX, EMISSIONS)
    table = algorithm.run(observations)
    assert np.allclose(table.log_beta[-1], 0.0)


def test_forward_and_backward_agree_on_total_likelihood_at_every_time_step():
    observations = ObservationSequence(observations=np.array([0.5, 5.2, 4.8, 0.1]))

    forward_table = ForwardAlgorithm(INITIAL_DISTRIBUTION, TRANSITION_MATRIX, EMISSIONS).run(
        observations
    )
    backward_table = BackwardAlgorithm(TRANSITION_MATRIX, EMISSIONS).run(observations)

    for t in range(len(observations)):
        combined = log_sum_exp(forward_table.log_alpha[t] + backward_table.log_beta[t])
        assert combined == pytest.approx(forward_table.log_likelihood)


def test_log_beta_stays_finite_for_long_sequences():
    # Long enough that raw-probability-space backward would underflow to exactly 0.0.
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

    algorithm = BackwardAlgorithm(transition_matrix, emissions)
    table = algorithm.run(dataset.observations)

    assert np.all(np.isfinite(table.log_beta))


def test_rejects_mismatched_number_of_emissions():
    with pytest.raises(ValueError):
        BackwardAlgorithm(TRANSITION_MATRIX, [EMISSIONS[0]])
