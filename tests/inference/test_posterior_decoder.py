import numpy as np
import pytest

from bayesian_regime_detector.distributions.gaussian_emission import GaussianEmission
from bayesian_regime_detector.inference.backward_algorithm import BackwardAlgorithm
from bayesian_regime_detector.inference.forward_algorithm import ForwardAlgorithm
from bayesian_regime_detector.inference.posterior_decoder import PosteriorDecoder
from bayesian_regime_detector.markov.transition_matrix import TransitionMatrix
from bayesian_regime_detector.synthetic.generator import SyntheticGenerator
from bayesian_regime_detector.synthetic.observation_sequence import ObservationSequence

INITIAL_DISTRIBUTION = np.array([0.6, 0.4])
TRANSITION_MATRIX = TransitionMatrix(np.array([[0.7, 0.3], [0.4, 0.6]]))
EMISSIONS = [GaussianEmission(mean=0.0, std=1.0), GaussianEmission(mean=5.0, std=1.0)]


def _tables(observations: ObservationSequence):
    forward_table = ForwardAlgorithm(INITIAL_DISTRIBUTION, TRANSITION_MATRIX, EMISSIONS).run(
        observations
    )
    backward_table = BackwardAlgorithm(TRANSITION_MATRIX, EMISSIONS).run(observations)
    return forward_table, backward_table


def test_gamma_sums_to_one_at_each_time_step():
    observations = ObservationSequence(observations=np.array([0.5, 5.2, 4.8]))
    forward_table, backward_table = _tables(observations)

    posterior_table = PosteriorDecoder().decode(forward_table, backward_table)

    assert np.allclose(posterior_table.gamma.sum(axis=1), 1.0)


def test_matches_manual_computation_for_a_small_toy_example():
    observations = ObservationSequence(observations=np.array([0.5, 5.2, 4.8]))
    forward_table, backward_table = _tables(observations)

    posterior_table = PosteriorDecoder().decode(forward_table, backward_table)

    unnormalized = np.exp(forward_table.log_alpha) * np.exp(backward_table.log_beta)
    expected = unnormalized / unnormalized.sum(axis=1, keepdims=True)
    assert np.allclose(posterior_table.gamma, expected)


def test_gamma_at_final_time_step_matches_filtered_probabilities():
    observations = ObservationSequence(observations=np.array([0.5, 5.2, 4.8, 0.1]))
    forward_table, backward_table = _tables(observations)

    posterior_table = PosteriorDecoder().decode(forward_table, backward_table)

    assert np.allclose(posterior_table.gamma[-1], forward_table.filtered_probabilities[-1])


def test_gamma_stays_valid_for_long_sequences():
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

    forward_table = ForwardAlgorithm(np.array([0.5, 0.5]), transition_matrix, emissions).run(
        dataset.observations
    )
    backward_table = BackwardAlgorithm(transition_matrix, emissions).run(dataset.observations)

    posterior_table = PosteriorDecoder().decode(forward_table, backward_table)

    assert np.all(np.isfinite(posterior_table.gamma))
    assert np.allclose(posterior_table.gamma.sum(axis=1), 1.0)


def test_rejects_mismatched_table_shapes():
    observations_short = ObservationSequence(observations=np.array([0.5, 5.2]))
    observations_long = ObservationSequence(observations=np.array([0.5, 5.2, 4.8]))
    forward_table, _ = _tables(observations_long)
    _, backward_table = _tables(observations_short)

    with pytest.raises(ValueError):
        PosteriorDecoder().decode(forward_table, backward_table)
