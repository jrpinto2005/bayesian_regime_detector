import numpy as np

from bayesian_regime_detector.distributions.gaussian_emission import GaussianEmission
from bayesian_regime_detector.inference.backward_algorithm import BackwardAlgorithm
from bayesian_regime_detector.inference.forward_algorithm import ForwardAlgorithm
from bayesian_regime_detector.inference.pairwise_posterior import PairwisePosterior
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


def test_matches_manual_computation_for_a_small_toy_example():
    observations = ObservationSequence(observations=np.array([0.5, 5.2, 4.8]))
    forward_table, backward_table = _tables(observations)

    pairwise = PairwisePosterior(TRANSITION_MATRIX, EMISSIONS)
    xi = pairwise.compute(forward_table, backward_table, observations)

    # Manual computation in raw probability space -- independent reference, safe here
    # since T=3 and states are well separated.
    alpha = np.exp(forward_table.log_alpha)
    beta = np.exp(backward_table.log_beta)
    b = np.array([[e.pdf(y) for e in EMISSIONS] for y in observations.observations])
    likelihood = np.exp(forward_table.log_likelihood)

    n_steps = len(observations)
    expected = np.empty((n_steps - 1, 2, 2))
    for t in range(n_steps - 1):
        for i in range(2):
            for j in range(2):
                expected[t, i, j] = (
                    alpha[t, i]
                    * TRANSITION_MATRIX.matrix[i, j]
                    * b[t + 1, j]
                    * beta[t + 1, j]
                    / likelihood
                )

    assert np.allclose(xi, expected)


def test_shape_is_correct():
    observations = ObservationSequence(observations=np.array([0.5, 5.2, 4.8, 0.1]))
    forward_table, backward_table = _tables(observations)

    pairwise = PairwisePosterior(TRANSITION_MATRIX, EMISSIONS)
    xi = pairwise.compute(forward_table, backward_table, observations)

    assert xi.shape == (3, 2, 2)


def test_sums_to_one_over_all_state_pairs_at_each_time_step():
    observations = ObservationSequence(observations=np.array([0.5, 5.2, 4.8, 0.1]))
    forward_table, backward_table = _tables(observations)

    pairwise = PairwisePosterior(TRANSITION_MATRIX, EMISSIONS)
    xi = pairwise.compute(forward_table, backward_table, observations)

    assert np.allclose(xi.sum(axis=(1, 2)), 1.0)


def test_marginalizing_over_next_state_recovers_gamma():
    observations = ObservationSequence(observations=np.array([0.5, 5.2, 4.8, 0.1]))
    forward_table, backward_table = _tables(observations)
    posterior_table = PosteriorDecoder().decode(forward_table, backward_table)

    pairwise = PairwisePosterior(TRANSITION_MATRIX, EMISSIONS)
    xi = pairwise.compute(forward_table, backward_table, observations)

    marginalized = xi.sum(axis=2)
    assert np.allclose(marginalized, posterior_table.gamma[:-1])


def test_stays_finite_for_long_sequences():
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

    pairwise = PairwisePosterior(transition_matrix, emissions)
    xi = pairwise.compute(forward_table, backward_table, dataset.observations)

    assert np.all(np.isfinite(xi))
