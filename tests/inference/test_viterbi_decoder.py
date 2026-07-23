import numpy as np
import pytest

from bayesian_regime_detector.distributions.gaussian_emission import GaussianEmission
from bayesian_regime_detector.inference.viterbi_decoder import ViterbiDecoder
from bayesian_regime_detector.markov.transition_matrix import TransitionMatrix
from bayesian_regime_detector.synthetic.generator import SyntheticGenerator
from bayesian_regime_detector.synthetic.observation_sequence import ObservationSequence

INITIAL_DISTRIBUTION = np.array([0.6, 0.4])
TRANSITION_MATRIX = TransitionMatrix(np.array([[0.7, 0.3], [0.4, 0.6]]))
EMISSIONS = [GaussianEmission(mean=0.0, std=1.0), GaussianEmission(mean=5.0, std=1.0)]


def test_matches_manual_computation_for_a_small_toy_example():
    observations = ObservationSequence(observations=np.array([0.5, 5.2, 4.8]))
    decoder = ViterbiDecoder(INITIAL_DISTRIBUTION, TRANSITION_MATRIX, EMISSIONS)
    path = decoder.decode(observations)

    # Manual computation in raw probability space -- independent reference, safe here
    # since T=3 and states are well separated.
    b = np.array([[e.pdf(y) for e in EMISSIONS] for y in observations.observations])
    n_steps = len(observations.observations)
    delta = np.empty((n_steps, 2))
    psi = np.empty((n_steps, 2), dtype=int)
    delta[0] = INITIAL_DISTRIBUTION * b[0]
    for t in range(1, n_steps):
        for state in range(2):
            candidates = delta[t - 1] * TRANSITION_MATRIX.matrix[:, state]
            psi[t, state] = np.argmax(candidates)
            delta[t, state] = candidates.max() * b[t, state]

    expected_states = np.empty(n_steps, dtype=int)
    expected_states[-1] = np.argmax(delta[-1])
    for t in range(n_steps - 1, 0, -1):
        expected_states[t - 1] = psi[t, expected_states[t]]

    assert np.array_equal(path.states, expected_states)
    assert path.log_probability == pytest.approx(np.log(delta[-1].max()))


def test_decodes_the_obviously_correct_path_for_well_separated_regimes():
    observations = ObservationSequence(observations=np.array([0.5, 5.2, 4.8]))
    decoder = ViterbiDecoder(INITIAL_DISTRIBUTION, TRANSITION_MATRIX, EMISSIONS)
    path = decoder.decode(observations)
    assert np.array_equal(path.states, [0, 1, 1])


def test_decoded_path_length_matches_observations():
    observations = ObservationSequence(observations=np.array([0.5, 5.2, 4.8, 0.1]))
    decoder = ViterbiDecoder(INITIAL_DISTRIBUTION, TRANSITION_MATRIX, EMISSIONS)
    path = decoder.decode(observations)
    assert len(path) == 4


def test_log_probability_stays_finite_for_long_sequences():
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

    decoder = ViterbiDecoder(np.array([0.5, 0.5]), transition_matrix, emissions)
    path = decoder.decode(dataset.observations)

    assert np.isfinite(path.log_probability)


def test_decoded_states_closely_match_ground_truth_on_synthetic_data():
    transition_matrix = TransitionMatrix(np.array([[0.95, 0.05], [0.10, 0.90]]))
    emissions = [GaussianEmission(mean=0.0, std=0.01), GaussianEmission(mean=0.0, std=0.05)]
    generator = SyntheticGenerator(
        np.array([0.5, 0.5]),
        transition_matrix.matrix,
        np.array([0.0, 0.0]),
        np.array([0.01, 0.05]),
        seed=7,
    )
    dataset = generator.generate(n_steps=2000)

    decoder = ViterbiDecoder(np.array([0.5, 0.5]), transition_matrix, emissions)
    path = decoder.decode(dataset.observations)

    accuracy = np.mean(path.states == dataset.hidden_states.states)
    assert accuracy > 0.7


def test_rejects_mismatched_number_of_emissions():
    with pytest.raises(ValueError):
        ViterbiDecoder(INITIAL_DISTRIBUTION, TRANSITION_MATRIX, [EMISSIONS[0]])
