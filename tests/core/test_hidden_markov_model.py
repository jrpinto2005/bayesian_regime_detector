import numpy as np
import pytest

from bayesian_regime_detector.core.hidden_markov_model import HiddenMarkovModel
from bayesian_regime_detector.distributions.gaussian_emission import GaussianEmission
from bayesian_regime_detector.inference.backward_algorithm import BackwardAlgorithm
from bayesian_regime_detector.inference.forward_algorithm import ForwardAlgorithm
from bayesian_regime_detector.inference.posterior_decoder import PosteriorDecoder
from bayesian_regime_detector.inference.viterbi_decoder import ViterbiDecoder
from bayesian_regime_detector.markov.transition_matrix import TransitionMatrix
from bayesian_regime_detector.synthetic.generator import SyntheticGenerator
from bayesian_regime_detector.synthetic.observation_sequence import ObservationSequence

INITIAL_DISTRIBUTION = np.array([0.6, 0.4])
TRANSITION_MATRIX = TransitionMatrix(np.array([[0.7, 0.3], [0.4, 0.6]]))
EMISSIONS = [GaussianEmission(mean=0.0, std=1.0), GaussianEmission(mean=5.0, std=1.0)]


def _model() -> HiddenMarkovModel:
    return HiddenMarkovModel(INITIAL_DISTRIBUTION, TRANSITION_MATRIX, EMISSIONS)


def test_score_matches_forward_algorithm_directly():
    observations = ObservationSequence(observations=np.array([0.5, 5.2, 4.8]))
    model = _model()

    expected = ForwardAlgorithm(INITIAL_DISTRIBUTION, TRANSITION_MATRIX, EMISSIONS).run(
        observations
    ).log_likelihood

    assert model.score(observations) == pytest.approx(expected)


def test_decode_matches_viterbi_decoder_directly():
    observations = ObservationSequence(observations=np.array([0.5, 5.2, 4.8]))
    model = _model()

    expected = ViterbiDecoder(INITIAL_DISTRIBUTION, TRANSITION_MATRIX, EMISSIONS).decode(
        observations
    )

    result = model.decode(observations)
    assert np.array_equal(result.states, expected.states)


def test_posterior_matches_manual_forward_backward_combination():
    observations = ObservationSequence(observations=np.array([0.5, 5.2, 4.8]))
    model = _model()

    forward_table = ForwardAlgorithm(INITIAL_DISTRIBUTION, TRANSITION_MATRIX, EMISSIONS).run(
        observations
    )
    backward_table = BackwardAlgorithm(TRANSITION_MATRIX, EMISSIONS).run(observations)
    expected = PosteriorDecoder().decode(forward_table, backward_table)

    result = model.posterior(observations)
    assert np.allclose(result.gamma, expected.gamma)


def test_sample_returns_correctly_shaped_sequences():
    model = _model()
    hidden_states, observations = model.sample(n_steps=50, rng=np.random.default_rng(0))

    assert len(hidden_states) == 50
    assert len(observations) == 50
    assert set(hidden_states.states).issubset({0, 1})


def test_sample_first_observation_comes_from_the_first_hidden_states_own_emission():
    # Forces the initial state to always be regime 1 (mean=5.0), so if observations[0]
    # were drawn from the wrong emission (e.g. always emissions[0], mean=0.0), it would
    # land far from 5.0 instead.
    model = HiddenMarkovModel(
        initial_distribution=np.array([0.0, 1.0]),
        transition_matrix=TRANSITION_MATRIX,
        emissions=EMISSIONS,
    )
    _, observations = model.sample(n_steps=1, rng=np.random.default_rng(0))
    assert observations.observations[0] == pytest.approx(5.0, abs=1.0)


def test_sample_is_reproducible_with_the_same_generator_state():
    model = _model()
    hidden_a, obs_a = model.sample(n_steps=30, rng=np.random.default_rng(3))
    hidden_b, obs_b = model.sample(n_steps=30, rng=np.random.default_rng(3))

    assert np.array_equal(hidden_a.states, hidden_b.states)
    assert np.array_equal(obs_a.observations, obs_b.observations)


def test_fit_updates_the_models_own_parameters():
    true_transition_matrix = np.array([[0.95, 0.05], [0.10, 0.90]])
    true_means = np.array([0.0, 0.0])
    true_stds = np.array([0.01, 0.05])
    generator = SyntheticGenerator(
        np.array([0.5, 0.5]), true_transition_matrix, true_means, true_stds, seed=0
    )
    dataset = generator.generate(n_steps=3000)

    model = HiddenMarkovModel(
        np.array([0.5, 0.5]),
        TransitionMatrix(np.array([[0.8, 0.2], [0.2, 0.8]])),
        [GaussianEmission(mean=0.0, std=0.015), GaussianEmission(mean=0.0, std=0.06)],
    )
    result = model.fit(dataset.observations, max_iterations=50, tolerance=1e-6)

    recovered_stds = sorted(e.std for e in model.emissions)
    assert recovered_stds[0] == pytest.approx(0.01, abs=0.005)
    assert recovered_stds[1] == pytest.approx(0.05, abs=0.02)
    # The model's own emissions must reflect what fit() returned in the TrainingResult.
    assert sorted(e.std for e in result.emissions) == pytest.approx(recovered_stds)
