import numpy as np
import pytest
from hmmlearn.hmm import GaussianHMM

from bayesian_regime_detector.core.hidden_markov_model import HiddenMarkovModel
from bayesian_regime_detector.distributions.gaussian_emission import GaussianEmission
from bayesian_regime_detector.markov.transition_matrix import TransitionMatrix
from bayesian_regime_detector.synthetic.generator import SyntheticGenerator

# Phase 10 (D-018): validates our from-scratch implementation against hmmlearn, a mature,
# widely-used reference. Both are given the exact same (deliberately imperfect) initial
# guess, fit on the exact same synthetic data, and compared on every axis the roadmap asks
# for: likelihood, decoded states, posterior probabilities, recovered parameters, and
# performance (see examples/compare_hmmlearn_performance.py for the timing report).

TRUE_TRANSITION_MATRIX = np.array([[0.95, 0.05], [0.10, 0.90]])
TRUE_MEANS = np.array([0.0, 0.0])
TRUE_STDS = np.array([0.01, 0.05])

INITIAL_GUESS_PI = np.array([0.5, 0.5])
INITIAL_GUESS_TRANSITION_MATRIX = np.array([[0.8, 0.2], [0.2, 0.8]])
INITIAL_GUESS_STDS = np.array([0.015, 0.06])


def _synthetic_dataset(n_steps: int = 3000, seed: int = 0):
    generator = SyntheticGenerator(
        np.array([0.5, 0.5]), TRUE_TRANSITION_MATRIX, TRUE_MEANS, TRUE_STDS, seed=seed
    )
    return generator.generate(n_steps=n_steps)


@pytest.fixture(scope="module")
def fitted_pair():
    # Fits both implementations once and shares the result -- fitting hmmlearn is fast, but
    # our pure-Python implementation is not (see the timing example), so this keeps the
    # suite reasonably fast despite the deliberately large (3000-step) dataset.
    dataset = _synthetic_dataset()
    observations_2d = dataset.observations.observations.reshape(-1, 1)

    reference_model = GaussianHMM(
        n_components=2, covariance_type="diag", n_iter=50, tol=1e-6, init_params="", random_state=0
    )
    reference_model.startprob_ = INITIAL_GUESS_PI.copy()
    reference_model.transmat_ = INITIAL_GUESS_TRANSITION_MATRIX.copy()
    reference_model.means_ = TRUE_MEANS.reshape(-1, 1).copy()
    reference_model.covars_ = (INITIAL_GUESS_STDS**2).reshape(-1, 1)
    reference_model.fit(observations_2d)

    our_model = HiddenMarkovModel(
        initial_distribution=INITIAL_GUESS_PI.copy(),
        transition_matrix=TransitionMatrix(INITIAL_GUESS_TRANSITION_MATRIX.copy()),
        emissions=[GaussianEmission(mean=0.0, std=s) for s in INITIAL_GUESS_STDS],
    )
    our_model.fit(dataset.observations, max_iterations=50, tolerance=1e-6)

    return dataset, our_model, reference_model


def test_recovered_stds_agree_with_hmmlearn(fitted_pair):
    _, our_model, reference_model = fitted_pair
    our_stds = sorted(e.std for e in our_model.emissions)
    reference_stds = sorted(np.sqrt(reference_model.covars_.ravel()))
    assert our_stds == pytest.approx(reference_stds, rel=0.15)


def test_recovered_persistence_agrees_with_hmmlearn(fitted_pair):
    _, our_model, reference_model = fitted_pair
    our_persistence = sorted(np.diag(our_model.transition_matrix.matrix))
    reference_persistence = sorted(np.diag(reference_model.transmat_))
    assert our_persistence == pytest.approx(reference_persistence, abs=0.03)


def test_log_likelihood_agrees_with_hmmlearn(fitted_pair):
    dataset, our_model, reference_model = fitted_pair
    observations_2d = dataset.observations.observations.reshape(-1, 1)

    our_score = our_model.score(dataset.observations)
    reference_score = reference_model.score(observations_2d)

    # Relative, not absolute: both scores are large (thousands), and independent local-optima
    # convergence means they won't match to many decimal places -- see D-018.
    assert our_score == pytest.approx(reference_score, rel=0.01)


def test_decoded_states_mostly_agree_with_hmmlearn(fitted_pair):
    dataset, our_model, reference_model = fitted_pair
    observations_2d = dataset.observations.observations.reshape(-1, 1)

    our_decoded = our_model.decode(dataset.observations).states
    _, reference_decoded = reference_model.decode(observations_2d)

    agreement = np.mean(our_decoded == reference_decoded)
    assert agreement > 0.95


def test_posterior_probabilities_mostly_agree_with_hmmlearn(fitted_pair):
    dataset, our_model, reference_model = fitted_pair
    observations_2d = dataset.observations.observations.reshape(-1, 1)

    our_gamma = our_model.posterior(dataset.observations).gamma
    reference_gamma = reference_model.predict_proba(observations_2d)

    assert np.median(np.abs(our_gamma - reference_gamma)) < 0.01
