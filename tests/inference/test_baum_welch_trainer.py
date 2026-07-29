import numpy as np
import pytest

from bayesian_regime_detector.distributions.gaussian_emission import GaussianEmission
from bayesian_regime_detector.inference.baum_welch_trainer import BaumWelchTrainer
from bayesian_regime_detector.markov.transition_matrix import TransitionMatrix
from bayesian_regime_detector.synthetic.generator import SyntheticGenerator

TRUE_TRANSITION_MATRIX = np.array([[0.95, 0.05], [0.10, 0.90]])
TRUE_MEANS = np.array([0.0, 0.0])
TRUE_STDS = np.array([0.01, 0.05])

INITIAL_GUESS_PI = np.array([0.5, 0.5])
INITIAL_GUESS_A = TransitionMatrix(np.array([[0.8, 0.2], [0.2, 0.8]]))
INITIAL_GUESS_EMISSIONS = [
    GaussianEmission(mean=0.0, std=0.015),
    GaussianEmission(mean=0.0, std=0.06),
]


def _synthetic_observations(n_steps: int = 3000, seed: int = 0):
    generator = SyntheticGenerator(
        np.array([0.5, 0.5]), TRUE_TRANSITION_MATRIX, TRUE_MEANS, TRUE_STDS, seed=seed
    )
    return generator.generate(n_steps=n_steps).observations


def test_log_likelihood_never_decreases():
    observations = _synthetic_observations()
    trainer = BaumWelchTrainer(max_iterations=50, tolerance=1e-6)
    result = trainer.fit(observations, INITIAL_GUESS_PI, INITIAL_GUESS_A, INITIAL_GUESS_EMISSIONS)

    diffs = np.diff(result.log_likelihood_history)
    assert np.all(diffs >= -1e-6)


def test_recovered_emission_parameters_approximate_true_values():
    observations = _synthetic_observations()
    trainer = BaumWelchTrainer(max_iterations=50, tolerance=1e-6)
    result = trainer.fit(observations, INITIAL_GUESS_PI, INITIAL_GUESS_A, INITIAL_GUESS_EMISSIONS)

    # Sorted to be robust to label-switching (which state index ends up meaning what).
    recovered_stds = sorted(e.std for e in result.emissions)
    assert recovered_stds[0] == pytest.approx(0.01, abs=0.005)
    assert recovered_stds[1] == pytest.approx(0.05, abs=0.02)


def test_recovered_transition_matrix_approximates_true_persistence():
    observations = _synthetic_observations()
    trainer = BaumWelchTrainer(max_iterations=50, tolerance=1e-6)
    result = trainer.fit(observations, INITIAL_GUESS_PI, INITIAL_GUESS_A, INITIAL_GUESS_EMISSIONS)

    recovered_diagonal = sorted(np.diag(result.transition_matrix.matrix))
    assert recovered_diagonal[0] == pytest.approx(0.90, abs=0.05)
    assert recovered_diagonal[1] == pytest.approx(0.95, abs=0.05)


def test_respects_max_iterations_when_convergence_is_not_reached():
    observations = _synthetic_observations()
    trainer = BaumWelchTrainer(max_iterations=3, tolerance=0.0)
    result = trainer.fit(observations, INITIAL_GUESS_PI, INITIAL_GUESS_A, INITIAL_GUESS_EMISSIONS)

    assert len(result.log_likelihood_history) <= 3


def test_converged_flag_set_when_tolerance_is_easily_met():
    observations = _synthetic_observations()
    trainer = BaumWelchTrainer(max_iterations=50, tolerance=10.0)
    result = trainer.fit(observations, INITIAL_GUESS_PI, INITIAL_GUESS_A, INITIAL_GUESS_EMISSIONS)

    assert result.converged is True
    assert len(result.log_likelihood_history) < 50


def test_result_initial_distribution_sums_to_one():
    observations = _synthetic_observations()
    trainer = BaumWelchTrainer(max_iterations=50, tolerance=1e-6)
    result = trainer.fit(observations, INITIAL_GUESS_PI, INITIAL_GUESS_A, INITIAL_GUESS_EMISSIONS)

    assert result.initial_distribution.sum() == pytest.approx(1.0)


def test_transition_matrix_history_length_matches_log_likelihood_history():
    observations = _synthetic_observations()
    trainer = BaumWelchTrainer(max_iterations=50, tolerance=1e-6)
    result = trainer.fit(observations, INITIAL_GUESS_PI, INITIAL_GUESS_A, INITIAL_GUESS_EMISSIONS)

    assert len(result.transition_matrix_history) == len(result.log_likelihood_history)


def test_emissions_history_length_matches_log_likelihood_history():
    observations = _synthetic_observations()
    trainer = BaumWelchTrainer(max_iterations=50, tolerance=1e-6)
    result = trainer.fit(observations, INITIAL_GUESS_PI, INITIAL_GUESS_A, INITIAL_GUESS_EMISSIONS)

    assert len(result.emissions_history) == len(result.log_likelihood_history)


def test_transition_matrix_history_starts_with_the_initial_guess():
    observations = _synthetic_observations()
    trainer = BaumWelchTrainer(max_iterations=50, tolerance=1e-6)
    result = trainer.fit(observations, INITIAL_GUESS_PI, INITIAL_GUESS_A, INITIAL_GUESS_EMISSIONS)

    assert np.array_equal(result.transition_matrix_history[0].matrix, INITIAL_GUESS_A.matrix)


def test_emissions_history_starts_with_the_initial_guess():
    observations = _synthetic_observations()
    trainer = BaumWelchTrainer(max_iterations=50, tolerance=1e-6)
    result = trainer.fit(observations, INITIAL_GUESS_PI, INITIAL_GUESS_A, INITIAL_GUESS_EMISSIONS)

    first_stds = sorted(e.std for e in result.emissions_history[0])
    expected_stds = sorted(e.std for e in INITIAL_GUESS_EMISSIONS)
    assert first_stds == pytest.approx(expected_stds)
