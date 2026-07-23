import numpy as np

from bayesian_regime_detector.distributions.gaussian_emission import GaussianEmission
from bayesian_regime_detector.inference.training_result import TrainingResult
from bayesian_regime_detector.markov.transition_matrix import TransitionMatrix


def test_stores_all_final_estimates():
    result = TrainingResult(
        initial_distribution=np.array([0.5, 0.5]),
        transition_matrix=TransitionMatrix(np.array([[0.9, 0.1], [0.2, 0.8]])),
        emissions=[GaussianEmission(mean=0.0, std=1.0), GaussianEmission(mean=5.0, std=1.0)],
        log_likelihood_history=np.array([-10.0, -8.0, -7.5]),
        converged=True,
    )

    assert np.array_equal(result.initial_distribution, [0.5, 0.5])
    assert result.transition_matrix.n_states == 2
    assert len(result.emissions) == 2
    assert np.array_equal(result.log_likelihood_history, [-10.0, -8.0, -7.5])
    assert result.converged is True
