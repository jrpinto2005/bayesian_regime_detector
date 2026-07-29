
import numpy as np

from bayesian_regime_detector.distributions.emission_distribution import EmissionDistribution
from bayesian_regime_detector.markov.transition_matrix import TransitionMatrix


class TrainingResult:
    def __init__(
        self,
        initial_distribution: np.ndarray,
        transition_matrix: TransitionMatrix,
        emissions: list[EmissionDistribution],
        log_likelihood_history: np.ndarray,
        converged: bool,
    ) -> None:
        self.initial_distribution = initial_distribution
        self.transition_matrix = transition_matrix
        self.emissions = emissions
        self.log_likelihood_history = log_likelihood_history
        self.converged = converged
