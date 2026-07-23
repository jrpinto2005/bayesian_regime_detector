import numpy as np

from bayesian_regime_detector.distributions.emission_distribution import EmissionDistribution
from bayesian_regime_detector.inference.forward_table import ForwardTable
from bayesian_regime_detector.inference.log_space import log_sum_exp
from bayesian_regime_detector.markov.transition_matrix import TransitionMatrix
from bayesian_regime_detector.synthetic.observation_sequence import ObservationSequence


class ForwardAlgorithm:
    def __init__(
        self,
        initial_distribution: np.ndarray,
        transition_matrix: TransitionMatrix,
        emissions: list[EmissionDistribution],
    ) -> None:
        self.initial_distribution = initial_distribution
        self.transition_matrix = transition_matrix
        self.emissions = emissions
        if not (len(self.emissions) == self.transition_matrix.n_states == len(self.initial_distribution)):
            raise ValueError("The number of emissions, states in the transition matrix, and initial distribution must be the same.")
    
    def run(self, observations: ObservationSequence) -> ForwardTable:
        T = len(observations)
        log_alpha = np.empty((T, self.transition_matrix.n_states))
        for t in range(T):
            for state in range(self.transition_matrix.n_states):
                if t == 0:
                    log_alpha[0, state] = np.log(self.initial_distribution[state]) + self.emissions[state].log_pdf(observations,observations[t])
                else:
                    log_alpha[t, state] = self.emissions[state].log_pdf(observations,observations[t]) + log_sum_exp(
                        log_alpha[t - 1] + np.log(self.transition_matrix.matrix[:, state])
                    )
            
        return ForwardTable(log_alpha=log_alpha)
        
        