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
        n_states = self.transition_matrix.n_states
        if not (len(self.emissions) == n_states == len(self.initial_distribution)):
            raise ValueError(
                "The number of emissions, states in the transition matrix, and initial "
                "distribution must be the same."
            )
    
    def run(self, observations: ObservationSequence) -> ForwardTable:
        n_steps = len(observations)
        log_alpha = np.empty((n_steps, self.transition_matrix.n_states))
        for t in range(n_steps):
            for state in range(self.transition_matrix.n_states):
                log_emission = self.emissions[state].log_pdf(observations.observations[t])
                if t == 0:
                    log_alpha[0, state] = np.log(self.initial_distribution[state]) + log_emission
                else:
                    log_transition_terms = log_alpha[t - 1] + np.log(
                        self.transition_matrix.matrix[:, state]
                    )
                    log_alpha[t, state] = log_emission + log_sum_exp(log_transition_terms)

        return ForwardTable(log_alpha=log_alpha)
        
        