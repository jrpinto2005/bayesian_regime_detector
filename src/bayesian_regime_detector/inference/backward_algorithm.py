import numpy as np

from bayesian_regime_detector.distributions.emission_distribution import EmissionDistribution
from bayesian_regime_detector.inference.backward_table import BackwardTable
from bayesian_regime_detector.inference.log_space import log_sum_exp
from bayesian_regime_detector.markov.transition_matrix import TransitionMatrix
from bayesian_regime_detector.synthetic.observation_sequence import ObservationSequence


class BackwardAlgorithm:
    def __init__(
        self,
        transition_matrix: TransitionMatrix,
        emissions: list[EmissionDistribution],
    ) -> None:
        self.transition_matrix = transition_matrix
        self.emissions = emissions
        n_states = self.transition_matrix.n_states
        if not (len(self.emissions) == n_states):
            raise ValueError(
                "The number of emissions and states in the transition matrix must be the same."
            )
    
    def run(self, observations: ObservationSequence) -> BackwardTable:
        n_steps = len(observations)
        log_beta = np.empty((n_steps, self.transition_matrix.n_states))
        for t in reversed(range(n_steps)):
            for state in range(self.transition_matrix.n_states):
                if t == n_steps -1:
                    log_beta[t,state] = 0.0
                else:
                    log_emission_vector = np.array(
                        [
                            self.emissions[j].log_pdf(observations.observations[t + 1])
                            for j in range(self.transition_matrix.n_states)
                        ]
                    )
                    log_transition_terms = (
                        log_beta[t + 1]
                        + np.log(self.transition_matrix.matrix[state, :])
                        + log_emission_vector
                    )
                    log_beta[t, state] = log_sum_exp(log_transition_terms)
        return BackwardTable(log_beta)