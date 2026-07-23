

import numpy as np

from bayesian_regime_detector.distributions.emission_distribution import EmissionDistribution
from bayesian_regime_detector.inference.backward_table import BackwardTable
from bayesian_regime_detector.inference.forward_table import ForwardTable
from bayesian_regime_detector.markov.transition_matrix import TransitionMatrix
from bayesian_regime_detector.synthetic.observation_sequence import ObservationSequence


class PairwisePosterior:
    def __init__(
        self, transition_matrix: TransitionMatrix, emissions: list[EmissionDistribution]
    ) -> None:
        self.transition_matrix = transition_matrix
        self.emissions = emissions
        n_states = self.transition_matrix.n_states
        if not (len(self.emissions) == n_states):
            raise ValueError(
                "The number of emissions and states in the transition matrix must be the same."
            )
    
    def compute(
    self,
    forward_table: ForwardTable,
    backward_table: BackwardTable,
    observations: ObservationSequence,
) -> np.ndarray:
        n_steps = len(observations)
        n_states = self.transition_matrix.n_states
        log_xi = np.empty((n_steps - 1, n_states, n_states))
        for t in range(n_steps - 1):
            for i in range(n_states):
                for j in range(n_states):
                    log_xi[t, i, j] = (
                        forward_table.log_alpha[t, i]
                        + np.log(self.transition_matrix.matrix[i, j])
                        + self.emissions[j].log_pdf(observations.observations[t + 1])
                        + backward_table.log_beta[t + 1, j]
                        -forward_table.log_likelihood
                    )
        return np.exp(log_xi)