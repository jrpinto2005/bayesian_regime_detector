

import numpy as np

from bayesian_regime_detector.inference.decoded_path import DecodedPath
from bayesian_regime_detector.synthetic.observation_sequence import ObservationSequence


class ViterbiDecoder:
    def __init__(self, initial_distribution, transition_matrix, emissions) -> None:
        self.initial_distribution = initial_distribution
        self.transition_matrix = transition_matrix
        self.emissions = emissions
        n_states = self.transition_matrix.n_states
        if not (len(self.emissions) == n_states == len(self.initial_distribution)):
            raise ValueError(
                "The number of emissions, states in the transition matrix, and initial "
                "distribution must be the same."
            )


    def decode(self, observations: ObservationSequence) -> DecodedPath:
        n_steps = len(observations)
        log_delta = np.empty((n_steps, self.transition_matrix.n_states))
        psi = np.empty((n_steps, self.transition_matrix.n_states), dtype=int)
        for t in range(n_steps):
            for state in range(self.transition_matrix.n_states):
                log_emission = self.emissions[state].log_pdf(observations.observations[t])
                if t == 0:
                    log_delta[0, state] = np.log(self.initial_distribution[state]) + log_emission
                    psi[0, state] = -1  # No predecessor for the first time step
                else:
                    candidates = log_delta[t - 1] + np.log(
                        self.transition_matrix.matrix[:, state]
                    )
                    psi[t, state] = np.argmax(candidates)
                    log_delta[t, state] = log_emission + np.max(candidates)
        #Rebuild the most probable path
        states = np.empty(n_steps, dtype=int)
        states[-1] = np.argmax(log_delta[-1])
        for t in reversed(range(n_steps - 1)):
            states[t] = psi[t + 1, states[t + 1]]
        log_probability = np.max(log_delta[-1])
        return DecodedPath(states=states, log_probability=log_probability)