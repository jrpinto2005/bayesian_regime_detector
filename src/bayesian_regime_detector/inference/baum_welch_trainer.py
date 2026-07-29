import numpy as np

from bayesian_regime_detector.distributions.emission_distribution import EmissionDistribution
from bayesian_regime_detector.inference.backward_algorithm import BackwardAlgorithm
from bayesian_regime_detector.inference.forward_algorithm import ForwardAlgorithm
from bayesian_regime_detector.inference.pairwise_posterior import PairwisePosterior
from bayesian_regime_detector.inference.posterior_decoder import PosteriorDecoder
from bayesian_regime_detector.inference.posterior_table import PosteriorTable
from bayesian_regime_detector.inference.training_result import TrainingResult
from bayesian_regime_detector.markov.transition_matrix import TransitionMatrix
from bayesian_regime_detector.synthetic.observation_sequence import ObservationSequence


class BaumWelchTrainer:
    def __init__(self, max_iterations: int = 100, tolerance: float = 1e-4) -> None:
        self.max_iterations = max_iterations
        self.tolerance = tolerance

    def fit(
        self,
        observations: ObservationSequence,
        initial_distribution: np.ndarray,
        transition_matrix: TransitionMatrix,
        emissions: list[EmissionDistribution],
    ) -> TrainingResult:
        n_states = transition_matrix.n_states
        converged = False
        posterior_decoder = PosteriorDecoder()
        log_likelihood_history = np.empty(self.max_iterations)
        transition_matrix_history: list[TransitionMatrix] = []
        emissions_history: list[list[EmissionDistribution]] = []
        for iteration in range(self.max_iterations):
            # E-step: Compute forward and backward tables
            forward_algorithm = ForwardAlgorithm(
                initial_distribution=initial_distribution,
                transition_matrix=transition_matrix,
                emissions=emissions,
            )
            backward_algorithm = BackwardAlgorithm(
                transition_matrix=transition_matrix,
                emissions=emissions)

            forward_table = forward_algorithm.run(observations)
            backward_table = backward_algorithm.run(observations)
            posterior_table: PosteriorTable = posterior_decoder.decode(
                forward_table=forward_table,
                backward_table=backward_table,
            )
            pairwise_posterior = PairwisePosterior(
                transition_matrix=transition_matrix,
                emissions=emissions
            )
            xi = pairwise_posterior.compute(
                forward_table=forward_table,
                backward_table=backward_table,
                observations=observations
            )
            log_likelihood_history[iteration] = forward_table.log_likelihood
            transition_matrix_history.append(transition_matrix)
            emissions_history.append(emissions)
            if iteration > 0:
                likelihood_delta = (
                    log_likelihood_history[iteration] - log_likelihood_history[iteration - 1]
                )
                if abs(likelihood_delta) < self.tolerance:
                    converged = True
                    break
            # M-step: update parameters

            initial_distribution = posterior_table.gamma[0]

            new_transition_matrix = np.empty((n_states, n_states))
            for i in range(n_states):
                for j in range(n_states):
                    new_transition_matrix[i, j] = (
                        xi[:, i, j].sum() / posterior_table.gamma[:-1, i].sum()
                    )
            transition_matrix = TransitionMatrix(new_transition_matrix)

            emissions = [
                emissions[state].fit(
                    weights=posterior_table.gamma[:, state],
                    observations=observations.observations,
                )
                for state in range(n_states)
            ]
        return TrainingResult(
            initial_distribution=initial_distribution,
            transition_matrix=transition_matrix,
            emissions=emissions,
            log_likelihood_history=log_likelihood_history[:iteration + 1],
            converged=converged,
            transition_matrix_history=transition_matrix_history,
            emissions_history=emissions_history
        )
            