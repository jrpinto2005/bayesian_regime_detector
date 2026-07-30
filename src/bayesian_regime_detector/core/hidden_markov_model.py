import numpy as np

from bayesian_regime_detector.distributions.emission_distribution import EmissionDistribution
from bayesian_regime_detector.inference import forward_table
from bayesian_regime_detector.inference.backward_algorithm import BackwardAlgorithm
from bayesian_regime_detector.inference.baum_welch_trainer import BaumWelchTrainer
from bayesian_regime_detector.inference.decoded_path import DecodedPath
from bayesian_regime_detector.inference.forward_algorithm import ForwardAlgorithm
from bayesian_regime_detector.inference.posterior_decoder import PosteriorDecoder
from bayesian_regime_detector.inference.posterior_table import PosteriorTable
from bayesian_regime_detector.inference.training_result import TrainingResult
from bayesian_regime_detector.inference.viterbi_decoder import ViterbiDecoder
from bayesian_regime_detector.markov.transition_matrix import TransitionMatrix
from bayesian_regime_detector.synthetic.hidden_state_sequence import HiddenStateSequence
from bayesian_regime_detector.synthetic.observation_sequence import ObservationSequence
from bayesian_regime_detector.visualization import hidden_states, observations


class HiddenMarkovModel:
    def __init__(
        self,
        initial_distribution: np.ndarray,
        transition_matrix: TransitionMatrix,
        emissions: list[EmissionDistribution],
    ) -> None:
        self.initial_distribution = initial_distribution
        self.transition_matrix = transition_matrix
        self.emissions = emissions

    def score(self, observations) -> float:
        return ForwardAlgorithm(self.initial_distribution, self.transition_matrix, self.emissions).run(observations).log_likelihood
    
    def decode(self, observations) -> DecodedPath:
        return ViterbiDecoder(self.initial_distribution, self.transition_matrix, self.emissions).decode(observations)
    
    def posterior(self, observations) -> PosteriorTable:
        forward_table = ForwardAlgorithm(self.initial_distribution, self.transition_matrix, self.emissions).run(observations)
        backward_table = BackwardAlgorithm(self.transition_matrix, self.emissions).run(observations)  # sin initial_distribution
        return PosteriorDecoder().decode(forward_table, backward_table)  # sin observations
    
    def sample(self, n_steps, rng) -> tuple[HiddenStateSequence, ObservationSequence]:
        hidden_states = np.empty(n_steps, dtype=int)
        observations = np.empty(n_steps, dtype=float)
        hidden_states[0] = rng.choice(self.transition_matrix.n_states, p=self.initial_distribution)
        observations[0] = self.emissions[0].sample(rng, size=1)[0]
        for t in range(1, n_steps):
            hidden_states[t] = self.transition_matrix.next_state(rng, hidden_states[t - 1])
            observations[t] = self.emissions[hidden_states[t]].sample(rng, size=1)[0]

        return HiddenStateSequence(hidden_states, self.transition_matrix.n_states), ObservationSequence(observations)
    
    def fit(self, observations: ObservationSequence, max_iterations: int = 100, tolerance: float = 1e-4) -> TrainingResult:
        trainer = BaumWelchTrainer(max_iterations=max_iterations, tolerance=tolerance)
        result = trainer.fit(observations, self.initial_distribution, self.transition_matrix, self.emissions)
        self.initial_distribution = result.initial_distribution
        self.transition_matrix = result.transition_matrix
        self.emissions = result.emissions
        return result
    
    


        


