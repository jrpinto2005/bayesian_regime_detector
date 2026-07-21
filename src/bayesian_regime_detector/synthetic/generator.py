import numpy as np

from bayesian_regime_detector.synthetic.hidden_state_sequence import HiddenStateSequence
from bayesian_regime_detector.synthetic.observation_sequence import ObservationSequence
from bayesian_regime_detector.synthetic.synthetic_dataset import SyntheticDataset


class SyntheticGenerator:
    """Generates artificial regime-switching data with a known ground truth.

    Exists so that every future inference algorithm (Forward, Viterbi, Baum-Welch, ...) can be
    validated against a hidden state sequence that would normally be unobservable
    (see docs/02_PROJECT_CONTEXT.md, "Why Synthetic Data Comes First").
    """

    def __init__(
        self,
        initial_distribution: np.ndarray,
        transition_matrix: np.ndarray,
        means: np.ndarray,
        stds: np.ndarray,
        seed: int | None = None,
        
    ) -> None:
        self._validate_initial_distribution(initial_distribution)
        self._validate_transition_matrix(transition_matrix, len(initial_distribution))
        self._validate_emission_parameters(means,stds, len(initial_distribution))
        self.means = means
        self.stds = stds
        self.initial_distribution = initial_distribution
        self.transition_matrix = transition_matrix
        self.n_states = len(initial_distribution)
        self._rng = np.random.default_rng(seed)
        self.seed = seed

    @staticmethod
    def _validate_initial_distribution(pi: np.ndarray) -> None:
        if not np.isclose(pi.sum(), 1.0):
            raise ValueError(f"Initial distribution must sum to 1, got {pi.sum()}")
        if np.any(pi < 0):
            raise ValueError("Initial distribution cannot contain negative probabilities")

    @staticmethod
    def _validate_transition_matrix(transition_matrix: np.ndarray, n_states: int) -> None:
        if transition_matrix.shape != (n_states, n_states):
            raise ValueError(
                f"Transition matrix must be {n_states}x{n_states} to match the initial "
                f"distribution, got shape {transition_matrix.shape}"
            )
        row_sums = transition_matrix.sum(axis=1)
        if not np.allclose(row_sums, 1.0):
            raise ValueError(f"Each row of the transition matrix must sum to 1, got {row_sums}")
        if np.any(transition_matrix < 0):
            raise ValueError("Transition matrix cannot contain negative probabilities")
    
    @staticmethod
    def _validate_emission_parameters(means, stds, n_states ):
        if len(means) != n_states:
            raise ValueError("Means are not the same size as n_states")
        if len(stds) != n_states:
            raise ValueError("Stds are not the same size as n_states")
        if np.any(stds<=0):
            raise ValueError("One or more Stds is <= 0")

    def generate_hidden_states(self, n_steps: int) -> HiddenStateSequence:
        states = np.empty(n_steps, dtype=int)
        states[0] = self._rng.choice(self.n_states, p=self.initial_distribution)
        for t in range(1, n_steps):
            states[t] = self._rng.choice(self.n_states, p=self.transition_matrix[states[t - 1]])
        return HiddenStateSequence(states=states, n_states=self.n_states)

    def generate_observations(self, hidden_states: HiddenStateSequence) -> ObservationSequence:
        observations = np.empty_like(hidden_states.states, dtype=float)
        for t in range(len(hidden_states.states)):
            regime = hidden_states.states[t]
            observations[t] = self._rng.normal(loc=self.means[regime], scale=self.stds[regime])
        return ObservationSequence(observations=observations)
    
    def generate(self, n_steps: int) -> SyntheticDataset:
        hidden_states = self.generate_hidden_states(n_steps)
        observations = self.generate_observations(hidden_states)
        return SyntheticDataset(
            hidden_states=hidden_states,
            observations=observations,
            initial_distribution=self.initial_distribution,
            transition_matrix=self.transition_matrix,
            means=self.means,
            stds=self.stds,
            seed=self.seed,
        )