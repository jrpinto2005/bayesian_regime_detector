from dataclasses import dataclass
import numpy as np
from bayesian_regime_detector.synthetic.hidden_state_sequence import HiddenStateSequence


@dataclass(frozen=True)
class SyntheticDataset:
    
    hidden_states: HiddenStateSequence
    observations: np.ndarray
    initial_distribution: np.ndarray
    transition_matrix: np.ndarray
    means: np.ndarray
    stds: np.ndarray
    seed: int | None = None
    
    def __init__(self, hidden_states: HiddenStateSequence, observations: np.ndarray, initial_distribution: np.ndarray, transition_matrix: np.ndarray, means: np.ndarray, stds: np.ndarray, seed: int | None = None):
        self.hidden_states = hidden_states
        self.observations = observations
        self.initial_distribution = initial_distribution
        self.transition_matrix = transition_matrix
        self.means = means
        self.stds = stds
        self.seed = seed
    
    def _post_init__(self,hidden_states: HiddenStateSequence, observations: np.ndarray) -> None:
        if hidden_states.__len__() != observations.__len__():
            raise ValueError(f"Hidden states and observations must have the same length, got {hidden_states.__len__()} and {observations.__len__()}")
        
    