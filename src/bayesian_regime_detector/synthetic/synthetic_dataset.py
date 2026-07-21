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
    
    
    def _post_init__(self,hidden_states: HiddenStateSequence, observations: np.ndarray) -> None:
        if hidden_states.__len__() != observations.__len__():
            raise ValueError(f"Hidden states and observations must have the same length, got {hidden_states.__len__()} and {observations.__len__()}")
        
    