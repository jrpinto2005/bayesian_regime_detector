from dataclasses import dataclass

import numpy as np

from bayesian_regime_detector.synthetic.hidden_state_sequence import HiddenStateSequence
from bayesian_regime_detector.synthetic.observation_sequence import ObservationSequence


@dataclass(frozen=True)
class SyntheticDataset:
    
    hidden_states: HiddenStateSequence
    observations: ObservationSequence
    initial_distribution: np.ndarray
    transition_matrix: np.ndarray
    means: np.ndarray
    stds: np.ndarray
    seed: int | None = None
    
    
    def __len__(self) -> int:
        return len(self.hidden_states)
    def __post_init__(self) -> None:
        if (self.hidden_states.__len__()) != (self.observations.__len__()):
            raise ValueError("Hidden states and observations must have the same length.")
    