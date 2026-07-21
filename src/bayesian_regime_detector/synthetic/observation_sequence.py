from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ObservationSequence:
    """ Observations, ussually derived from synthetic states
    """

    observations: np.ndarray

    def __post_init__(self) -> None:
        self.observations.setflags(write=False)

    def __len__(self) -> int:
        return len(self.observations)
