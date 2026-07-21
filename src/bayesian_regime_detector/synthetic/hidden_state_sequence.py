from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class HiddenStateSequence:
    """The true latent regime path of a synthetic dataset.

    Real financial data never reveals this — it exists only because the data is synthetic (see
    docs/05_DECISION_LOG.md, D-002). It must be treated as read-only ground truth.
    """

    states: np.ndarray
    n_states: int

    def __post_init__(self) -> None:
        self.states.setflags(write=False)

    def __len__(self) -> int:
        return len(self.states)

    def time_in_state(self, state: int) -> int:
        return int(np.sum(self.states == state))
