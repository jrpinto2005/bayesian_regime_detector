
import numpy as np


class PosteriorTable:
    def __init__(self, gamma: np.ndarray) -> None:
        self.gamma = gamma  # shape (T, n_states) -- probabilidades normales, no log-espacio

    def __len__(self) -> int:
        return self.gamma.shape[0]
