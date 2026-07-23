import numpy as np


class BackwardTable:
    def __init__(self, log_beta: np.ndarray) -> None:
        self.log_beta = log_beta  # shape (T, n_states)

    def __len__(self) -> int:
        return self.log_beta.shape[0]