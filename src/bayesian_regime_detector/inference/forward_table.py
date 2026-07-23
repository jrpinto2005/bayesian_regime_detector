import numpy as np

from bayesian_regime_detector.inference.log_space import log_sum_exp


class ForwardTable:
    def __init__(self, log_alpha: np.ndarray) -> None:
        self.log_alpha = log_alpha  # shape (T, n_states)

    def __len__(self) -> int:
        return self.log_alpha.shape[0]

    @property
    def log_likelihood(self) -> float:
        return log_sum_exp(self.log_alpha[-1])

    @property
    def filtered_probabilities(self) -> np.ndarray:
        row_log_sums = np.array([log_sum_exp(row) for row in self.log_alpha])
        return np.exp(self.log_alpha - row_log_sums[:, None])

    @property
    def cumulative_log_likelihood(self) -> np.ndarray:
        return np.array([log_sum_exp(t) for t in self.log_alpha])