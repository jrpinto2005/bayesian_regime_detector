import numpy as np


def log_sum_exp(log_values: np.ndarray) -> float:
    """Compute the log-sum-exp of an array of log-values in a numerically stable way."""
    if log_values.size == 0:
        return -np.inf
    if np.all(log_values == -np.inf):
        return -np.inf
    max_log_value = np.max(log_values)
    return max_log_value + np.log(np.sum(np.exp(log_values - max_log_value)))