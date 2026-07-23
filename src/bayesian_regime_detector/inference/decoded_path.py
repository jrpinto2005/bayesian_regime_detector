import numpy as np


class DecodedPath:
    def __init__(self, states: np.ndarray, log_probability: float) -> None:
        self.states = states  # shape (T,) -- la secuencia de regimenes mas probable
        self.log_probability = log_probability

    def __len__(self) -> int:
        return len(self.states)
