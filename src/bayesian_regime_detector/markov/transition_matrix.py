
import numpy as np


class TransitionMatrix:
    
    def __init__(self, matrix: np.ndarray) -> None:
        if (matrix.shape[1]) != matrix.shape[0]:
            raise ValueError("Transition matrix must be square.")
        if not np.allclose(matrix.sum(axis=1), 1):
            raise ValueError("Each row of the transition matrix must sum to 1.")
        if np.any(matrix < 0):
            raise ValueError("Transition matrix cannot contain negative probabilities.")
        self.matrix = matrix
        self.n_states = matrix.shape[0]
        
    def persistence(self,state: int) -> float:
        if state < 0 or state >= self.n_states:
            raise ValueError(f"State must be between 0 and {self.n_states - 1}.")
        return self.matrix[state, state]
    def next_state(self,rng: np.random.Generator, current_state: int) -> int:
        if current_state < 0 or current_state >= self.n_states:
            raise ValueError(f"Current state must be between 0 and {self.n_states - 1}.")
        return rng.choice(self.n_states, p=self.matrix[current_state])