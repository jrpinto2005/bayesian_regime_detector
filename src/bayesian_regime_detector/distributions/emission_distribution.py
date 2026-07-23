from abc import ABC, abstractmethod

import numpy as np


class EmissionDistribution(ABC):
    
    @abstractmethod
    def pdf(self, x: np.ndarray) -> np.ndarray:
        """Compute the probability density function for the given observations."""
        pass
    @abstractmethod
    def sample(self, rng: np.random.Generator, size: int) -> np.ndarray:
        """Sample from the emission distribution."""
        pass
    @abstractmethod
    def log_pdf(self, x: np.ndarray) -> np.ndarray:
        """Compute the log of the probability density function for the given observations."""
        pass
    @abstractmethod
    def fit(self, weights: np.ndarray, observations: np.ndarray) -> "EmissionDistribution":
        """Fit the emission distribution to data."""
        pass