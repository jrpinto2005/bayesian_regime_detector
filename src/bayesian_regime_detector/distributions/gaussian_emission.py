import numpy as np
import scipy

from bayesian_regime_detector.distributions.emission_distribution import EmissionDistribution


class GaussianEmission(EmissionDistribution):
    def __init__(self, mean: float, std: float) -> None:
        
        if std <= 0:
            raise ValueError("Standard deviation must be positive.")
        self.mean = mean
        self.std = std
        
    def pdf(self, x: np.ndarray) -> np.ndarray:
        return scipy.stats.norm.pdf(x, loc=self.mean, scale=self.std)

    def sample(self, rng: np.random.Generator, size: int) -> np.ndarray:
        return rng.normal(loc=self.mean, scale=self.std, size=size)
    
    def log_pdf(self, x: np.ndarray) -> np.ndarray:
        return scipy.stats.norm.logpdf(x, loc=self.mean, scale=self.std)
    
    def fit(self, weights: np.ndarray, observations: np.ndarray) -> "GaussianEmission":
        mean = np.sum(weights * observations) / weights.sum()
        variance = np.sum(weights * (observations - mean) ** 2) / weights.sum()
        return GaussianEmission(mean=mean, std=np.sqrt(variance))
