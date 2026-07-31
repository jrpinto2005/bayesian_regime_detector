import numpy as np
import scipy

from bayesian_regime_detector.distributions.emission_distribution import EmissionDistribution


class StudentTEmission(EmissionDistribution):
    def __init__(self, df: float, loc: float, scale: float) -> None:
        if df <= 0:
            raise ValueError("Degrees of freedom must be positive.")
        if scale <= 0:
            raise ValueError("Scale must be positive.")
        self.df = df
        self.loc = loc
        self.scale = scale
        
    def fit(self, weights: np.ndarray, observations: np.ndarray) -> "StudentTEmission":
        def negative_weighted_log_likelihood(params: np.ndarray) -> float:
            df, loc, scale = params
            if df <= 0 or scale <= 0:
                return np.inf
            log_pdf = scipy.stats.t.logpdf(observations, df=df, loc=loc, scale=scale)
            return -np.sum(weights * log_pdf)

        initial_guess = np.array([self.df, self.loc, self.scale])
        result = scipy.optimize.minimize(
            negative_weighted_log_likelihood,
            initial_guess,
            method="Nelder-Mead",
        )
        fitted_df, fitted_loc, fitted_scale = result.x
        return StudentTEmission(df=fitted_df, loc=fitted_loc, scale=fitted_scale)

    def pdf(self, x: np.ndarray) -> np.ndarray:
        return scipy.stats.t.pdf(x, df=self.df, loc=self.loc, scale=self.scale)
    
    def log_pdf(self, x: np.ndarray) -> np.ndarray:
        return scipy.stats.t.logpdf(x, df=self.df, loc=self.loc, scale=self.scale)
    
    def sample(self, rng: np.random.Generator, size: int) -> np.ndarray:
        return rng.standard_t(df=self.df, size=size) * self.scale + self.loc
    