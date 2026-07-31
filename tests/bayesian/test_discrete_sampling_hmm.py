import numpy as np
import pymc as pm
import pytest

from bayesian_regime_detector.bayesian.discrete_sampling_hmm import build_discrete_hmm_model
from bayesian_regime_detector.synthetic.generator import SyntheticGenerator

TRUE_TRANSITION_MATRIX = np.array([[0.95, 0.05], [0.10, 0.90]])
TRUE_MEANS = np.array([0.0, 0.0])
TRUE_STDS = np.array([0.01, 0.05])


def _synthetic_observations(n_steps: int = 300, seed: int = 0) -> np.ndarray:
    generator = SyntheticGenerator(
        np.array([0.5, 0.5]), TRUE_TRANSITION_MATRIX, TRUE_MEANS, TRUE_STDS, seed=seed
    )
    return generator.generate(n_steps=n_steps).observations.observations


def test_model_builds_with_expected_variables():
    observations = _synthetic_observations()
    model = build_discrete_hmm_model(observations)

    assert isinstance(model, pm.Model)
    free_rv_names = {rv.name for rv in model.free_RVs}
    assert {"pi", "A", "mu", "sigma_low", "sigma_gap", "states"} <= free_rv_names


def test_sigma_ordering_is_enforced_by_construction():
    # sigma[1] = sigma_low + sigma_gap, and sigma_gap ~ HalfNormal is always >= 0 --
    # this must hold for ANY prior draw, not just after fitting to data.
    observations = _synthetic_observations()
    model = build_discrete_hmm_model(observations)

    with model:
        prior = pm.sample_prior_predictive(samples=200, random_seed=0)

    sigma = prior.prior["sigma"].to_numpy()
    assert np.all(sigma[..., 1] >= sigma[..., 0])


@pytest.mark.slow
def test_posterior_recovers_true_parameters_on_synthetic_data():
    # Short chains (this is a mechanical/statistical sanity check, not a converged,
    # publication-quality posterior) -- generous tolerances given both MCMC noise and the
    # short chain length.
    observations = _synthetic_observations(n_steps=300)
    model = build_discrete_hmm_model(observations)

    with model:
        idata = pm.sample(draws=300, tune=300, chains=2, random_seed=0, progressbar=False)

    posterior_sigma = idata.posterior["sigma"].mean(dim=("chain", "draw")).to_numpy()
    assert posterior_sigma[0] == pytest.approx(TRUE_STDS[0], abs=0.005)
    assert posterior_sigma[1] == pytest.approx(TRUE_STDS[1], abs=0.02)

    posterior_persistence = idata.posterior["A"].mean(dim=("chain", "draw")).to_numpy()
    assert np.diag(posterior_persistence) == pytest.approx(np.diag(TRUE_TRANSITION_MATRIX), abs=0.1)
