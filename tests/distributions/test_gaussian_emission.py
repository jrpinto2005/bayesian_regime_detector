import numpy as np
import pytest
from scipy.stats import norm

from bayesian_regime_detector.distributions.emission_distribution import EmissionDistribution
from bayesian_regime_detector.distributions.gaussian_emission import GaussianEmission


def test_is_an_emission_distribution():
    emission = GaussianEmission(mean=0.0, std=1.0)
    assert isinstance(emission, EmissionDistribution)


def test_pdf_matches_known_value_at_the_mean():
    emission = GaussianEmission(mean=0.0, std=1.0)
    assert emission.pdf(0.0) == pytest.approx(1 / np.sqrt(2 * np.pi))


def test_pdf_matches_scipy_reference_across_a_range():
    emission = GaussianEmission(mean=0.02, std=0.05)
    x = np.linspace(-0.2, 0.2, 50)
    assert np.allclose(emission.pdf(x), norm.pdf(x, loc=0.02, scale=0.05))


def test_pdf_integrates_to_one():
    emission = GaussianEmission(mean=0.0, std=1.0)
    x = np.linspace(-10, 10, 100_000)
    integral = np.trapezoid(emission.pdf(x), x)
    assert integral == pytest.approx(1.0, abs=1e-3)


def test_rejects_non_positive_std():
    with pytest.raises(ValueError):
        GaussianEmission(mean=0.0, std=0.0)
    with pytest.raises(ValueError):
        GaussianEmission(mean=0.0, std=-1.0)


def test_sample_mean_and_std_converge_to_true_parameters():
    emission = GaussianEmission(mean=0.03, std=0.02)
    rng = np.random.default_rng(0)
    samples = emission.sample(rng, size=50_000)
    assert samples.mean() == pytest.approx(0.03, abs=0.001)
    assert samples.std() == pytest.approx(0.02, rel=0.05)


def test_sample_is_reproducible_with_the_same_generator_state():
    emission = GaussianEmission(mean=0.0, std=1.0)
    samples_a = emission.sample(np.random.default_rng(42), size=100)
    samples_b = emission.sample(np.random.default_rng(42), size=100)
    assert np.array_equal(samples_a, samples_b)


def test_log_pdf_matches_scipy_reference_across_a_range():
    emission = GaussianEmission(mean=0.02, std=0.05)
    x = np.linspace(-0.2, 0.2, 50)
    assert np.allclose(emission.log_pdf(x), norm.logpdf(x, loc=0.02, scale=0.05))


def test_log_pdf_matches_log_of_pdf_for_moderate_values():
    emission = GaussianEmission(mean=0.0, std=1.0)
    x = np.linspace(-3, 3, 50)
    assert np.allclose(emission.log_pdf(x), np.log(emission.pdf(x)))


def test_log_pdf_remains_finite_far_in_the_tail():
    # This is the whole point of log_pdf: pdf() underflows to exactly 0.0 far in the tail,
    # making log(pdf(x)) useless (-inf). log_pdf() must stay finite there.
    emission = GaussianEmission(mean=0.0, std=1.0)
    assert emission.pdf(100.0) == 0.0
    assert np.isfinite(emission.log_pdf(100.0))
