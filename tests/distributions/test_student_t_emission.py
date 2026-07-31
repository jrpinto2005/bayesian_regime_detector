import numpy as np
import pytest
from scipy.stats import t as scipy_t

from bayesian_regime_detector.distributions.emission_distribution import EmissionDistribution
from bayesian_regime_detector.distributions.student_t_emission import StudentTEmission


def test_is_an_emission_distribution():
    emission = StudentTEmission(df=5.0, loc=0.0, scale=1.0)
    assert isinstance(emission, EmissionDistribution)


def test_pdf_matches_scipy_reference_across_a_range():
    emission = StudentTEmission(df=5.0, loc=0.02, scale=0.05)
    x = np.linspace(-0.2, 0.2, 50)
    assert np.allclose(emission.pdf(x), scipy_t.pdf(x, df=5.0, loc=0.02, scale=0.05))


def test_pdf_integrates_to_one():
    emission = StudentTEmission(df=5.0, loc=0.0, scale=1.0)
    x = np.linspace(-50, 50, 200_000)
    integral = np.trapezoid(emission.pdf(x), x)
    assert integral == pytest.approx(1.0, abs=1e-3)


def test_rejects_non_positive_df():
    with pytest.raises(ValueError):
        StudentTEmission(df=0.0, loc=0.0, scale=1.0)
    with pytest.raises(ValueError):
        StudentTEmission(df=-3.0, loc=0.0, scale=1.0)


def test_rejects_non_positive_scale():
    with pytest.raises(ValueError):
        StudentTEmission(df=5.0, loc=0.0, scale=0.0)
    with pytest.raises(ValueError):
        StudentTEmission(df=5.0, loc=0.0, scale=-1.0)


def test_log_pdf_matches_scipy_reference_across_a_range():
    emission = StudentTEmission(df=5.0, loc=0.02, scale=0.05)
    x = np.linspace(-0.2, 0.2, 50)
    assert np.allclose(emission.log_pdf(x), scipy_t.logpdf(x, df=5.0, loc=0.02, scale=0.05))


def test_log_pdf_remains_finite_far_in_the_tail():
    # Student-t's tails decay polynomially, not exponentially like the Gaussian's -- pdf()
    # doesn't underflow to exactly 0.0 until x is astronomically large (~1e75 for df=5),
    # not merely "far" the way 100.0 was enough for GaussianEmission. This is precisely the
    # heavy-tail property that motivated using Student-t in the first place.
    emission = StudentTEmission(df=5.0, loc=0.0, scale=1.0)
    assert emission.pdf(1e75) == 0.0
    assert np.isfinite(emission.log_pdf(1e75))


def test_sample_is_reproducible_with_the_same_generator_state():
    emission = StudentTEmission(df=5.0, loc=0.0, scale=1.0)
    samples_a = emission.sample(np.random.default_rng(42), size=100)
    samples_b = emission.sample(np.random.default_rng(42), size=100)
    assert np.array_equal(samples_a, samples_b)


def test_sample_loc_and_scale_converge_to_true_parameters():
    # df > 4 so the theoretical variance is finite and well-behaved for this check.
    emission = StudentTEmission(df=8.0, loc=0.03, scale=0.02)
    rng = np.random.default_rng(0)
    samples = emission.sample(rng, size=50_000)
    assert samples.mean() == pytest.approx(0.03, abs=0.002)


def test_fit_returns_a_student_t_emission():
    emission = StudentTEmission(df=5.0, loc=0.0, scale=1.0)
    fitted = emission.fit(np.array([1.0, 1.0, 1.0]), np.array([-1.0, 0.0, 1.0]))
    assert isinstance(fitted, StudentTEmission)


def test_fit_recovers_true_parameters_with_uniform_weights():
    rng = np.random.default_rng(0)
    true_emission = StudentTEmission(df=6.0, loc=0.03, scale=0.02)
    samples = true_emission.sample(rng, size=20_000)
    weights = np.ones(20_000)

    fitted = StudentTEmission(df=10.0, loc=0.0, scale=0.05).fit(weights, samples)

    assert fitted.loc == pytest.approx(0.03, abs=0.003)
    assert fitted.scale == pytest.approx(0.02, rel=0.15)
    assert fitted.df == pytest.approx(6.0, rel=0.5)


def test_fit_weights_observations_proportionally():
    # Zero-weighting one observation should exclude it entirely from the fit -- fitted loc
    # should land near the remaining (symmetric) observations, not be pulled toward the
    # excluded outlier.
    emission = StudentTEmission(df=5.0, loc=0.0, scale=1.0)
    observations = np.array([-1.0, 1.0, 100.0])
    weights = np.array([1.0, 1.0, 0.0])

    fitted = emission.fit(weights, observations)

    assert fitted.loc == pytest.approx(0.0, abs=0.1)
