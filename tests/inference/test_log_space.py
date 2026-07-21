import numpy as np
import pytest

from bayesian_regime_detector.inference.log_space import log_sum_exp


def test_matches_naive_computation_for_moderate_values():
    log_values = np.array([-1.0, -2.0, -0.5])
    naive = np.log(np.sum(np.exp(log_values)))
    assert log_sum_exp(log_values) == pytest.approx(naive)


def test_handles_large_values_without_overflow():
    log_values = np.array([1000.0, 1001.0])
    # Naive np.log(np.sum(np.exp(log_values))) overflows to inf; the stable version must not.
    result = log_sum_exp(log_values)
    assert np.isfinite(result)
    assert result == pytest.approx(1001.0 + np.log1p(np.exp(-1.0)))


def test_handles_very_negative_values_without_losing_precision():
    log_values = np.array([-1000.0, -1001.0])
    # Naive np.exp(log_values) underflows both terms to 0.0, giving log(0) = -inf: wrong.
    result = log_sum_exp(log_values)
    assert np.isfinite(result)
    assert result == pytest.approx(-1000.0 + np.log1p(np.exp(-1.0)))


def test_returns_negative_infinity_when_all_inputs_are_negative_infinity():
    log_values = np.array([-np.inf, -np.inf])
    assert log_sum_exp(log_values) == -np.inf


def test_single_value_returns_itself():
    assert log_sum_exp(np.array([-3.5])) == pytest.approx(-3.5)
