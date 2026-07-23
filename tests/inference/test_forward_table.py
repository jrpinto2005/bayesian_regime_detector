import numpy as np
import pytest

from bayesian_regime_detector.inference.forward_table import ForwardTable
from bayesian_regime_detector.inference.log_space import log_sum_exp

LOG_ALPHA = np.log(
    np.array(
        [
            [0.3, 0.1],
            [0.05, 0.2],
            [0.02, 0.4],
        ]
    )
)


def test_len_matches_number_of_time_steps():
    table = ForwardTable(log_alpha=LOG_ALPHA)
    assert len(table) == 3


def test_log_likelihood_matches_log_sum_exp_of_final_row():
    table = ForwardTable(log_alpha=LOG_ALPHA)
    assert table.log_likelihood == pytest.approx(log_sum_exp(LOG_ALPHA[-1]))


def test_filtered_probabilities_sum_to_one_at_each_time_step():
    table = ForwardTable(log_alpha=LOG_ALPHA)
    assert np.allclose(table.filtered_probabilities.sum(axis=1), 1.0)


def test_filtered_probabilities_match_manual_normalization():
    table = ForwardTable(log_alpha=LOG_ALPHA)
    alpha = np.exp(LOG_ALPHA)
    expected = alpha / alpha.sum(axis=1, keepdims=True)
    assert np.allclose(table.filtered_probabilities, expected)


def test_cumulative_log_likelihood_matches_log_likelihood_at_final_step():
    table = ForwardTable(log_alpha=LOG_ALPHA)
    assert table.cumulative_log_likelihood[-1] == pytest.approx(table.log_likelihood)


def test_cumulative_log_likelihood_matches_direct_computation_at_every_step():
    table = ForwardTable(log_alpha=LOG_ALPHA)
    expected = np.array([log_sum_exp(row) for row in LOG_ALPHA])
    assert np.allclose(table.cumulative_log_likelihood, expected)
