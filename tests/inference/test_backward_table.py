import numpy as np

from bayesian_regime_detector.inference.backward_table import BackwardTable


def test_len_matches_number_of_time_steps():
    table = BackwardTable(log_beta=np.zeros((5, 2)))
    assert len(table) == 5
