import numpy as np

from bayesian_regime_detector.inference.posterior_table import PosteriorTable


def test_len_matches_number_of_time_steps():
    table = PosteriorTable(gamma=np.zeros((5, 2)))
    assert len(table) == 5
