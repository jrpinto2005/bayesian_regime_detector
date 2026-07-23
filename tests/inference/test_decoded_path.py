import numpy as np

from bayesian_regime_detector.inference.decoded_path import DecodedPath


def test_len_matches_number_of_states():
    path = DecodedPath(states=np.array([0, 1, 1, 0]), log_probability=-5.0)
    assert len(path) == 4
