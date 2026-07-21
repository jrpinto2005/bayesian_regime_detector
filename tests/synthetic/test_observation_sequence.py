import numpy as np
import pytest

from bayesian_regime_detector.synthetic.observation_sequence import ObservationSequence


def test_len_matches_number_of_observations():
    sequence = ObservationSequence(observations=np.array([0.1, -0.2, 0.05]))
    assert len(sequence) == 3


def test_observations_are_read_only():
    sequence = ObservationSequence(observations=np.array([0.1, 0.2]))
    with pytest.raises(ValueError):
        sequence.observations[0] = 99.0
