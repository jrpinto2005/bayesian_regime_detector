import numpy as np
import pytest

from bayesian_regime_detector.synthetic.hidden_state_sequence import HiddenStateSequence


def test_len_matches_number_of_steps():
    sequence = HiddenStateSequence(states=np.array([0, 0, 1, 1, 1]), n_states=2)
    assert len(sequence) == 5


def test_time_in_state_counts_occurrences():
    sequence = HiddenStateSequence(states=np.array([0, 0, 1, 1, 1]), n_states=2)
    assert sequence.time_in_state(0) == 2
    assert sequence.time_in_state(1) == 3


def test_states_are_read_only():
    sequence = HiddenStateSequence(states=np.array([0, 1]), n_states=2)
    with pytest.raises(ValueError):
        sequence.states[0] = 1
