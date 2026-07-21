import numpy as np
import pytest

from bayesian_regime_detector.synthetic.hidden_state_sequence import HiddenStateSequence
from bayesian_regime_detector.synthetic.observation_sequence import ObservationSequence
from bayesian_regime_detector.synthetic.synthetic_dataset import SyntheticDataset

INITIAL_DISTRIBUTION = np.array([0.5, 0.5])
TRANSITION_MATRIX = np.array([[0.95, 0.05], [0.10, 0.90]])
MEANS = np.array([0.0, 0.0])
STDS = np.array([0.01, 0.05])


def _make_dataset(n_hidden: int, n_observations: int, seed: int = 0) -> SyntheticDataset:
    hidden_states = HiddenStateSequence(states=np.zeros(n_hidden, dtype=int), n_states=2)
    observations = ObservationSequence(observations=np.zeros(n_observations))
    return SyntheticDataset(
        hidden_states=hidden_states,
        observations=observations,
        initial_distribution=INITIAL_DISTRIBUTION,
        transition_matrix=TRANSITION_MATRIX,
        means=MEANS,
        stds=STDS,
        seed=seed,
    )


def test_len_matches_hidden_state_length():
    dataset = _make_dataset(n_hidden=10, n_observations=10)
    assert len(dataset) == 10


def test_rejects_mismatched_hidden_and_observation_lengths():
    with pytest.raises(ValueError):
        _make_dataset(n_hidden=10, n_observations=9)


def test_stores_the_generating_parameters():
    dataset = _make_dataset(n_hidden=5, n_observations=5, seed=123)
    assert dataset.seed == 123
    assert np.array_equal(dataset.transition_matrix, TRANSITION_MATRIX)
