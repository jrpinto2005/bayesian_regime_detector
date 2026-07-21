import numpy as np
import pytest

from bayesian_regime_detector.markov.transition_matrix import TransitionMatrix

VALID_MATRIX = np.array(
    [
        [0.95, 0.05],
        [0.10, 0.90],
    ]
)


def test_stores_the_number_of_states():
    transition_matrix = TransitionMatrix(VALID_MATRIX)
    assert transition_matrix.n_states == 2


def test_rejects_non_square_matrix():
    with pytest.raises(ValueError):
        TransitionMatrix(np.array([[0.5, 0.3, 0.2], [0.1, 0.9, 0.0]]))


def test_rejects_rows_that_do_not_sum_to_one():
    with pytest.raises(ValueError):
        TransitionMatrix(np.array([[0.9, 0.05], [0.1, 0.9]]))


def test_rejects_negative_probabilities():
    with pytest.raises(ValueError):
        TransitionMatrix(np.array([[1.1, -0.1], [0.1, 0.9]]))


def test_persistence_returns_the_diagonal_probability():
    transition_matrix = TransitionMatrix(VALID_MATRIX)
    assert transition_matrix.persistence(0) == pytest.approx(0.95)
    assert transition_matrix.persistence(1) == pytest.approx(0.90)


def test_next_state_follows_the_given_row_probabilities():
    transition_matrix = TransitionMatrix(VALID_MATRIX)
    rng = np.random.default_rng(7)
    next_states = [transition_matrix.next_state(rng, current_state=0) for _ in range(20_000)]
    empirical_stay_probability = np.mean(np.array(next_states) == 0)
    assert empirical_stay_probability == pytest.approx(VALID_MATRIX[0, 0], abs=0.02)


def test_next_state_is_reproducible_with_the_same_generator_state():
    transition_matrix = TransitionMatrix(VALID_MATRIX)
    a = transition_matrix.next_state(np.random.default_rng(3), current_state=1)
    b = transition_matrix.next_state(np.random.default_rng(3), current_state=1)
    assert a == b


def test_supports_an_arbitrary_number_of_states():
    three_state_matrix = np.array(
        [
            [0.8, 0.1, 0.1],
            [0.2, 0.7, 0.1],
            [0.1, 0.1, 0.8],
        ]
    )
    transition_matrix = TransitionMatrix(three_state_matrix)
    assert transition_matrix.n_states == 3
