import numpy as np
import pytest

from bayesian_regime_detector.synthetic.generator import SyntheticGenerator

INITIAL_DISTRIBUTION = np.array([0.5, 0.5])
TRANSITION_MATRIX = np.array(
    [
        [0.95, 0.05],
        [0.10, 0.90],
    ]
)
MEANS = np.array([0.0, 0.0])
STDS = np.array([0.01, 0.05])


def test_rejects_transition_matrix_with_rows_not_summing_to_one():
    bad_matrix = np.array([[0.9, 0.05], [0.1, 0.9]])
    with pytest.raises(ValueError):
        SyntheticGenerator(INITIAL_DISTRIBUTION, bad_matrix, MEANS, STDS, seed=0)


def test_rejects_initial_distribution_not_summing_to_one():
    bad_pi = np.array([0.5, 0.6])
    with pytest.raises(ValueError):
        SyntheticGenerator(bad_pi, TRANSITION_MATRIX, MEANS, STDS, seed=0)


def test_rejects_mismatched_shapes():
    three_state_matrix = np.eye(3)
    with pytest.raises(ValueError):
        SyntheticGenerator(INITIAL_DISTRIBUTION, three_state_matrix, MEANS, STDS, seed=0)


def test_rejects_means_with_wrong_length():
    bad_means = np.array([0.0, 0.0, 0.0])
    with pytest.raises(ValueError):
        SyntheticGenerator(INITIAL_DISTRIBUTION, TRANSITION_MATRIX, bad_means, STDS, seed=0)


def test_rejects_stds_with_wrong_length():
    bad_stds = np.array([0.01])
    with pytest.raises(ValueError):
        SyntheticGenerator(INITIAL_DISTRIBUTION, TRANSITION_MATRIX, MEANS, bad_stds, seed=0)


def test_rejects_non_positive_std():
    bad_stds = np.array([0.01, 0.0])
    with pytest.raises(ValueError):
        SyntheticGenerator(INITIAL_DISTRIBUTION, TRANSITION_MATRIX, MEANS, bad_stds, seed=0)


def test_generated_sequence_has_requested_length():
    generator = SyntheticGenerator(INITIAL_DISTRIBUTION, TRANSITION_MATRIX, MEANS, STDS, seed=0)
    sequence = generator.generate_hidden_states(n_steps=500)
    assert len(sequence) == 500


def test_same_seed_reproduces_same_sequence():
    generator_a = SyntheticGenerator(INITIAL_DISTRIBUTION, TRANSITION_MATRIX, MEANS, STDS, seed=42)
    generator_b = SyntheticGenerator(INITIAL_DISTRIBUTION, TRANSITION_MATRIX, MEANS, STDS, seed=42)
    a = generator_a.generate_hidden_states(200)
    b = generator_b.generate_hidden_states(200)
    assert np.array_equal(a.states, b.states)


def test_different_seeds_produce_different_sequences():
    generator_a = SyntheticGenerator(INITIAL_DISTRIBUTION, TRANSITION_MATRIX, MEANS, STDS, seed=1)
    generator_b = SyntheticGenerator(INITIAL_DISTRIBUTION, TRANSITION_MATRIX, MEANS, STDS, seed=2)
    a = generator_a.generate_hidden_states(200)
    b = generator_b.generate_hidden_states(200)
    assert not np.array_equal(a.states, b.states)


def test_empirical_persistence_matches_transition_matrix():
    generator = SyntheticGenerator(INITIAL_DISTRIBUTION, TRANSITION_MATRIX, MEANS, STDS, seed=7)
    sequence = generator.generate_hidden_states(n_steps=20_000)
    states = sequence.states

    stay_in_0 = np.mean(states[1:][states[:-1] == 0] == 0)
    stay_in_1 = np.mean(states[1:][states[:-1] == 1] == 1)

    assert stay_in_0 == pytest.approx(TRANSITION_MATRIX[0, 0], abs=0.02)
    assert stay_in_1 == pytest.approx(TRANSITION_MATRIX[1, 1], abs=0.02)


def test_observation_sequence_length_matches_hidden_state_sequence():
    generator = SyntheticGenerator(INITIAL_DISTRIBUTION, TRANSITION_MATRIX, MEANS, STDS, seed=0)
    hidden = generator.generate_hidden_states(n_steps=300)
    observations = generator.generate_observations(hidden)
    assert len(observations) == len(hidden)


def test_same_seed_reproduces_same_observations():
    generator_a = SyntheticGenerator(INITIAL_DISTRIBUTION, TRANSITION_MATRIX, MEANS, STDS, seed=11)
    generator_b = SyntheticGenerator(INITIAL_DISTRIBUTION, TRANSITION_MATRIX, MEANS, STDS, seed=11)
    obs_a = generator_a.generate_observations(generator_a.generate_hidden_states(100))
    obs_b = generator_b.generate_observations(generator_b.generate_hidden_states(100))
    assert np.array_equal(obs_a.observations, obs_b.observations)


def test_generate_returns_dataset_with_consistent_lengths():
    generator = SyntheticGenerator(INITIAL_DISTRIBUTION, TRANSITION_MATRIX, MEANS, STDS, seed=0)
    dataset = generator.generate(n_steps=250)
    assert len(dataset) == 250
    assert len(dataset.hidden_states) == 250
    assert len(dataset.observations) == 250


def test_generate_stores_the_seed_used():
    generator = SyntheticGenerator(INITIAL_DISTRIBUTION, TRANSITION_MATRIX, MEANS, STDS, seed=99)
    dataset = generator.generate(n_steps=50)
    assert dataset.seed == 99


def test_generate_is_reproducible_with_same_seed():
    generator_a = SyntheticGenerator(INITIAL_DISTRIBUTION, TRANSITION_MATRIX, MEANS, STDS, seed=5)
    generator_b = SyntheticGenerator(INITIAL_DISTRIBUTION, TRANSITION_MATRIX, MEANS, STDS, seed=5)
    dataset_a = generator_a.generate(n_steps=150)
    dataset_b = generator_b.generate(n_steps=150)
    assert np.array_equal(dataset_a.hidden_states.states, dataset_b.hidden_states.states)
    assert np.array_equal(dataset_a.observations.observations, dataset_b.observations.observations)


def test_observations_per_regime_match_true_emission_parameters():
    generator = SyntheticGenerator(INITIAL_DISTRIBUTION, TRANSITION_MATRIX, MEANS, STDS, seed=3)
    hidden = generator.generate_hidden_states(n_steps=20_000)
    observations = generator.generate_observations(hidden)

    for state in range(len(MEANS)):
        values_in_state = observations.observations[hidden.states == state]
        assert values_in_state.mean() == pytest.approx(MEANS[state], abs=0.01)
        assert values_in_state.std() == pytest.approx(STDS[state], rel=0.1)
