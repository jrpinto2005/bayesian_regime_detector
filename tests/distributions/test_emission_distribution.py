import pytest

from bayesian_regime_detector.distributions.emission_distribution import EmissionDistribution


def test_cannot_be_instantiated_directly():
    with pytest.raises(TypeError):
        EmissionDistribution()
