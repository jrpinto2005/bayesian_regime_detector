import pytest

from bayesian_regime_detector.distributions.emission_distribution import EmissionDistribution


def test_cannot_be_instantiated_directly():
    with pytest.raises(TypeError):
        EmissionDistribution()


def test_log_pdf_must_be_implemented_by_subclasses():
    # Mirrors L-001: a subclass implementing pdf/sample but not log_pdf must still fail to
    # instantiate. Checks log_pdf's @abstractmethod is present, not assumed from the class shape.
    class IncompleteEmission(EmissionDistribution):
        def pdf(self, x):
            return x

        def sample(self, rng, size):
            return rng.normal(size=size)

    with pytest.raises(TypeError):
        IncompleteEmission()
