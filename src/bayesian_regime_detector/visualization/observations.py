import matplotlib.pyplot as plt

from bayesian_regime_detector.synthetic.observation_sequence import ObservationSequence


def plot_observation_histogram(
    observations: ObservationSequence, ax: plt.Axes | None = None, bins: int = 30
) -> plt.Axes:
    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 4))
    ax.hist(observations.observations, bins=bins)
    return ax