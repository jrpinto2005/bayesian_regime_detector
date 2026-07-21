import matplotlib.pyplot as plt

from bayesian_regime_detector.synthetic.hidden_state_sequence import HiddenStateSequence


def plot_hidden_states(hidden_states: HiddenStateSequence, ax: plt.Axes | None = None) -> plt.Axes:
    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 2))
    ax.step(range(len(hidden_states)), hidden_states.states, where='post')
    return ax