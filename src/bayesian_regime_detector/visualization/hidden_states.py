import matplotlib.pyplot as plt

from bayesian_regime_detector.synthetic.hidden_state_sequence import HiddenStateSequence


def plot_hidden_states(hidden_states: HiddenStateSequence, ax: plt.Axes | None = None) -> plt.Axes:
    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 2))
    ax.step(range(len(hidden_states)), hidden_states.states, where='post')
    return ax

def plot_state_duration_histogram(
    hidden_states: HiddenStateSequence, ax: plt.Axes | None = None, bins: int = 20
) -> plt.Axes:
    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 4))
    counter = 0
    durations = []
    for state in range(hidden_states.n_states):
        state_durations = []
        for i in range(len(hidden_states)):
            if hidden_states.states[i] == state:
                counter += 1
            else:
                if counter > 0:
                    state_durations.append(counter)
                    counter = 0
        if counter > 0:
            state_durations.append(counter)
            counter = 0
        durations.extend(state_durations)
        ax.hist(state_durations, bins=bins, alpha=0.6, label=f"Regime {state}")
    ax.set_xlabel('Duration')
    ax.set_ylabel('Frequency')
    ax.set_title('State Duration Histogram')
    ax.legend()
    return ax
        