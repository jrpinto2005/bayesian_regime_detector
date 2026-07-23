
import matplotlib.pyplot as plt

from bayesian_regime_detector.inference.decoded_path import DecodedPath
from bayesian_regime_detector.synthetic.hidden_state_sequence import HiddenStateSequence


def plot_decoded_vs_true_states(
    true_states: HiddenStateSequence, decoded_path: DecodedPath, ax: plt.Axes | None = None
) -> plt.Axes:

    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 4))
    ax.step(range(len(true_states)), true_states.states, label="True States", where="post")
    ax.step(
        range(len(decoded_path.states)),
        decoded_path.states,
        label="Decoded States",
        where="post",
        linestyle="--",
    )
    ax.set_xlabel('Time')
    ax.set_ylabel('State')
    ax.set_title('Decoded States vs True States')
    ax.legend()
    return ax
            