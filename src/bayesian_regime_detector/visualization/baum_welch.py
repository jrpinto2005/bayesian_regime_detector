from matplotlib import pyplot as plt

from bayesian_regime_detector.inference.training_result import TrainingResult



def plot_log_likelihood_history(result: TrainingResult, ax=None):
    if ax is None:
        fig, ax = plt.subplots()
    ax.plot(range(len(result.log_likelihood_history)), result.log_likelihood_history, marker='o')
    ax.set_xlabel('Iteration')
    ax.set_ylabel('Log-Likelihood')
    ax.set_title('Log-Likelihood History')
    return ax

def plot_parameter_evolution(result: TrainingResult, parameter_name, ax=None):
    if ax is None:
        fig, ax = plt.subplots()
    n_states = len(result.emissions_history[0])
    for state in range(n_states):
        values = [
    getattr(emissions[state], parameter_name)
    for emissions in result.emissions_history
]
        ax.plot(range(len(values)), values, marker='o', label=f'Regime {state}')
    ax.set_xlabel('Iteration')
    ax.set_ylabel(parameter_name)
    ax.set_title(f'Evolution of {parameter_name} over Iterations')
    ax.legend()
    return ax

def plot_persistence_evolution(result: TrainingResult, ax=None):
    if ax is None:
        fig, ax = plt.subplots()
    n_states = result.transition_matrix_history[0].n_states
    for state in range(n_states):
        values = [tm.persistence(state) for tm in result.transition_matrix_history]
        ax.plot(range(len(values)), values, marker='o', label=f'Regime {state}')
    ax.set_xlabel('Iteration')
    ax.set_ylabel('Persistence')
    ax.set_title('Evolution of Persistence over Iterations')
    ax.legend()
    return ax