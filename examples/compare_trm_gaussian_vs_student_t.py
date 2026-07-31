from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from hmmlearn.hmm import GaussianHMM

from bayesian_regime_detector.core.hidden_markov_model import HiddenMarkovModel
from bayesian_regime_detector.datasets.trm import load_trm_log_returns
from bayesian_regime_detector.distributions.student_t_emission import StudentTEmission
from bayesian_regime_detector.markov.transition_matrix import TransitionMatrix
from bayesian_regime_detector.synthetic.observation_sequence import ObservationSequence

dates, log_returns = load_trm_log_returns("data/raw/trm.csv")
dates_index = np.array(dates, dtype="datetime64[D]")

# --- Gaussian (hmmlearn, per D-019) ---
gaussian_model = GaussianHMM(
    n_components=2, covariance_type="diag", n_iter=100, tol=1e-6, random_state=0
)
gaussian_model.fit(log_returns.reshape(-1, 1))
gaussian_ll = gaussian_model.score(log_returns.reshape(-1, 1))
# 2 states x 2 params (mean, std) + 2 free transition-row params + 1 free initial-dist param.
gaussian_k = 2 * 2 + 2 + 1

# --- Student-t (our own implementation, per D-005's extensibility) ---
# Warm-started from the per-regime Student-t fits already found in compare_regime_distributions.py.
student_t_model = HiddenMarkovModel(
    initial_distribution=np.array([0.5, 0.5]),
    transition_matrix=TransitionMatrix(np.array([[0.984, 0.016], [0.025, 0.975]])),
    emissions=[
        StudentTEmission(df=6.0, loc=0.00005, scale=0.00284),
        StudentTEmission(df=7.7, loc=0.00030, scale=0.00838),
    ],
)
observations = ObservationSequence(observations=log_returns)
student_t_result = student_t_model.fit(observations, max_iterations=20, tolerance=1e-6)
student_t_ll = student_t_model.score(observations)
# 2 states x 3 params (df, loc, scale) + 2 free transition-row params + 1 free initial-dist param.
student_t_k = 2 * 3 + 2 + 1

gaussian_aic = 2 * gaussian_k - 2 * gaussian_ll
student_t_aic = 2 * student_t_k - 2 * student_t_ll

print(f"{'':12}{'log-likelihood':>16}{'params':>9}{'AIC':>14}")
print(f"{'Gaussian':12}{gaussian_ll:>16.2f}{gaussian_k:>9}{gaussian_aic:>14.2f}")
print(f"{'Student-t':12}{student_t_ll:>16.2f}{student_t_k:>9}{student_t_aic:>14.2f}")
print(f"\nAIC favors {'Student-t' if student_t_aic < gaussian_aic else 'Gaussian'} "
      f"by {abs(gaussian_aic - student_t_aic):.1f}")

low_vol, high_vol = np.argsort([e.scale for e in student_t_model.emissions])
print("\n--- Fitted Student-t parameters ---")
for label, state in [("Low volatility", low_vol), ("High volatility", high_vol)]:
    e = student_t_model.emissions[state]
    persistence = student_t_model.transition_matrix.matrix[state, state]
    print(
        f"{label:16}: df={e.df:.2f}  loc={e.loc:+.5f}  scale={e.scale:.5f}  "
        f"persistence={persistence:.3f}"
    )

# --- Visual sanity check: does the Student-t decoding look like the Gaussian one? ---
decoded = student_t_model.decode(observations).states
in_high_vol = decoded == high_vol

fig, ax = plt.subplots(figsize=(14, 3))
ax.plot(dates_index, log_returns, linewidth=0.5, color="black")
ax.fill_between(
    dates_index, log_returns.min(), log_returns.max(), where=in_high_vol, alpha=0.2, color="red",
    label="High-volatility regime (Student-t decoding)",
)
ax.set_title("TRM daily log returns, decoded with the Student-t HMM")
ax.legend(loc="upper right")
fig.tight_layout()

output_dir = Path(__file__).parent / "output"
output_dir.mkdir(exist_ok=True)
output_path = output_dir / "trm_student_t_regimes.png"
plt.savefig(output_path, dpi=150, bbox_inches="tight")
print(f"\nSaved to {output_path}")
