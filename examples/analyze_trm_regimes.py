from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from hmmlearn.hmm import GaussianHMM

from bayesian_regime_detector.datasets.trm import load_trm_log_returns

dates, log_returns = load_trm_log_returns("data/raw/trm.csv")
observations_2d = log_returns.reshape(-1, 1)

model = GaussianHMM(n_components=2, covariance_type="diag", n_iter=100, tol=1e-6, random_state=0)
model.fit(observations_2d)

stds = np.sqrt(model.covars_.ravel())
low_vol_state, high_vol_state = np.argsort(stds)

print("--- Recovered regime parameters ---")
for label, state in [("Low volatility", low_vol_state), ("High volatility", high_vol_state)]:
    persistence = model.transmat_[state, state]
    expected_duration = 1 / (1 - persistence)
    print(
        f"{label:16} (state {state}): mean={model.means_[state, 0]:+.5f}  "
        f"std={stds[state]:.5f}  persistence={persistence:.3f}  "
        f"expected duration={expected_duration:.1f} days"
    )

log_likelihood, decoded_states = model.decode(observations_2d)
posterior = model.predict_proba(observations_2d)
print(f"\nLog-likelihood: {log_likelihood:.2f}")
print(f"Time in high-volatility regime: {np.mean(decoded_states == high_vol_state):.1%}")

# --- Validation question: do detected high-volatility periods line up with known events? ---
known_events = {
    "2008 global financial crisis": ("2008-09-01", "2009-03-31"),
    "2014-2015 oil price collapse": ("2014-11-01", "2016-02-29"),
    "COVID-19 crash": ("2020-02-15", "2020-05-31"),
}
dates_index = np.array(dates, dtype="datetime64[D]")
print("\n--- Time in high-volatility regime during known events ---")
for event, (start, end) in known_events.items():
    mask = (dates_index >= np.datetime64(start)) & (dates_index <= np.datetime64(end))
    if mask.sum() == 0:
        print(f"{event:32} no data in this range")
        continue
    fraction_high_vol = np.mean(decoded_states[mask] == high_vol_state)
    print(f"{event:32} {fraction_high_vol:.1%} of days decoded as high-volatility")

# --- Regime timeline plot ---
fig, (ax_returns, ax_posterior) = plt.subplots(2, 1, figsize=(14, 6), sharex=True)

ax_returns.plot(dates_index, log_returns, linewidth=0.5, color="black")
in_high_vol = decoded_states == high_vol_state
ax_returns.fill_between(
    dates_index, log_returns.min(), log_returns.max(), where=in_high_vol, alpha=0.2, color="red",
    label="High-volatility regime (decoded)",
)
ax_returns.set_ylabel("Daily log return")
ax_returns.set_title("TRM daily log returns, shaded by decoded regime")
ax_returns.legend(loc="upper right")

ax_posterior.plot(dates_index, posterior[:, high_vol_state], color="red", linewidth=0.7)
ax_posterior.set_ylabel("P(high volatility)")
ax_posterior.set_xlabel("Date")
ax_posterior.set_title("Posterior probability of the high-volatility regime")

fig.tight_layout()
output_dir = Path(__file__).parent / "output"
output_dir.mkdir(exist_ok=True)
output_path = output_dir / "trm_regimes.png"
plt.savefig(output_path, dpi=150, bbox_inches="tight")
print(f"\nSaved to {output_path}")
