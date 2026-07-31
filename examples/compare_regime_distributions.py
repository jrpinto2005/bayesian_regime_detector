from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from hmmlearn.hmm import GaussianHMM
from scipy import stats

from bayesian_regime_detector.datasets.trm import load_trm_log_returns

_, log_returns = load_trm_log_returns("data/raw/trm.csv")
observations_2d = log_returns.reshape(-1, 1)

model = GaussianHMM(n_components=2, covariance_type="diag", n_iter=100, tol=1e-6, random_state=0)
model.fit(observations_2d)
stds = np.sqrt(model.covars_.ravel())
low_vol_state, high_vol_state = np.argsort(stds)
decoded = model.predict(observations_2d)

regimes = [("Low volatility", low_vol_state), ("High volatility", high_vol_state)]

fig, axes = plt.subplots(2, 2, figsize=(12, 9))

for row, (label, state) in enumerate(regimes):
    regime_data = log_returns[decoded == state]

    gauss_params = stats.norm.fit(regime_data)
    t_params = stats.t.fit(regime_data)
    excess_kurtosis = stats.kurtosis(regime_data)

    # --- Histogram + fitted PDFs ---
    ax_hist = axes[row, 0]
    x = np.linspace(regime_data.min(), regime_data.max(), 300)
    ax_hist.hist(regime_data, bins=60, density=True, alpha=0.4, color="gray", label="Data")
    ax_hist.plot(x, stats.norm.pdf(x, *gauss_params), label="Gaussian fit", linewidth=2)
    t_label = f"Student-t fit (df={t_params[0]:.1f})"
    ax_hist.plot(x, stats.t.pdf(x, *t_params), label=t_label, linewidth=2)
    ax_hist.set_yscale("log")
    title = f"{label} (state {state}, n={len(regime_data)})\nexcess kurtosis={excess_kurtosis:.2f}"
    ax_hist.set_title(title)
    ax_hist.legend(fontsize=8)

    # --- QQ plot against the Gaussian fit ---
    ax_qq = axes[row, 1]
    stats.probplot(regime_data, dist=stats.norm, sparams=gauss_params, plot=ax_qq)
    ax_qq.set_title(f"{label}: Q-Q vs. Gaussian fit")
    ax_qq.get_lines()[0].set_markersize(2)

fig.tight_layout()
output_dir = Path(__file__).parent / "output"
output_dir.mkdir(exist_ok=True)
output_path = output_dir / "regime_distribution_comparison.png"
plt.savefig(output_path, dpi=150, bbox_inches="tight")
print(f"Saved to {output_path}")
