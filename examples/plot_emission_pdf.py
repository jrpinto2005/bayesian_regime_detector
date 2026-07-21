from pathlib import Path

import matplotlib.pyplot as plt

from bayesian_regime_detector.distributions.gaussian_emission import GaussianEmission
from bayesian_regime_detector.visualization.emissions import plot_emission_pdf

fig, axes = plt.subplots(1, 3, figsize=(15, 4))
x_range = (-0.15, 0.15)

for mean in (-0.05, 0.0, 0.05):
    emission = GaussianEmission(mean=mean, std=0.02)
    plot_emission_pdf(emission, ax=axes[0], x_range=x_range, label=f"mean={mean}")
axes[0].set_title("Effect of the mean")

for std in (0.01, 0.03, 0.05):
    emission = GaussianEmission(mean=0.0, std=std)
    plot_emission_pdf(emission, ax=axes[1], x_range=x_range, label=f"std={std}")
axes[1].set_title("Effect of the variance")

low_volatility = GaussianEmission(mean=0.0, std=0.01)
high_volatility = GaussianEmission(mean=0.0, std=0.05)
plot_emission_pdf(low_volatility, ax=axes[2], x_range=x_range, label="Low volatility")
plot_emission_pdf(high_volatility, ax=axes[2], x_range=x_range, label="High volatility")
axes[2].set_title("Comparison between regimes")

output_dir = Path(__file__).parent / "output"
output_dir.mkdir(exist_ok=True)
output_path = output_dir / "emission_pdf.png"
plt.savefig(output_path, dpi=150, bbox_inches="tight")
print(f"Saved to {output_path}")
