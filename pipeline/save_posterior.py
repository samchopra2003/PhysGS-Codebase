import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm

# Domain: density values in kg/m^3
x = np.linspace(0, 1200, 500)

# Define Gaussian distributions
prior = norm.pdf(x, loc=400, scale=180)             # Broader, lower peak
likelihood = norm.pdf(x, loc=600, scale=100)        # Narrower, highest peak
posterior = norm.pdf(x, loc=550, scale=130)   # Intermediate peak height

# Plot
plt.figure(figsize=(7, 4))
plt.plot(x, prior, color='royalblue', linewidth=2.2, label='Prior')
plt.plot(x, likelihood, color='darkorange', linewidth=2.2, label='Likelihood')
plt.plot(x, posterior, color='green', linewidth=2.5, label='Posterior')

# Formatting
plt.xlabel('Density (kg/m³)', fontsize=12)
plt.ylabel('Probability Density', fontsize=12)
plt.legend(frameon=True, fontsize=11)
plt.grid(alpha=0.3)
plt.tight_layout()

# Show or save
# plt.show()
plt.savefig("bayesian_density_plot.png", dpi=300)
