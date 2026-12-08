import numpy as np
import pandas as pd
from scipy.stats import entropy

x_grid = np.linspace(-2, 13, 15001)
masses = [(1.0, 0.7), (10.0, 0.3)]

def smoothed_density(sigma):
    rho = np.zeros_like(x_grid)
    for mu, p in masses:
        rho += p * (1.0 / np.sqrt(2*np.pi*sigma**2)) * \
               np.exp(-(x_grid - mu)**2 / (2*sigma**2))
    return rho

results = []
for sigma in [0.0, 0.1, 0.5, 2.0]:
    if sigma == 0.0:
        rho = np.zeros_like(x_grid)
        for mu, p in masses:
            idx = np.argmin(np.abs(x_grid - mu))
            rho[idx] = p
    else:
        rho = smoothed_density(sigma)
    dx = x_grid[1] - x_grid[0]
    max_gap = np.max(np.abs(np.diff(rho)))
    H = entropy(rho + 1e-12) * dx
    results.append({'sigma': sigma, 'max_gap': max_gap, 'entropy': H})

pd.DataFrame(results).to_csv('smoothing_results.csv', index=False)
