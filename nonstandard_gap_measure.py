import numpy as np
import pandas as pd

def standard_granularity(grid, a, b):
    xs = np.linspace(a, b, 10001)
    return np.max(np.min(np.abs(xs[:, None] - grid[None, :]), axis=1))

def hyperfinite_grid(n_max, eps=1e-12):
    base = np.arange(1, n_max+1, dtype=np.float64)
    perturbation = eps * (2*np.random.rand(n_max) - 1)
    return base + perturbation

gamma_std = standard_granularity(np.arange(1, 11), 1, 10)
gamma_ns = standard_granularity(hyperfinite_grid(10), 1, 10)

pd.DataFrame({
    'type': ['standard', 'nonstandard'],
    'granularity': [gamma_std, gamma_ns]
}).to_csv('nonstandard_granularity.csv', index=False)
