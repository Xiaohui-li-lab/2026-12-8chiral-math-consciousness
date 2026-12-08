import numpy as np
import pandas as pd
from scipy.interpolate import interp1d, CubicSpline

def f(x):
    return np.sin(2*np.pi*x) + 0.5*np.cos(6*np.pi*x)

x_fine = np.linspace(0, 1, 10001)
y_true = f(x_fine)

results = []
for N in [8, 16, 32, 64]:
    x_sample = np.linspace(0, 1, N)
    y_sample = f(x_sample)
    nn = interp1d(x_sample, y_sample, kind='nearest', fill_value='extrapolate')
    lin = interp1d(x_sample, y_sample, kind='linear', fill_value='extrapolate')
    cs = CubicSpline(x_sample, y_sample)
    for name, y_pred in [('nearest', nn(x_fine)),
                         ('linear', lin(x_fine)),
                         ('cubic_spline', cs(x_fine))]:
        rmse = np.sqrt(np.mean((y_pred - y_true)**2))
        results.append({'N': N, 'method': name, 'rmse': rmse})

pd.DataFrame(results).to_csv('rmse_benchmark.csv', index=False)
