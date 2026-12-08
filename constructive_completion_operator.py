import numpy as np
import pandas as pd

def cauchy_sequence(n, midpoint, k=20):
    # Regular Cauchy sequence of rationals converging to midpoint
    seq = []
    for j in range(1, k+1):
        q = int(midday := midpoint * j) / j
        seq.append(q)
    return seq

completed = []
for n in range(1, 10):
    mid = n + 0.5
    seq = cauchy_sequence(n, mid)
    completed.extend([(n, q) for q in seq])

# Compute constructive granularity: dense sampling over all constructed points
all_points = np.array([x for _, x in completed])
xs = np.linspace(1, 10, 10001)
gamma_c = np.max(np.min(np.abs(xs[:, None] - all_points[None, :]), axis=1))

pd.DataFrame({'completed_points': len(completed),
              'constructive_granularity': [gamma_c]}).to_csv(
              'completion_granularity.csv', index=False)
