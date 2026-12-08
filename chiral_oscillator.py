import numpy as np
import pandas as pd

I = 1.0
gamma = 0.1
omega0 = 2 * np.pi
alpha = 1.0
dt = 0.001
T = 10.0
t = np.arange(0, T, dt)

def omega(chi):
    return omega0 * np.sign(chi) * np.abs(chi)**alpha

def simulate(chi, theta0=0.0, v0=0.0):
    theta = np.zeros_like(t)
    v = np.zeros_like(t)
    theta[0] = theta0
    v[0] = v0
    for i in range(1, len(t)):
        a = (omega(chi) - gamma * v[i-1]) / I
        v[i] = v[i-1] + a * dt
        theta[i] = theta[i-1] + v[i] * dt
    return theta, v

for label, chi in [('left', 1.0), ('right', -1.0), ('racemic', 0.0)]:
    theta, v = simulate(chi)
    df = pd.DataFrame({'t': t, 'theta': theta, 'omega': v})
    df.to_csv(f'angular_velocity_{label}.csv', index=False)
