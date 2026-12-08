"""1-D check of the SDE in flow.py when the prior has sigma=3 (as in the code) and data ~ N(0, s1^2).
For Gaussian data the exact x1-prediction is linear, so the exact velocity is known in closed form."""
import numpy as np
rng = np.random.default_rng(0)
sig, s1, M, T = 3.0, 1.0, 400_000, 200
def x1hat(x, t):            # E[x1 | x_t] for x_t = (1-t) x0 + t x1
    var = (1-t)**2*sig**2 + t**2*s1**2
    return t*s1**2/var * x
for label, factor in [("code score (sigma=1 formula)", 1.0), ("true score (divide by sigma^2)", 1/sig**2)]:
    x = sig*rng.standard_normal(M)
    for i in range(T):
        t, dt = i/T, 1/T
        v = (x1hat(x, t) - x)/(1-t+1e-5)
        s = factor*(t*v - x)/(1-t+1e-6)
        g2 = 0.5*(1-t)
        x = x + (v + 0.5*g2*s)*dt + np.sqrt(g2*dt)*rng.standard_normal(M)
    print(f"{label:34s} final std = {x.std():.3f}  (target {s1})")
x = sig*rng.standard_normal(M)
for i in range(T):
    t=i/T; x = x + (x1hat(x,t)-x)/(1-t+1e-5)/T
print(f"{'ODE':34s} final std = {x.std():.3f}")
