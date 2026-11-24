import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator


def wind_random_distrib_3(N, maxspeed=20.0):
    """Generate N random wind speed and direction samples (`WindRandomDistrib_3.m`)."""
    x = np.linspace(0.0, 2.0 * np.pi, 100000)

    n = np.random.randint(2, 11)
    Y = np.linspace(0.001, 1.0, n)
    Y = Y[np.random.permutation(n)]
    Y = np.append(Y, Y[0])
    X = np.linspace(0.0, 2.0 * np.pi, n + 1)

    func = PchipInterpolator(X, Y)
    f = np.cumsum(func(x) * np.mean(np.diff(x)))
    f = f / np.max(f)

    inv_cdf = CubicSpline(f, x)
    direction = np.mod(inv_cdf(np.random.rand(N)) * 180.0 / np.pi, 360.0)

    speed = maxspeed * np.random.randn(N)
    while np.any(speed > maxspeed):
        mask = speed > maxspeed
        speed[mask] = 30.0 * np.random.randn(int(np.sum(mask)))

    return speed, direction