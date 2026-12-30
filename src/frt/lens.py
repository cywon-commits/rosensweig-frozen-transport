"""Closed-form geometry of the symmetric latitude and its lenses.

On cos(beta*) = -1 / [(1 + kappa) rho] every c_i is real:
    c_i = -(eps^2 + s^2 cos^2(gamma - gamma_i)) = -q_i,   eps = |cos beta*|, s^2 = 1 - eps^2.
The inversion-symmetric minimum is stable iff 1/q_l > 1/q_j + 1/q_k (q_l the smallest);
it splits into an inversion pair (pitchfork) for |gamma - 60 k| < gamma_c.
Induced limit (eps = 0): tan(gamma_c) = s / sqrt 3 with (1 - s^2)^2 = 16 s  ->  2.051 deg.
Lenses merge into a ring when eps^2 > 3/7.
"""
import numpy as np
from scipy.optimize import brentq

_GI = np.radians([0.0, 120.0, 240.0])


def beta_star(rho, kappa=1.0):
    x = -1.0 / ((1 + kappa) * rho)
    return np.arccos(x) if abs(x) <= 1 else np.nan


def gamma_c(eps):
    """lens half-width (deg) on the symmetric latitude; nan once the lenses have merged"""
    s2 = 1 - eps ** 2
    q = lambda g: eps ** 2 + s2 * np.cos(g - _GI) ** 2
    f = lambda g: 1 / q(g)[1] - 1 / q(g)[0] - 1 / q(g)[2]
    if f(np.radians(29.999)) < 0:
        return np.nan
    return np.degrees(brentq(f, 1e-9, np.radians(29.999)))


EPS_MERGE = np.sqrt(3 / 7)
