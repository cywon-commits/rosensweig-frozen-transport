"""Induced dipolar interaction between paramagnetic colloids (all moments along the drive H0).

Pair energy, colloids in one plane, moments m = chi_b V H0 along hhat (3D unit vector):
    U_dd = Lam * U0 * (a/r)^3 * [1 - 3 (hhat . rhat)^2]
Lam = U_dd(a) / U0 compares the dipolar energy at one lattice constant with the pattern-well scale
U0 = max|c_i|.  For an induced pattern both scale as H0^2, so Lam does not depend on the drive amplitude:
    Lam ~ chi_b V / (4 pi a^3 eps),   eps = pattern field / drive field at the colloid height  (∝ e^{-Gz}).
A soft core (range sigma, stiffness k) keeps head-to-tail pairs from collapsing; the dipolar force is
evaluated at r >= sigma.
"""
import numpy as np
from scipy.spatial import cKDTree
from .model import A_LAT, coeffs
from .interact import rep_grad


def dip_grad(r, hhat, lam, U0, sigma, rc=3.0 * A_LAT):
    """gradient of the pairwise dipolar energy for positions r (P, 2) and moment direction hhat (3,)"""
    g = np.zeros_like(r)
    if lam == 0:
        return g
    pairs = cKDTree(r).query_pairs(rc, output_type='ndarray')
    if len(pairs) == 0:
        return g
    A = lam * U0 * A_LAT ** 3
    n = np.asarray(hhat[:2], float)                       # in-plane part, |n| = sin(beta)
    d = r[pairs[:, 0]] - r[pairs[:, 1]]
    dist = np.hypot(d[:, 0], d[:, 1])
    re = np.maximum(dist, sigma)
    u = d / dist[:, None]                                 # unit separation
    nr = u @ n                                            # n . rhat
    # U = A [re^-3 - 3 nr^2 re^-3]; gradient w.r.t. d at fixed |n|
    dUdr = A * (-3 * re ** -4 + 9 * nr ** 2 * re ** -4)   # radial part
    dUdnr = A * (-6 * nr * re ** -3)                      # through rhat
    grad = dUdr[:, None] * u + (dUdnr / dist)[:, None] * (n[None, :] - nr[:, None] * u)
    np.add.at(g, pairs[:, 0], grad)
    np.add.at(g, pairs[:, 1], -grad)
    return g


def drive_dip(pattern, loop, r0, lam, sigma, k=4.0, inner=35, eta=0.2, clip=0.05 * A_LAT, U0dd=None):
    """overdamped adiabatic driving with pattern + soft core + induced dipoles along H(t).
    U0dd: fixed dipolar energy scale (Lam * U0dd at r = a); None uses the instantaneous max|c|,
    which is nearly constant for small lens loops (scripts 08) but not for large loops (script 09)."""
    r = np.array(r0, float)
    for H in loop:
        c = coeffs(H, 1.0)
        U0 = np.abs(c).max() + 1e-12
        hh = H / np.linalg.norm(H)
        Udd = U0 if U0dd is None else U0dd
        for _ in range(inner):
            gtot = pattern.grad(r, c) + rep_grad(r, sigma, k) + dip_grad(r, hh, lam, Udd, sigma)
            st = eta * gtot / U0
            nn = np.hypot(st[:, 0], st[:, 1])[:, None]
            r = r - st * np.minimum(1.0, clip / (nn + 1e-15))
    return r
