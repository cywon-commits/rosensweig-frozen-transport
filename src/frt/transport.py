"""Field loops and adiabatic overdamped transport."""
import numpy as np
from .model import G, A1, A2, coeffs, gradU, hvec, to_lattice, minima, U_full


# ----------------------------------------------------------------- loops in control space
def great_circle(g0, T=1200, frac=1.0):
    """field rotating in the vertical plane of azimuth g0, starting at the north pole"""
    t = np.linspace(0, 2 * np.pi * frac, int(T * frac), endpoint=False)
    e = np.array([np.cos(g0), np.sin(g0), 0.0])
    return np.cos(t)[:, None] * np.array([0, 0, 1.0]) + np.sin(t)[:, None] * e


def cone(beta, T=1200, sense=1):
    t = sense * np.linspace(0, 2 * np.pi, T, endpoint=False)
    return hvec(np.full_like(t, beta), t)


def small_loop(b0, g0, rad, T=1500, sense=1):
    """loop of angular radius rad around the direction (b0, g0)"""
    s = sense * np.linspace(0, 2 * np.pi, T, endpoint=False)
    n0 = hvec(b0, g0)
    e1 = hvec(b0 + np.pi / 2, g0)
    e2 = np.cross(n0, e1)
    return np.cos(rad) * n0 + np.sin(rad) * (np.cos(s)[:, None] * e1 + np.sin(s)[:, None] * e2)


# ----------------------------------------------------------------- perfect lattice
def transport(loop_H, r0, lam=0.0, kappa=1.0, inner=60, eta=0.3):
    """follow the minima adiabatically; returns trajectory (T, P, 2), unwrapped"""
    r = np.array(r0, float)
    traj = np.empty((len(loop_H),) + r.shape)
    for t, H in enumerate(loop_H):
        c = coeffs(H, lam, kappa)
        sc = max(1e-9, np.abs(c).max())
        for _ in range(inner):
            r = r - eta * gradU(r, c) / sc
        traj[t] = r
    return traj


def displacement_per_loop(loop, lam, kappa=1.0, nper=3):
    """start in every minimum at loop[0]; displacement (lattice coords) of each period"""
    mins = minima(coeffs(loop[0], lam, kappa))
    r0 = np.array([m[0] * A1 + m[1] * A2 for m in mins])
    tr = transport(np.concatenate([loop] * nper), r0, lam, kappa)
    T = len(loop)
    out = []
    for p in range(len(r0)):
        prev = r0[p]
        d = []
        for k in range(nper):
            cur = tr[(k + 1) * T - 1, p]
            d.append(to_lattice(cur - prev)[0])
            prev = cur
        out.append(np.array(d))
    return out


# ----------------------------------------------------------------- with a dislocation
def drive(pattern, loop, r0, lam=1.0, kappa=1.0, inner=25, eta=0.3):
    r = np.array(r0, float)
    for H in loop:
        c = coeffs(H, lam, kappa)
        sc = np.abs(c).max() + 1e-12
        for _ in range(inner):
            r = r - eta * pattern.grad(r, c) / sc
    return r


def relax(pattern, r, c, iters=200, eta=0.25):
    sc = np.abs(c).max() + 1e-12
    for _ in range(iters):
        r = r - eta * pattern.grad(r, c) / sc
    return r


def populate(pattern, c0, R, spacing):
    """one particle in every local minimum within radius R of the origin"""
    xs = np.arange(-R, R + spacing, spacing)
    X, Y = np.meshgrid(xs, xs)
    P = np.stack([X.ravel(), Y.ravel()], 1)
    P = P[np.hypot(P[:, 0], P[:, 1]) < R]
    P = relax(pattern, P, c0, iters=1500)
    key = np.round(P / 0.3).astype(int)
    _, idx = np.unique(key, axis=0, return_index=True)
    P = P[np.sort(idx)]
    return P[np.hypot(P[:, 0], P[:, 1]) < R]


# ----------------------------------------------------------------- |h|^2 and second harmonic
def drive_full(loop, r0, lam=1.0, kappa=1.0, eps=0.2, eta=0.0, sign=+1, inner=25, step=0.3):
    r = np.array(r0, float)
    d = 1e-4
    for H in loop:
        for _ in range(inner):
            gx = (U_full(r + [d, 0], H, lam, kappa, eps, eta, sign) - U_full(r - [d, 0], H, lam, kappa, eps, eta, sign)) / (2 * d)
            gy = (U_full(r + [0, d], H, lam, kappa, eps, eta, sign) - U_full(r - [0, d], H, lam, kappa, eps, eta, sign)) / (2 * d)
            r = r - step * np.stack([gx, gy], -1) / eps
    return r


def global_min_full(H, lam, kappa, eps, eta, sign, n=40):
    u = np.linspace(0, 1, n, endpoint=False)
    U1, U2 = np.meshgrid(u, u)
    P = U1.ravel()[:, None] * A1 + U2.ravel()[:, None] * A2
    return P[np.argmin(U_full(P, H, lam, kappa, eps, eta, sign))][None]


def rect_loop(b0, g0, rho, B, T=300, sense=1):
    """'meridian loop': spherical rectangle around (b0, g0) with meridian legs at azimuth g0 +- rho
    (latitudes b0 - B .. b0 + B) joined by legs of constant latitude b0 +- B.
    Same circulation as small_loop(..., sense): from the south side towards +azimuth, then north."""
    legs = [((b0 + B, g0), (b0 + B, g0 + rho)),          # south latitude leg, half
            ((b0 + B, g0 + rho), (b0 - B, g0 + rho)),    # east meridian leg, going north
            ((b0 - B, g0 + rho), (b0 - B, g0 - rho)),    # north latitude leg
            ((b0 - B, g0 - rho), (b0 + B, g0 - rho)),    # west meridian leg, going south
            ((b0 + B, g0 - rho), (b0 + B, g0))]          # south latitude leg, other half
    lens = [abs(e[1] - s[1]) * np.sin(s[0]) + abs(e[0] - s[0]) for s, e in legs]
    n = np.maximum(2, np.round(np.array(lens) / sum(lens) * T).astype(int))
    pts = []
    for (s, e), k in zip(legs, n):
        u = np.linspace(0, 1, k, endpoint=False)
        pts.append(hvec(s[0] + u * (e[0] - s[0]), s[1] + u * (e[1] - s[1])))
    L = np.concatenate(pts)
    if sense < 0:
        L = L[::-1]
    return L
