"""Excluded volume between colloids, dislocation arrays and two-grain patterns."""
import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from .model import G, A_LAT, coeffs
from .transport import relax


def dedupe(P, tol):
    """merge points closer than tol (connected components); keeps one representative each"""
    pr = cKDTree(P).query_pairs(tol, output_type='ndarray')
    if len(pr) == 0:
        return P
    m = coo_matrix((np.ones(len(pr)), (pr[:, 0], pr[:, 1])), shape=(len(P), len(P)))
    _, lab = connected_components(m, directed=False)
    _, idx = np.unique(lab, return_index=True)
    return P[np.sort(idx)]


def populate_rect(pattern, c0, x0, x1, y0, y1, spacing, seed=0):
    """one particle in every local minimum of `pattern` inside a rectangle"""
    xs = np.arange(x0, x1, spacing)
    ys = np.arange(y0, y1, spacing)
    X, Y = np.meshgrid(xs, ys)
    P = np.stack([X.ravel(), Y.ravel()], 1)
    P = P + np.random.default_rng(seed).normal(0, 0.01 * A_LAT, P.shape)   # avoid starting on saddles
    P = relax(pattern, P, c0, iters=1500)
    P = dedupe(P, 0.2 * A_LAT)
    m = (P[:, 0] > x0) & (P[:, 0] < x1) & (P[:, 1] > y0) & (P[:, 1] < y1)
    return P[m]


# ----------------------------------------------------------------- excluded volume
def rep_grad(r, sigma, k):
    """gradient of sum over pairs (k/2)(sigma - d)^2 for d < sigma"""
    g = np.zeros_like(r)
    pairs = cKDTree(r).query_pairs(sigma, output_type='ndarray')
    if len(pairs):
        d = r[pairs[:, 0]] - r[pairs[:, 1]]
        dist = np.hypot(d[:, 0], d[:, 1]) + 1e-12
        f = (k * (sigma - dist) / dist)[:, None] * d
        np.add.at(g, pairs[:, 0], -f)
        np.add.at(g, pairs[:, 1], f)
    return g


def drive_excl(pattern, loop, r0, sigma, k=2.0, inner=25, eta=0.3, clip=0.05 * A_LAT):
    """overdamped adiabatic driving with soft-core exclusion (stiffness k, steps clipped for stability)"""
    r = np.array(r0, float)
    for H in loop:
        c = coeffs(H, 1.0)
        sc = np.abs(c).max() + 1e-12
        for _ in range(inner):
            st = eta * (pattern.grad(r, c) + rep_grad(r, sigma, k)) / sc
            n = np.hypot(st[:, 0], st[:, 1])[:, None]
            r = r - st * np.minimum(1.0, clip / (n + 1e-15))
    return r


# ----------------------------------------------------------------- dislocation array
class MultiPattern:
    """first-harmonic pattern with several dislocations of the same Burgers vector"""

    def __init__(self, b, cores, xi=1.5):
        self.cores = np.array(cores, float)
        self.xi = xi
        self.n = np.round(G @ np.asarray(b, float) / (2 * np.pi))

    def grad(self, r, c):
        th = r @ G.T
        gth = np.broadcast_to(G, (len(r), 3, 2)).copy()
        logA_grad = np.zeros_like(r)
        A = np.ones(len(r))
        for rc in self.cores:
            d = r - rc
            rr = np.hypot(d[:, 0], d[:, 1]) + 1e-12
            th = th + np.arctan2(d[:, 1], d[:, 0])[:, None] * self.n
            gphi = np.stack([-d[:, 1], d[:, 0]], -1) / rr[:, None] ** 2
            gth = gth + self.n[None, :, None] * gphi[:, None, :]
            tnh = np.tanh(rr / self.xi)
            A = A * tnh
            logA_grad += ((1 / np.cosh(rr / self.xi) ** 2 / self.xi) / np.maximum(tnh, 1e-9))[:, None] * d / rr[:, None]
        Ai = np.where(self.n != 0, A[:, None], 1.0)
        dAi = np.where(self.n != 0, A[:, None], 0.0)[..., None] * logA_grad[:, None, :]
        e = c * np.exp(-1j * th)
        g = -(np.real(e))[..., None] * dAi - (Ai * np.imag(e))[..., None] * gth
        return g.sum(1)


# ----------------------------------------------------------------- two grains
def rotm(t):
    return np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])


class TwoGrain:
    """grain 1 (x < 0, orientation 0) and grain 2 (x > 0, rotated by theta), blended over width ell"""

    def __init__(self, theta, ell=0.5 * A_LAT):
        self.t = theta
        self.ell = ell
        self.G2 = G @ rotm(theta).T

    def grad(self, r, H):
        c1 = coeffs(H, 1.0)
        Hr = np.array([*(rotm(-self.t) @ H[:2]), H[2]])
        c2 = coeffs(Hr, 1.0)
        e1 = c1 * np.exp(-1j * (r @ G.T))
        e2 = c2 * np.exp(-1j * (r @ self.G2.T))
        U1 = -np.real(e1).sum(1)
        U2 = -np.real(e2).sum(1)
        g1 = (-np.imag(e1)) @ G
        g2 = (-np.imag(e2)) @ self.G2
        x = r[:, 0] / self.ell
        w = 0.5 * (1 + np.tanh(x))
        dw = 0.5 / np.cosh(x) ** 2 / self.ell
        g = (1 - w)[:, None] * g1 + w[:, None] * g2
        g[:, 0] += (U2 - U1) * dw
        return g, max(np.abs(c1).max(), np.abs(c2).max())


def drive_two_grain(tg, loop, r, inner=25, eta=0.3):
    for H in loop:
        for _ in range(inner):
            g, sc = tg.grad(r, H)
            r = r - eta * g / sc
    return r


def populate_grain1(tg, H0, x0=-12, x1=-1, y0=-6, y1=6, spacing=A_LAT / 5, seed=5):
    xs = np.arange(x0 * A_LAT, x1 * A_LAT, spacing)
    ys = np.arange(y0 * A_LAT, y1 * A_LAT, spacing)
    X, Y = np.meshgrid(xs, ys)
    P = np.stack([X.ravel(), Y.ravel()], 1) + np.random.default_rng(seed).normal(0, 0.01 * A_LAT, (X.size, 2))
    for _ in range(1500):
        g, sc = tg.grad(P, H0)
        P = P - 0.25 * g / sc
    P = P[P[:, 0] < -1.5 * A_LAT]
    return dedupe(P, 0.2 * A_LAT)
