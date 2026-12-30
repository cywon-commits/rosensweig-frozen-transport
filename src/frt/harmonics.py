"""Induced pattern with a second height harmonic (second shell |k| = sqrt 3), first-order colloid energy.

U(r; H) = -sum_k (h_k/2)|k| Re[ (H_z - i H.khat)^2 e^{i k.r} ],  h_k = 1 (first shell), eta (second shell),
e3 (optional third shell 2G);
the colloid elevation is absorbed into eta (it carries e^{-(sqrt3-1) G z}).  eta = 0 reproduces frt.model.
"""
import numpy as np
from .model import G, A1, A2, A_LAT

AM = np.stack([A1, A2], 1)
_Q = np.array([G[0] - G[1], G[1] - G[2], G[2] - G[0]])


class HPat:
    """e3: weight of the third shell 2G (|k| = 2); e3 > 0 peaks at the cone tips like the first shell (sharp cones)."""

    def __init__(self, eta, e3=0.0):
        self.K = np.concatenate([G, -G, _Q, -_Q] + ([2 * G, -2 * G] if e3 else []))
        self.kn = np.linalg.norm(self.K, axis=1)
        w = [np.ones(6), eta * np.ones(6)] + ([e3 * np.ones(6)] if e3 else [])
        self.amp = np.concatenate(w) * 0.5 * self.kn
        self.kh = self.K / self.kn[:, None]

    def C(self, H):
        z = H[2] - 1j * (self.kh @ H[:2])
        return self.amp * z * z

    def U(self, r, H):
        return -np.real(self.C(H) * np.exp(1j * (r @ self.K.T))).sum(-1)

    def grad(self, r, H):
        return np.imag(self.C(H) * np.exp(1j * (r @ self.K.T))) @ self.K

    def hess(self, r, H):
        e = np.real(self.C(H) * np.exp(1j * (r @ self.K.T)))
        return np.einsum('...k,ka,kb->...ab', e, self.K, self.K)


def refined_minima(pat, H, n=32):
    """local minima (fractional coords) by descent + Newton, deduplicated at 1% of a cell"""
    u = (np.arange(n) + 0.37) / n
    U1, U2 = np.meshgrid(u, u)
    P = U1.ravel()[:, None] * A1 + U2.ravel()[:, None] * A2
    sc = np.abs(pat.C(H)).max()
    for _ in range(400):
        P = P - 0.2 * pat.grad(P, H) / sc
    for _ in range(40):
        g = pat.grad(P, H); Hs = pat.hess(P, H)
        good = np.linalg.det(Hs) > 1e-10
        st = np.zeros_like(P)
        st[good] = np.linalg.solve(Hs[good], g[good][..., None])[..., 0]
        nrm = np.linalg.norm(st, axis=1, keepdims=True)
        P = P - st * np.minimum(1, 0.05 * A_LAT / (nrm + 1e-15))
    Hs = pat.hess(P, H); g = pat.grad(P, H)
    ok = (np.linalg.det(Hs) > 1e-9) & (np.trace(Hs, axis1=1, axis2=2) > 0) & (np.linalg.norm(g, axis=1) < 1e-6 * sc)
    f = np.linalg.solve(AM, P[ok].T).T % 1.0
    out = []
    for x in f:
        if not any(np.all(np.abs(((x - y) + 0.5) % 1 - 0.5) < 0.01) for y in out):
            out.append(x)
    return out


def lens_halfwidth_pitchfork(eta, gs=np.linspace(0, 30, 1201)):
    """first equatorial azimuth (from a lens at 0) where an inversion-centre minimum exists (pitchfork lenses)"""
    from .model import hvec
    pat = HPat(eta)
    centers = np.array([[0, 0], A1 / 2, A2 / 2, (A1 + A2) / 2])
    for g in gs:
        ev = np.linalg.eigvalsh(pat.hess(centers, hvec(np.pi / 2, np.radians(g))))[:, 0]
        if (ev > 0).any():
            return float(g)
    return 30.0


def lens_halfwidth_counting(eta, dg=0.5):
    from .model import hvec
    pat = HPat(eta)
    gs = np.arange(0, 30.01, dg)
    k = 0
    while k < len(gs) and len(refined_minima(pat, hvec(np.pi / 2, np.radians(gs[k])))) >= 2:
        k += 1
    return float(gs[k - 1]) if k > 0 else 0.0
