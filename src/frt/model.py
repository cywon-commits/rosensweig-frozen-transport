"""
First-harmonic model of a frozen Rosensweig lattice used as a magnetic pattern.

Height:   h(r) = h1 * sum_i cos(G_i . r),  |G_i| = 1,  G_1 + G_2 + G_3 = 0.
Pattern:  uniform magnetization M in the thin corrugated layer.
Potential above the layer (H = -grad psi):
    psi_G = (h_G / 2) e^{-G z} (M_z - i M . Ghat)
Paramagnetic colloid, leading order in the pattern field:
    U(r) = -H0 . h(r)  ∝  -sum_i Re[ w_i mu_i e^{-i G_i . r} ]
    w_i  = H0z + i H0 . Ghat_i      (drive)
    mu_i = M_z + i M . Ghat_i        (pattern)
Pattern magnetization:
    M = (1 - lam) Mr zhat + lam chi (kappa H0z zhat + H0_par)
    rho = chi H0 / Mr = lam / (1 - lam);  kappa = chi_perp / chi_par.
lam = 0: remanent pattern (field-cooled along +z);  lam = 1: purely induced pattern.
Height, elevation and overall scale drop out of the positions of the minima.

Units: |G| = 1, so the lattice constant is a = 4 pi / sqrt(3).
"""
import numpy as np

GAM = np.array([0.0, 2 * np.pi / 3, 4 * np.pi / 3])
G = np.stack([np.cos(GAM), np.sin(GAM)], axis=1)            # (3, 2) first-shell wavevectors
A1 = 2 * np.pi * np.array([1.0, 1 / np.sqrt(3)])             # real-space lattice vectors
A2 = 2 * np.pi * np.array([0.0, 2 / np.sqrt(3)])
AMAT = np.stack([A1, A2], axis=1)
ACELL = abs(A1[0] * A2[1] - A1[1] * A2[0])                   # unit-cell area
A_LAT = np.linalg.norm(A1)                                   # lattice constant


def cross2(u, v):
    return u[..., 0] * v[..., 1] - u[..., 1] * v[..., 0]


def hvec(beta, gamma):
    """unit drive direction from polar angle beta and azimuth gamma (broadcasting)"""
    beta = np.asarray(beta, float)
    gamma = np.asarray(gamma, float)
    return np.stack([np.sin(beta) * np.cos(gamma),
                     np.sin(beta) * np.sin(gamma),
                     np.cos(beta) * np.ones_like(gamma)], axis=-1)


def coeffs(H, lam=0.0, kappa=1.0):
    """complex amplitudes c_i = w_i mu_i for drive direction(s) H (..., 3)"""
    H = np.asarray(H, float)
    a = H[..., :2] @ G.T
    hz = H[..., 2:3]
    w = hz + 1j * a
    mu = (1 - lam) + lam * (kappa * hz + 1j * a)
    return w * mu


def lam_of_rho(rho):
    return rho / (1 + rho)


# ----------------------------------------------------------------- perfect lattice
def U(r, c):
    th = r @ G.T
    return -np.real(np.sum(c * np.exp(-1j * th), axis=-1))


def gradU(r, c):
    th = r @ G.T
    dUdth = -np.imag(c * np.exp(-1j * th))
    return dUdth @ G


def to_lattice(dr):
    """displacement vector(s) -> coordinates in (a1, a2)"""
    return np.linalg.solve(AMAT, np.atleast_2d(dr).T).T


def torus_grid(n):
    s = np.arange(n) / n
    S1, S2 = np.meshgrid(s, s, indexing='ij')
    return S1[..., None] * A1 + S2[..., None] * A2


def minima(c, n=96, iters=400):
    """list of local minima (fractional coords) of U for one coefficient vector c"""
    out = count_minima(np.atleast_2d(c), n=n, iters=iters, return_points=True)
    return out[0]


def count_minima(cs, n=60, iters=300, return_points=False, chunk=2000):
    """number of true local minima for each row of cs (K, 3) by grid search + refinement"""
    R = torus_grid(n).reshape(-1, 2)
    E = np.exp(-1j * (R @ G.T))
    K = len(cs)
    counts = np.zeros(K, int)
    points = [None] * K
    for k0 in range(0, K, chunk):
        cc = cs[k0:k0 + chunk]
        Ug = -np.real(cc @ E.T).reshape(-1, n, n)
        ism = np.ones_like(Ug, bool)
        for d1 in (-1, 0, 1):
            for d2 in (-1, 0, 1):
                if d1 or d2:
                    ism &= Ug <= np.roll(np.roll(Ug, d1, 1), d2, 2)
        kk, i1, i2 = np.nonzero(ism)
        r = (i1 / n)[:, None] * A1 + (i2 / n)[:, None] * A2
        c = cc[kk]
        sc = np.abs(c).max(1, keepdims=True) + 1e-12
        for _ in range(iters):
            th = r @ G.T
            g = (-np.imag(c * np.exp(-1j * th))) @ G
            r = r - 0.25 * g / sc
        th = r @ G.T
        d2 = np.real(c * np.exp(-1j * th)) / sc
        Hm = np.einsum('ki,ij,il->kjl', d2, G, G)
        ok = (np.linalg.det(Hm) > 1e-6) & (np.trace(Hm, axis1=1, axis2=2) > 0)
        f = np.linalg.solve(AMAT, r.T).T % 1.0
        key = np.round(f * 400).astype(int) % 400
        for j in range(len(cc)):
            sel = (kk == j) & ok
            uniq = {tuple(x) for x in key[sel]}
            counts[k0 + j] = len(uniq)
            if return_points:
                points[k0 + j] = [np.array(u) / 400 for u in sorted(uniq)]
    return points if return_points else counts


# ----------------------------------------------------------------- dislocation
class Pattern:
    """First-harmonic pattern, optionally with one dislocation.

    Phases theta_i = G_i . r + n_i phi(r - rc), n_i = G_i . b / 2 pi
    (amplitude-equation form of a penta-hepta defect); waves with n_i != 0
    have amplitude tanh(|r - rc| / xi). sign = +1 paramagnetic colloid, -1 diamagnetic.
    """

    def __init__(self, b=None, rc=(0.0, 0.0), xi=1.5, sign=+1):
        self.rc = np.array(rc, float)
        self.xi = xi
        self.sign = sign
        self.n = np.zeros(3) if b is None else np.round(G @ np.asarray(b, float) / (2 * np.pi))

    def _fields(self, r):
        d = r - self.rc
        rr = np.hypot(d[..., 0], d[..., 1]) + 1e-12
        phi = np.arctan2(d[..., 1], d[..., 0])
        th = r @ G.T + phi[..., None] * self.n
        gphi = np.stack([-d[..., 1], d[..., 0]], -1) / rr[..., None] ** 2
        A = np.where(self.n != 0, np.tanh(rr / self.xi)[..., None], 1.0)
        dA = np.where(self.n != 0, (1 / np.cosh(rr / self.xi) ** 2 / self.xi)[..., None], 0.0)
        return th, gphi, A, dA, d / rr[..., None]

    def U(self, r, c):
        th, _, A, _, _ = self._fields(r)
        return -self.sign * np.sum(A * np.real(c * np.exp(-1j * th)), -1)

    def grad(self, r, c):
        th, gphi, A, dA, rhat = self._fields(r)
        e = c * np.exp(-1j * th)
        gth = G[None, :, :] + self.n[None, :, None] * gphi[:, None, :]
        g = -(np.real(e) * dA)[..., None] * rhat[:, None, :] - (A * np.imag(e))[..., None] * gth
        return self.sign * g.sum(1)


# ----------------------------------------------------------------- beyond first order
SH1 = np.concatenate([G, -G])                                            # |k| = 1
_Q = np.array([G[0] - G[1], G[1] - G[2], G[2] - G[0]])
SH2 = np.concatenate([_Q, -_Q])                                          # |k| = sqrt 3


def hfield(r, M, eta=0.0):
    """pattern field at the colloid plane (elevation absorbed into eps, eta):
    psi = sum_k (h_k/2)(Mz - i M.khat) e^{ik.r},  h = -grad psi (3 components)."""
    out = np.zeros(r.shape[:-1] + (3,))
    for shell, amp in ((SH1, 0.5), (SH2, 0.5 * eta)):
        if amp == 0:
            continue
        kn = np.linalg.norm(shell, axis=1)
        kh = shell / kn[:, None]
        term = amp * (M[2] - 1j * (kh @ M[:2])) * np.exp(1j * (r @ shell.T))
        out[..., :2] += -np.real(1j * term) @ shell
        out[..., 2] += np.real(term) @ kn
    return out


def U_full(r, H, lam=1.0, kappa=1.0, eps=0.2, eta=0.0, sign=+1):
    """U = -(sign/2)|H0 + eps h|^2 : keeps the |h|^2 term and a second height harmonic"""
    M = (1 - lam) * np.array([0, 0, 1.0]) + lam * np.array([H[0], H[1], kappa * H[2]])
    return -0.5 * sign * np.sum((H + eps * hfield(r, M, eta)) ** 2, -1)
