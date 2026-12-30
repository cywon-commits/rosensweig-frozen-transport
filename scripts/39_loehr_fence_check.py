"""Check of the remanent limit (lam = 0) against Loehr et al., Nat. Commun. 7, 11745 (2016).

(a) Our model: fold points of U = -sum_i Re[c_i exp(-i G_i.r)], c_i = H_z + i H.Ghat_i, solved directly
    (grad U = 0, det Hessian = 0) on the azimuths gamma = 0 ... 60 deg.
(b) Their Eqs. (7)-(9) as printed in arXiv:1606.04310 (fence in action space and its projection onto
    control space), evaluated on the zero set of the fence function.
Both are expressed as the polar angle from the pole of the bistable cap.  Writes data/loehr_fence_check.csv.  ~10 s.
"""
from _common import *
import csv
import numpy as np
from scipy.optimize import fsolve, brentq
from frt.model import G

rng = np.random.default_rng(0)
GI = np.array([0, 2 * np.pi / 3, 4 * np.pi / 3])


def eqs(x, gam):
    c = np.cos(x[2]) + 1j * np.sin(x[2]) * np.cos(gam - GI)
    z = c * np.exp(-1j * (G @ x[:2]))
    Hm = np.einsum('i,ij,il->jl', np.real(z), G, G)
    g = (-np.imag(z)) @ G
    return [g[0], g[1], np.linalg.det(Hm)]


def fold_beta(gam_deg, ntry=600):
    """outermost fold of a minimum on the azimuth gam (deg): polar angle beta (deg)"""
    gam = np.radians(gam_deg)
    out = []
    for _ in range(ntry):
        x0 = np.r_[rng.uniform(-8, 8, 2), np.radians(rng.uniform(95, 175))]
        x, info, ier, _ = fsolve(eqs, x0, args=(gam,), full_output=True, xtol=1e-12)
        b = np.degrees(x[2]) % 360
        b = 360 - b if b > 180 else b       # (r, beta) and (r + pi-shift, -beta) describe the same field up to azimuth pi
        if np.max(np.abs(eqs(x, gam))) < 1e-9 and 90 < b < 180 and abs(np.degrees(x[2]) - b) < 1e-6:
            out.append(b)
    return min(out)


# (b) Loehr et al., Eqs. (7)-(9)
def _cs(x1, x2):
    a = 2 * np.pi * np.array([x1, x2, x1 + x2])
    return np.cos(a), np.sin(a)


def fence(x1, x2):
    c, _ = _cs(x1, x2)
    f = 1 + c + c * c
    F, S = f.sum(), c.sum()
    return F * F - 2 * S * F - 3 * S * S - 4 * (f[0] * f[1] + f[0] * f[2] + f[1] * f[2])


def project(x1, x2):
    c, s = _cs(x1, x2)
    H1 = c[2] * (s[0] - s[1]) + c[1] * (s[0] + s[2])
    H2 = c[2] * (s[1] - s[0]) + c[0] * (s[1] + s[2])
    H0 = c[0] * c[1] + c[1] * c[2] + c[2] * c[0]
    par = np.sqrt(H1 * H1 + H1 * H2 + H2 * H2)
    if np.hypot(par, H0) < 1e-6:          # projected field vanishes: direction undefined (0/0)
        return np.nan, np.nan
    th = np.degrees(np.arctan2(par, H0 * np.sin(np.pi / 3)))
    ph = np.degrees(np.arctan2(H2 * np.sin(np.pi / 3), H1 + H2 / 2))
    return min(th, 180 - th), ph % 60


xs = np.linspace(0, 1, 1201)
L = []
for x1 in xs:
    v = np.array([fence(x1, t) for t in xs])
    for k in np.nonzero(v[:-1] * v[1:] < 0)[0]:
        L.append(project(x1, brentq(lambda t: fence(x1, t), xs[k], xs[k + 1])))
L = np.array(L)
L = L[np.isfinite(L[:, 0])]
# outer border of their fence as a function of azimuth (their phi = 30 deg is our gamma = 0)
ours = [(g, 180 - fold_beta(g)) for g in np.arange(0, 30.01, 2.5)]
rows = []
for g, th in ours:
    phi = (g + 30) % 60
    m = np.abs(L[:, 1] - phi) < 0.6
    near = L[m, 0][np.argmin(np.abs(L[m, 0] - th))] if m.any() else np.nan
    rows.append((g, th, near))
with open(DATA / 'loehr_fence_check.csv', 'w', newline='') as f:
    w = csv.writer(f)
    w.writerow(['gamma_deg', 'theta_from_pole_this_model_deg', 'theta_Loehr_Eq8_nearest_deg'])
    for r in rows:
        w.writerow([f'{r[0]:.1f}', f'{r[1]:.3f}', f'{r[2]:.3f}'])
for r in rows:
    print(f'gamma {r[0]:5.1f}  this model {r[1]:7.3f}  Loehr Eq. 8 {r[2]:7.3f}')
print(f'Loehr Eq. 8 over the whole fence: theta from {L[:, 0].min():.3f} to {L[:, 0].max():.3f} deg')


# pitchfork on the mirror meridian gamma = 0 (closed conditions U_x = 0 and U_yy = 0 on y = 0)
def _pf(b):
    t = np.arctan(-2 / np.tan(b)) + np.pi
    return np.sin(2 * t - b) + np.cos(b) * np.sin(t) - 0.5 * np.sin(b) * np.cos(t)


b0 = brentq(_pf, np.radians(100), np.radians(125))
print(f'cusp vertex from the closed conditions: {180 - np.degrees(b0):.4f} deg = {1 - b0 / np.pi:.4f} pi '
      f'(Loehr text: 0.381 pi, residual there {_pf(np.pi * (1 - 0.381)):.4f}); '
      f'other vertex atan 2 = {np.arctan(2) / np.pi:.4f} pi (Loehr text: pi/3)')
print(f'vertices of this model: {ours[0][1]:.3f} (gamma = 0, cusp) and {ours[-1][1]:.3f} (gamma = 30); atan 2 = {np.degrees(np.arctan(2)):.3f}')
