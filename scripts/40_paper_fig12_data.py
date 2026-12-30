"""Data for Fig. 1 of the paper (and the lens borders used in Fig. 2).

(1) Borders of the two-minima regions in control space, from the fold conditions grad U = 0, det Hessian = 0:
    the cap of the remanent pattern (rho = 0) and the lenses on the symmetric latitude for rho = 1.2 and rho = inf
    (kappa = 1).  -> data/paper_borders.csv
(2) A coarse count of minima over the whole sphere for the same three cases, as a check that nothing else is
    bistable.  -> data/paper_minima_count.csv
~2 min.  The trajectories of Fig. 2 are in scripts/41_paper_trajectories.py.
"""
from _common import *
import csv
import numpy as np
from scipy.optimize import fsolve, brentq
from frt.model import G, A1, A2, coeffs, hvec, gradU, minima, count_minima, lam_of_rho, to_lattice
from frt.transport import small_loop, great_circle, transport
from frt.lens import beta_star, gamma_c

rng = np.random.default_rng(1)


def fold_eqs(x, gam, lam, kappa):
    c = coeffs(hvec(x[2], gam), lam, kappa)
    z = c * np.exp(-1j * (G @ x[:2]))
    g = (-np.imag(z)) @ G
    Hm = np.einsum('i,ij,il->jl', np.real(z), G, G)
    return [g[0], g[1], np.linalg.det(Hm)]


def polish(x0, gam, lam, kappa):
    x, info, ier, _ = fsolve(fold_eqs, x0, args=(gam, lam, kappa), full_output=True, xtol=1e-13)
    return x, np.max(np.abs(fold_eqs(x, gam, lam, kappa)))


# ---------------------------------------------------------------- (1a) cap of the remanent pattern
def cap_border(gam_deg, ntry=600):
    gam = np.radians(gam_deg)
    best = None
    for _ in range(ntry):
        x0 = np.r_[rng.uniform(-8, 8, 2), np.radians(rng.uniform(95, 175))]
        x, res = polish(x0, gam, 0.0, 1.0)
        b = np.degrees(x[2])
        if res < 1e-9 and 90 < b < 180 and (best is None or b < best):
            best = b
    return best


rows = []
for g in np.r_[np.arange(0, 1.0, 0.1), np.arange(1.0, 29.0, 0.5), np.arange(29.0, 30.001, 0.1)]:
    rows.append(('cap', 0.0, round(float(g), 3), cap_border(g), np.nan))


# ---------------------------------------------------------------- (1b) lenses
def lens_border(rho, kappa=1.0, npts=40):
    """fold lines that bound the lens centred at gamma = 0: on each meridian, the folds from random starts
    (exactly one on either side of the symmetric latitude inside the lens)"""
    lam = 1.0 if np.isinf(rho) else lam_of_rho(rho)
    bs = np.pi / 2 if np.isinf(rho) else beta_star(rho, kappa)
    gc = gamma_c(0.0 if np.isinf(rho) else abs(np.cos(bs)))
    out = []
    for g in np.linspace(-gc, gc, 2 * npts + 1)[1:-1]:
        below, above = [], []
        for n in range(1500):
            x, res = polish(np.r_[rng.uniform(-8, 8, 2), bs + np.radians(rng.uniform(-25, 25))], np.radians(g), lam, kappa)
            if res < 1e-10 and 1e-7 < abs(x[2] - bs) < np.radians(25):
                (below if x[2] < bs else above).append(np.degrees(x[2]))
            if n >= 150 and len(below) >= 3 and len(above) >= 3:
                break
        assert below and above and np.ptp(below) < 1e-4 and np.ptp(above) < 1e-4, (rho, g, sorted(set(np.round(below + above, 3))))
        out.append((g, float(np.mean(below)), float(np.mean(above))))
    return np.degrees(bs), gc, out


for rho in (1.2, np.inf):
    bs, gc, out = lens_border(rho)
    print(f'rho = {rho}: beta* = {bs:.3f} deg, gamma_c = {gc:.3f} deg, largest thickness = {max(o[2] - o[1] for o in out):.4f} deg '
          f'(below/above the latitude: {max(bs - o[1] for o in out):.4f}, {max(o[2] - bs for o in out):.4f})')
    rows.append(('lens', rho, -gc, bs, bs))
    rows += [('lens', rho, g, lo, hi) for g, lo, hi in out]
    rows.append(('lens', rho, gc, bs, bs))
with open(DATA / 'paper_borders.csv', 'w', newline='') as f:
    w = csv.writer(f)
    w.writerow(['object', 'rho', 'azimuth_from_centre_deg', 'beta_low_deg', 'beta_high_deg'])
    for o, rho, g, lo, hi in rows:
        w.writerow([o, rho, f'{g:.4f}', f'{lo:.4f}', '' if np.isnan(hi) else f'{hi:.4f}'])
cap = np.array([(r[2], r[3]) for r in rows if r[0] == 'cap'])
print(f'cap: border at gamma = 0: {cap[0, 1]:.3f} deg, at 30: {cap[-1, 1]:.3f}, largest beta {cap[:, 1].max():.3f} at gamma = {cap[np.argmax(cap[:, 1]), 0]:.1f}')

# ---------------------------------------------------------------- (2) coarse count over the sphere
B, Gm = np.meshgrid(np.arange(1.0, 180.0, 1.0), np.arange(0.5, 60.0, 1.0), indexing='ij')
with open(DATA / 'paper_minima_count.csv', 'w', newline='') as f:
    w = csv.writer(f)
    w.writerow(['rho', 'beta_deg', 'gamma_deg', 'n_minima'])
    for rho in (0.0, 1.2, np.inf):
        lam = 1.0 if np.isinf(rho) else lam_of_rho(rho)
        cnt = count_minima(coeffs(hvec(np.radians(B.ravel()), np.radians(Gm.ravel())), lam, 1.0), n=96, iters=600).reshape(B.shape)
        for b, g, n in zip(B.ravel(), Gm.ravel(), cnt.ravel()):
            w.writerow([rho, b, g, n])
        two = cnt >= 2
        print(f'rho = {rho}: directions with two or more minima on the 1-deg grid: {two.sum()} of {two.size}; '
              f'beta range {B[two].min() if two.any() else None} .. {B[two].max() if two.any() else None}; max count {cnt.max()}')
