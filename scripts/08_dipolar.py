"""Fig. 7 - induced dipolar interactions between colloids.

Moments lie along the drive H0; for a lens loop H0 is in plane along the lens azimuth, which by the
sigma_v T symmetry is perpendicular to the transport vector D.  Neighbours along D repel (factor +1),
the four at +-60 deg from D attract (factor -1.25).
(a) bulk: lockstep transport survives up to Lam ~ 0.1, then a finite-q (pairing) instability of the pinned
    lattice dimerizes the colloids along H0 and transport stops; linear threshold 0.080-0.132 along the loop.
(b) a dislocation sink nucleates the collapse at Lam = 0.1, below the bulk threshold.
Lam = U_dd(a) / U0.  ~20 min.
"""
from _common import *
import numpy as np
import csv
from scipy.spatial import cKDTree
from frt.model import A1, A2, A_LAT, G, coeffs, Pattern, gradU
from frt.transport import small_loop, transport
from frt.interact import populate_rect
from frt.dipolar import drive_dip

a = A_LAT
a2n = np.linalg.norm(A2)
perf = Pattern()
L0 = small_loop(np.pi / 2, 0.0, np.radians(6), T=200, sense=+1)       # lens at 0 deg, D = -a2
c0 = coeffs(L0[0], 1.0)
SITES = populate_rect(perf, c0, -7 * a, 7 * a, -7 * a, 7 * a, a / 5)
BIG = populate_rect(perf, c0, -20 * a, 20 * a, -30 * a, 20 * a, a / 5)
tree = cKDTree(BIG)
Dhat = -A2 / a2n
u = np.random.default_rng(3).random(len(SITES))

# ---------------- linear (phonon) instability of the pinned, fully occupied lattice
R = np.array([i * A1 + j * A2 for i in range(-30, 31) for j in range(-30, 31) if (i, j) != (0, 0)])
R = R[np.hypot(R[:, 0], R[:, 1]) < 25 * a]


def phi_hess(n, A=1.0):
    r2 = (R ** 2).sum(1); r = np.sqrt(r2); s = R @ n
    t1 = (-3 * r ** -5 + 15 * s ** 2 * r ** -7)[:, None, None] * np.eye(2)
    t2 = (15 * r ** -7 - 105 * s ** 2 * r ** -9)[:, None, None] * np.einsum('ka,kb->kab', R, R)
    t3 = -6 * r[:, None, None] ** -5 * np.outer(n, n)[None]
    t4 = (30 * s * r ** -7)[:, None, None] * (np.einsum('a,kb->kab', n, R) + np.einsum('ka,b->kab', R, n))
    return A * (t1 + t2 + t3 + t4)


B = 2 * np.pi * np.linalg.inv(np.stack([A1, A2], 1)).T
qs = np.array([u1 * B[0] + u2 * B[1] for u1 in np.linspace(0, 1, 25, endpoint=False)
               for u2 in np.linspace(0, 1, 25, endpoint=False)])[1:]
r0 = np.array([[0.3, 0.3]]); c = coeffs(L0[0], 1.0)
for _ in range(3000):
    r0 = r0 - 0.25 * gradU(r0, c) / np.abs(c).max()
traj = transport(L0, r0, 1.0)[:, 0]
lc_t = []
for t in range(0, len(L0), 2):
    H = L0[t]; c = coeffs(H, 1.0); U0 = np.abs(c).max(); th = traj[t] @ G.T
    K = np.einsum('i,ia,ib->ab', np.real(c * np.exp(-1j * th)), G, G) / U0
    D1 = np.einsum('kab,qk->qab', phi_hess((H / np.linalg.norm(H))[:2], A=a ** 3), 1 - np.cos(qs @ R.T))
    w, V = np.linalg.eigh(K); Kmh = V @ np.diag(w ** -0.5) @ V.T
    mu = np.linalg.eigvalsh(Kmh @ D1 @ Kmh)[:, 0].min()
    lc_t.append(-1 / mu if mu < 0 else np.inf)
lc_t = np.array(lc_t)
with open(DATA / 'dipolar_threshold_along_loop.csv', 'w', newline='') as fh:
    w = csv.writer(fh); w.writerow(['loop_step', 'Lambda_c_linear'])
    for k, v in enumerate(lc_t):
        w.writerow([2 * k, round(float(v), 5)])
print('linear threshold along loop: min', lc_t.min().round(4), 'max', lc_t.max().round(4), flush=True)

# ---------------- bulk transport vs Lambda
bulk = {}
for f in (1.0, 0.5):
    lams = (0.0, 0.05, 0.1, 0.125, 0.15, 0.175, 0.2, 0.4) if f == 1.0 else (0.0, 0.05, 0.1, 0.2, 0.4)
    for lam in lams:
        P = SITES[u < f].copy(); snaps = [P.copy()]
        for k in range(8):
            P = drive_dip(perf, L0, P, lam, 0.6 * a); snaps.append(P.copy())
        S = np.array(snaps)
        if f == 1.0 and lam == 0.2:
            np.save(CACHE / 'dip_bulk_f1_L0.2.npy', S)
        disp = ((S[-1] - S[-5]) @ Dhat) / (4 * a2n)
        interior = np.hypot(S[-5][:, 0], S[-5][:, 1]) < 4 * a
        d_off, _ = tree.query(S[-1]); nn, _ = cKDTree(S[-1]).query(S[-1], k=2)
        bulk[(f, lam)] = (float(disp[interior].mean()), float((d_off > 0.3 * a).mean()), float((nn[:, 1] < 0.8 * a).mean()))
        print('bulk', f, lam, bulk[(f, lam)], flush=True)
with open(DATA / 'dipolar_bulk.csv', 'w', newline='') as fh:
    w = csv.writer(fh); w.writerow(['f', 'Lambda', 'transport_per_loop_over_D', 'off_site_fraction', 'close_contact_fraction'])
    for (f, lam), v in bulk.items():
        w.writerow([f, lam, *[round(x, 4) for x in v]])

# ---------------- dislocation sink with dipoles
disl = Pattern(b=A1, rc=(0.0, 0.0), xi=1.5)
Ls = small_loop(np.pi / 2, 0.0, np.radians(6), T=200, sense=-1)
SD = populate_rect(disl, coeffs(Ls[0], 1.0), -8 * a, 8 * a, -30 * a, 6 * a, a / 5)
clog = {}
for lam in (0.0, 0.05, 0.1):
    P = SD.copy(); snaps = [P.copy()]
    for k in range(20):
        P = drive_dip(disl, Ls, P, lam, 0.6 * a); snaps.append(P.copy())
    S = np.array(snaps)
    if lam == 0.1:
        np.save(CACHE / 'dip_clog_L0.1.npy', S)
    steps = np.linalg.norm(S[1:] - S[:-1], axis=2) / a2n
    tot = []
    for t in range(1, len(S)):
        X = S[t]; inc = np.hypot(X[:, 0], X[:, 1]) < a
        col = (steps[t - 1] < 0.5) & ~inc & (np.abs(X[:, 0]) < a) & (X[:, 1] < -0.5 * a)
        tot.append(int(col.sum() + inc.sum()))
    clog[lam] = np.array(tot)
    print('clog', lam, tot[::4], flush=True)
with open(DATA / 'dipolar_clog.csv', 'w', newline='') as fh:
    w = csv.writer(fh); w.writerow(['loop'] + [f'Lambda_{l}' for l in clog])
    for k in range(20):
        w.writerow([k + 1] + [int(clog[l][k]) for l in clog])

# ---------------- figure (drawn from the files just written)
import runpy
runpy.run_path(str(ROOT / 'scripts' / '08b_plot_dipolar.py'), run_name='__main__')
