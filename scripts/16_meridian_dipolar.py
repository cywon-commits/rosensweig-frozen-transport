"""Dipolar tolerance of the meridian loop (5.12) compared with circle loops (5.7).

Same linear (phonon) threshold as script 09: along the loop, the smallest Lambda at which the lattice
Hessian K + Lambda D_dd(q) loses positivity, with the dipolar scale fixed (U0dd = 1).  The pinning argument
says the loop is as tolerant as its closest approach to a lens: rho to its own and 60 - rho to the next,
the same for both loop shapes.  Plus overdamped full-occupancy runs (lock-step fraction, as script 09).
~10 min.
"""
from _common import *
import numpy as np
import csv
from frt.model import A1, A2, A_LAT, G, coeffs, Pattern, gradU
from frt.transport import small_loop, rect_loop, transport
from frt.interact import populate_rect
from frt.dipolar import drive_dip

a = A_LAT
a2n = np.linalg.norm(A2)
perf = Pattern()
Dhat = -A2 / a2n
R = np.array([i * A1 + j * A2 for i in range(-30, 31) for j in range(-30, 31) if (i, j) != (0, 0)])
R = R[np.hypot(R[:, 0], R[:, 1]) < 25 * a]
Bq = 2 * np.pi * np.linalg.inv(np.stack([A1, A2], 1)).T
qs = np.array([u1 * Bq[0] + u2 * Bq[1] for u1 in np.linspace(0, 1, 25, endpoint=False)
               for u2 in np.linspace(0, 1, 25, endpoint=False)])[1:]
cosqR = 1 - np.cos(qs @ R.T)
lens_dirs = np.array([[np.cos(np.radians(g)), np.sin(np.radians(g)), 0.0] for g in range(0, 360, 60)])


def phi_hess(n, A=1.0):
    r2 = (R ** 2).sum(1); r = np.sqrt(r2); s = R @ n
    t1 = (-3 * r ** -5 + 15 * s ** 2 * r ** -7)[:, None, None] * np.eye(2)
    t2 = (15 * r ** -7 - 105 * s ** 2 * r ** -9)[:, None, None] * np.einsum('ka,kb->kab', R, R)
    t3 = -6 * r[:, None, None] ** -5 * np.outer(n, n)[None]
    t4 = (30 * s * r ** -7)[:, None, None] * (np.einsum('a,kb->kab', n, R) + np.einsum('ka,b->kab', R, n))
    return A * (t1 + t2 + t3 + t4)


def along_loop(L, step=2):
    c = coeffs(L[0], 1.0); r0 = np.array([[0.3, 0.3]])
    for _ in range(3000):
        r0 = r0 - 0.25 * gradU(r0, c) / np.abs(c).max()
    traj = transport(L, r0, 1.0)[:, 0]
    lc, dl = [], []
    for t in range(0, len(L), step):
        H = L[t]; c = coeffs(H, 1.0); th = traj[t] @ G.T
        K = np.einsum('i,ia,ib->ab', np.real(c * np.exp(-1j * th)), G, G)
        D1 = np.einsum('kab,qk->qab', phi_hess(H[:2], A=a ** 3), cosqR)
        w, V = np.linalg.eigh(K); Kmh = V @ np.diag(w ** -0.5) @ V.T
        mu = np.linalg.eigvalsh(Kmh @ D1 @ Kmh)[:, 0].min()
        lc.append(-1 / mu if mu < 0 else np.inf)
        dl.append(np.degrees(np.arccos(np.clip(lens_dirs @ H, -1, 1))).min())
    return np.array(lc), np.array(dl)


rows = []
for rho in (20, 30):
    for kind, L in [('circle', small_loop(np.pi / 2, 0.0, np.radians(rho), T=300)),
                    ('meridian B=15', rect_loop(np.pi / 2, 0.0, np.radians(rho), np.radians(15), T=300)),
                    ('meridian B=20', rect_loop(np.pi / 2, 0.0, np.radians(rho), np.radians(20), T=300))]:
        lc, dl = along_loop(L)
        rows.append([rho, kind, round(float(lc.min()), 4), round(float(dl.min()), 2)])
        print(rows[-1], flush=True)
with open(DATA / 'meridian_dipolar_threshold.csv', 'w', newline='') as fh:
    w = csv.writer(fh); w.writerow(['radius_deg', 'loop', 'Lambda_c_min_along_loop', 'closest_approach_to_a_lens_deg'])
    w.writerows(rows)

eff = []
for rho, lams in ((20, (0.2, 0.3)), (30, (0.3, 0.35))):
    L = rect_loop(np.pi / 2, 0.0, np.radians(rho), np.radians(20), T=300, sense=+1)
    S0 = populate_rect(perf, coeffs(L[0], 1.0), -5 * a, 5 * a, -5 * a, 5 * a, a / 5)
    for lam in lams:
        P = S0.copy(); snaps = [P.copy()]
        for k in range(6):
            P = drive_dip(perf, L, P, lam, 0.6 * a, U0dd=1.0); snaps.append(P.copy())
        S = np.array(snaps)
        disp = ((S[-1] - S[-4]) @ Dhat) / (3 * a2n)
        interior = np.hypot(S[-4][:, 0], S[-4][:, 1]) < 3 * a
        eff.append([rho, lam, round(float(np.mean(np.abs(disp[interior] - 1) < 0.05)), 3)])
        print('meridian lock-step', eff[-1], flush=True)
with open(DATA / 'meridian_dipolar_lockstep.csv', 'w', newline='') as fh:
    w = csv.writer(fh); w.writerow(['radius_deg', 'Lambda', 'fraction_moving_exactly_one_step_B20'])
    w.writerows(eff)
