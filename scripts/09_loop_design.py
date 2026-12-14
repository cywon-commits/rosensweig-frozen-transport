"""Fig. 8 - designing the field loop against dipolar collapse.

Lens loops of angular radius rho around the lens direction all transport one nearest-neighbour vector
for rho < 60 deg - gamma_c.  Two effects compete:
  * dipolar averaging: <h h> over a circle of radius rho is isotropic at the magic angle 54.7 deg, so the
    loop-averaged interaction vanishes there;
  * pinning: the trap stiffness falls linearly with the angle delta to the nearest lens, k_min ~ U0 G^2 delta.
In the adiabatic (overdamped) regime the second wins: the threshold is the minimum along the loop of the
linear (phonon) threshold, maximal midway between lenses (rho = 30 deg, Lam* ~ 0.3 vs 0.1 for small loops).
Dipolar scale fixed (U0dd = 1).  ~15 min.
"""
from _common import *
import numpy as np
import csv
from frt.model import A1, A2, A_LAT, G, coeffs, Pattern, gradU, to_lattice
from frt.transport import small_loop, transport
from frt.interact import populate_rect
from frt.dipolar import drive_dip

a = A_LAT
a2n = np.linalg.norm(A2)
RHO_M = np.degrees(np.arccos(1 / np.sqrt(3)))
perf = Pattern()
Dhat = -A2 / a2n

R = np.array([i * A1 + j * A2 for i in range(-30, 31) for j in range(-30, 31) if (i, j) != (0, 0)])
R = R[np.hypot(R[:, 0], R[:, 1]) < 25 * a]
B = 2 * np.pi * np.linalg.inv(np.stack([A1, A2], 1)).T
qs = np.array([u1 * B[0] + u2 * B[1] for u1 in np.linspace(0, 1, 25, endpoint=False)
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
    """linear threshold, pinning stiffness and angle to nearest lens along a loop"""
    c = coeffs(L[0], 1.0); r0 = np.array([[0.3, 0.3]])
    for _ in range(3000):
        r0 = r0 - 0.25 * gradU(r0, c) / np.abs(c).max()
    traj = transport(L, r0, 1.0)[:, 0]
    lc, km, dl = [], [], []
    for t in range(0, len(L), step):
        H = L[t]; c = coeffs(H, 1.0); th = traj[t] @ G.T
        K = np.einsum('i,ia,ib->ab', np.real(c * np.exp(-1j * th)), G, G)
        D1 = np.einsum('kab,qk->qab', phi_hess(H[:2], A=a ** 3), cosqR)
        w, V = np.linalg.eigh(K); Kmh = V @ np.diag(w ** -0.5) @ V.T
        mu = np.linalg.eigvalsh(Kmh @ D1 @ Kmh)[:, 0].min()
        lc.append(-1 / mu if mu < 0 else np.inf); km.append(w.min())
        dl.append(np.degrees(np.arccos(np.clip(lens_dirs @ H, -1, 1))).min())
    return np.array(lc), np.array(km), np.array(dl)


# linear threshold vs radius, and stiffness vs angle to nearest lens
radii = np.array([4, 6, 8, 12, 16, 20, 25, 30, 35, 40, 45, 50, RHO_M])
static_min, alld, allk = [], [], []
for r in radii:
    lc, km, dl = along_loop(small_loop(np.pi / 2, 0.0, np.radians(r), T=300))
    static_min.append(lc.min())
    if r in (6, 20, 35, 45, RHO_M):
        alld.append(dl); allk.append(km)
static_min = np.array(static_min)
alld = np.concatenate(alld); allk = np.concatenate(allk)
sel = alld < 30
slope = np.sum(allk[sel] * np.radians(alld[sel])) / np.sum(np.radians(alld[sel]) ** 2)
print('static min vs radius', dict(zip(np.round(radii, 1), np.round(static_min, 3))), ' stiffness slope', round(slope, 3), flush=True)
with open(DATA / 'loop_design_linear_threshold.csv', 'w', newline='') as fh:
    w = csv.writer(fh); w.writerow(['radius_deg', 'Lambda_c_min_along_loop'])
    for r, v in zip(radii, static_min):
        w.writerow([round(float(r), 3), round(float(v), 4)])

# overdamped simulations at full occupancy
eff = {}
for r, lams in ((6, (0.1, 0.125)), (20, (0.2, 0.3)), (30, (0.3, 0.35)), (35, (0.3, 0.4)), (45, (0.2, 0.3)), (RHO_M, (0.2, 0.3))):
    L = small_loop(np.pi / 2, 0.0, np.radians(r), T=300, sense=+1)
    S0 = populate_rect(perf, coeffs(L[0], 1.0), -5 * a, 5 * a, -5 * a, 5 * a, a / 5)
    for lam in lams:
        P = S0.copy(); snaps = [P.copy()]
        for k in range(6):
            P = drive_dip(perf, L, P, lam, 0.6 * a, U0dd=1.0); snaps.append(P.copy())
        S = np.array(snaps)
        disp = ((S[-1] - S[-4]) @ Dhat) / (3 * a2n)
        interior = np.hypot(S[-4][:, 0], S[-4][:, 1]) < 3 * a
        eff[(r, lam)] = float(np.mean(np.abs(disp[interior] - 1) < 0.05))
        print('radius', round(r, 1), 'Lam', lam, 'exact-step fraction', eff[(r, lam)], flush=True)
with open(DATA / 'loop_design_lockstep.csv', 'w', newline='') as fh:
    w = csv.writer(fh); w.writerow(['radius_deg', 'Lambda', 'fraction_moving_exactly_one_step'])
    for (r, lam), v in eff.items():
        w.writerow([round(float(r), 3), lam, round(v, 3)])

# figure
fig, ax = plt.subplots(1, 3, figsize=(7.6, 2.8), gridspec_kw=dict(width_ratios=[1.05, 1, 1.15]))
a_ = ax[0]
for g in (-120, -60, 0, 60, 120):
    a_.plot(g, 90, 'D', color='#C0392B', ms=4)
cols = {6: '#9DB8D9', 20: '#6A9AD0', 30: '#1f5fa8', 45: '#E08A1E', RHO_M: '#C25E00'}
for r, col in cols.items():
    L = small_loop(np.pi / 2, 0.0, np.radians(r), T=400)
    a_.plot(np.degrees(np.arctan2(L[:, 1], L[:, 0])), np.degrees(np.arccos(L[:, 2])), color=col, lw=1.3)
    if r > 10:
        a_.text(0, 90 - r - 1.5, f'{r:.3g}°', fontsize=6.5, color=col, ha='center', va='bottom', bbox=dict(fc='white', ec='none', pad=0.2))
a_.set_xlim(-130, 130); a_.set_ylim(180, 0)
a_.set_xlabel(r'field azimuth $\gamma$ (deg)'); a_.set_ylabel(r'field polar angle $\beta$ (deg)')
a_.set_title(r'loops of radius $\rho$ (◆ lenses)', fontsize=8)
a_ = ax[1]
a_.scatter(alld, allk, s=3, color='#1f5fa8', lw=0, alpha=0.5)
xx = np.linspace(0, 32, 50); a_.plot(xx, slope * np.radians(xx), color='#333333', lw=1)
a_.text(3, 0.66, r'$k_{min}\approx U_0G^2\,\delta$', fontsize=7)
a_.set_xlim(0, 32); a_.set_ylim(0, 0.75)
a_.set_xlabel(r'angle to nearest lens $\delta$ (deg)'); a_.set_ylabel(r'pinning stiffness $k_{min}/U_0G^2$')
a_.set_title('lenses soften the trap', fontsize=8)
a_ = ax[2]
a_.plot(radii, static_min, '-', color='#333333', lw=1.2, label='linear threshold (min along loop)')
for r in sorted({r for (r, _) in eff}):
    lo, hi = [l for (rr, l) in eff if rr == r]
    a_.plot([r, r], [lo, hi], color='#C0392B', lw=3, solid_capstyle='butt')
a_.plot([], [], color='#C0392B', lw=3, label='simulation: lockstep lost between')
a_.axvline(RHO_M, color='#6B6B6B', ls='--', lw=0.8)
a_.text(RHO_M - 1, 0.02, 'magic\nangle', fontsize=7, color='#6B6B6B', ha='right', va='bottom')
a_.set_xlabel(r'loop radius $\rho$ (deg)'); a_.set_ylabel(r'dipolar threshold $\Lambda^*$')
a_.set_title('best loop: midway between lenses', fontsize=8)
a_.set_xlim(0, 58); a_.set_ylim(0, 0.52)
a_.legend(fontsize=6.5, loc='upper left', frameon=False)
fig.tight_layout()
for k, a_ in enumerate(ax):
    bb = a_.get_position()
    fig.text(bb.x0 - 0.06, bb.y1 + 0.03, 'abc'[k], fontweight='bold', fontsize=10)
fig.savefig(FIG / 'fig8_loop_design.png', dpi=400)
plt.close(fig)
