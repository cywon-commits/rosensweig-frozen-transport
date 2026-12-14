"""Fig. 9 - (a) lens width vs second-harmonic weight eta, (b) dipolar threshold vs loop radius for several eta,
(c) orientation filter: response of a grain misoriented by theta to a loop of radius rho.

Results: w(eta) is non-monotonic (2.08 deg at eta=0, ~0 near eta=0.065, ~4 deg at 0.15, then a wide
non-pitchfork bistable band that merges into a ring near eta=0.25).  The best loop stays at rho = 30 deg for
every eta; moderate harmonics (eta ~ 0.06-0.1) raise the threshold to ~0.41.  The filter counts enclosed
lens centres: pass for theta < min(rho, 60-rho), block for rho < theta (rho <= 30), redirect (sum of two
nearest-neighbour vectors) for 60-rho < theta (rho > 30).  ~3 min.
"""
from _common import *
import numpy as np
import csv
from frt.model import A1, A2, A_LAT, coeffs, to_lattice, minima
from frt.transport import small_loop, transport
from frt.harmonics import HPat, lens_halfwidth_pitchfork, lens_halfwidth_counting

a = A_LAT
# (a) lens width
etas = np.round(np.arange(0, 0.141, 0.01), 3)
w_pitch = [lens_halfwidth_pitchfork(e) for e in etas]
etas_hi = (0.13, 0.14, 0.15, 0.16, 0.18, 0.2, 0.25)
w_count = [lens_halfwidth_counting(e) for e in etas_hi]
with open(DATA / 'lens_width_vs_eta.csv', 'w', newline='') as fh:
    w = csv.writer(fh); w.writerow(['eta', 'half_width_deg', 'method'])
    for e, v in zip(etas, w_pitch): w.writerow([e, round(v, 3), 'pitchfork'])
    for e, v in zip(etas_hi, w_count): w.writerow([e, v, 'counting'])
print('w(eta):', dict(zip(etas.tolist(), np.round(w_pitch, 2))), dict(zip(etas_hi, w_count)), flush=True)

# (b) linear dipolar threshold along loops, for several eta
R = np.array([i * A1 + j * A2 for i in range(-30, 31) for j in range(-30, 31) if (i, j) != (0, 0)])
R = R[np.hypot(R[:, 0], R[:, 1]) < 25 * a]
B = 2 * np.pi * np.linalg.inv(np.stack([A1, A2], 1)).T
qs = np.array([u1 * B[0] + u2 * B[1] for u1 in np.linspace(0, 1, 25, endpoint=False)
               for u2 in np.linspace(0, 1, 25, endpoint=False)])[1:]
cosqR = 1 - np.cos(qs @ R.T)


def phi_hess(n, A=1.0):
    r2 = (R ** 2).sum(1); r = np.sqrt(r2); s = R @ n
    t1 = (-3 * r ** -5 + 15 * s ** 2 * r ** -7)[:, None, None] * np.eye(2)
    t2 = (15 * r ** -7 - 105 * s ** 2 * r ** -9)[:, None, None] * np.einsum('ka,kb->kab', R, R)
    t3 = -6 * r[:, None, None] ** -5 * np.outer(n, n)[None]
    t4 = (30 * s * r ** -7)[:, None, None] * (np.einsum('a,kb->kab', n, R) + np.einsum('ka,b->kab', R, n))
    return A * (t1 + t2 + t3 + t4)


def track(pat, L, inner=60):
    sc = np.abs(pat.C(L[0])).max(); r = np.array([[0.3, 0.3]])
    for _ in range(3000):
        r = r - 0.2 * pat.grad(r, L[0]) / sc
    out = []
    for H in L:
        sc = np.abs(pat.C(H)).max()
        for _ in range(inner):
            r = r - 0.2 * pat.grad(r, H) / sc
        out.append(r[0].copy())
    return np.array(out)


radii = [6, 10, 15, 20, 25, 30, 35, 40, 45, 50]
lin = {}
for eta in (0.0, 0.065, 0.1, 0.15, 0.2):
    pat = HPat(eta); vals = []
    for rho in radii:
        L = small_loop(np.pi / 2, 0.0, np.radians(rho), T=300)
        tr = track(pat, np.concatenate([L, L]))[len(L):]
        lc = []
        for t in range(0, len(L), 3):
            H = L[t]; K = pat.hess(tr[t][None], H)[0]
            w_, V = np.linalg.eigh(K)
            if w_[0] <= 0:
                lc.append(0.0); continue
            D1 = np.einsum('kab,qk->qab', phi_hess(H[:2], A=a ** 3), cosqR)
            Kmh = V @ np.diag(w_ ** -0.5) @ V.T
            mu = np.linalg.eigvalsh(Kmh @ D1 @ Kmh)[:, 0].min()
            lc.append(-1 / mu if mu < 0 else np.inf)
        vals.append(max(0.0, min(lc)))
    lin[eta] = vals
    print('eta', eta, np.round(vals, 3), flush=True)
with open(DATA / 'loop_threshold_vs_eta.csv', 'w', newline='') as fh:
    w = csv.writer(fh); w.writerow(['radius_deg'] + [f'eta_{e}' for e in lin])
    for k, r in enumerate(radii):
        w.writerow([r] + [round(lin[e][k], 4) for e in lin])


# (c) orientation filter (first harmonic)
def grain_response(rho, theta, T=300, inner=40):
    L = small_loop(np.pi / 2, np.radians(-theta), np.radians(rho), T=T, sense=+1)
    mins = minima(coeffs(L[0], 1.0))
    r0 = np.array([m[0] * A1 + m[1] * A2 for m in mins])
    tr = transport(np.concatenate([L] * 3), r0, 1.0, inner=inner)
    d = np.concatenate([to_lattice(tr[2 * T - 1] - tr[T - 1]), to_lattice(tr[3 * T - 1] - tr[2 * T - 1])])
    v = sorted({tuple(np.round(x).astype(int)) for x in d})
    return 0 if v == [(0, 0)] else (1 if v == [(0, -1)] else 2)


rhos = [6, 12, 20, 25, 30, 35, 40, 45, 50]
ths = list(range(0, 31))
M = np.array([[grain_response(r, t) for r in rhos] for t in ths])
with open(DATA / 'orientation_filter.csv', 'w', newline='') as fh:
    w = csv.writer(fh); w.writerow(['theta_deg'] + [f'rho_{r}' for r in rhos])
    for t, row in zip(ths, M):
        w.writerow([t] + ['block pass redirect'.split()[c] for c in row])
print('filter done', flush=True)

# figure
from matplotlib.colors import ListedColormap
fig, ax = plt.subplots(1, 3, figsize=(7.6, 2.8), gridspec_kw=dict(width_ratios=[1, 1.05, 1.05]))
a_ = ax[0]
a_.plot(etas, w_pitch, 'o-', ms=2.5, color='#1f5fa8', lw=1.2, label='pitchfork lens (Hessian)')
a_.plot(etas_hi, w_count, 's-', ms=3, color='#C25E00', lw=1.2, label='bistable region (counting)')
a_.axhline(30, color='#6B6B6B', ls=':', lw=0.8); a_.text(0.005, 27.2, 'lenses merge into a band', fontsize=6.5, color='#6B6B6B')
a_.set_xlabel(r'second-harmonic weight $\eta$'); a_.set_ylabel(r'lens half-width $w$ (deg)')
a_.set_title('lens width vs harmonic content', fontsize=8); a_.set_ylim(-1, 32)
a_.legend(fontsize=6.5, loc='upper left', bbox_to_anchor=(0.0, 0.85), frameon=False)
a_ = ax[1]
colsE = {0.0: '#6B6B6B', 0.065: '#1f5fa8', 0.1: '#00a087', 0.15: '#E08A1E', 0.2: '#C0392B'}
for eta, vals in lin.items():
    a_.plot(radii, vals, 'o-', ms=2.5, lw=1.2, color=colsE[eta], label=fr'$\eta={eta:g}$')
a_.axvline(30, color='#999999', ls=':', lw=0.8)
a_.set_xlabel(r'loop radius $\rho$ (deg)'); a_.set_ylabel(r'linear threshold $\Lambda^*$')
a_.set_title(r'optimum stays at $\rho=30°$', fontsize=8); a_.set_ylim(0, 0.56)
a_.legend(fontsize=6.5, loc='upper center', frameon=False, ncol=3, columnspacing=0.8, handlelength=1.2)
a_ = ax[2]
cmap = ListedColormap(['#EEEEEE', '#9DB8D9', '#E8A87C'])
for j, r in enumerate(rhos):
    for t in ths:
        a_.add_patch(plt.Rectangle((r - 2, t - 0.5), 4, 1, color=cmap(M[t, j]), lw=0))
rr = np.linspace(0, 58, 100)
a_.plot(rr, np.minimum(rr, 30), color='#333333', lw=1)
a_.plot(rr, 60 - rr, color='#333333', lw=1, ls='--')
a_.text(13, 24, 'blocked', fontsize=7, color='#333333')
a_.text(18, 5, 'pass', fontsize=7, color='#1f3f6e')
a_.text(44.5, 26.5, 'redirect', fontsize=7, color='#7a3b12', ha='center')
a_.text(48.5, 13.5, r'$\theta=60°-\rho$', fontsize=6.5, rotation=-52)
a_.text(4.2, 12, r'$\theta=\rho$', fontsize=6.5, rotation=52)
a_.set_xlim(4, 52); a_.set_ylim(-0.5, 30.5)
a_.set_xlabel(r'loop radius $\rho$ (deg)'); a_.set_ylabel(r'grain misorientation $\theta$ (deg)')
a_.set_title('orientation filter: count enclosed lenses', fontsize=8)
fig.tight_layout()
for k, a_ in enumerate(ax):
    bb = a_.get_position()
    fig.text(bb.x0 - 0.065, bb.y1 + 0.03, 'abc'[k], fontweight='bold', fontsize=10)
fig.savefig(FIG / 'fig9_harmonics_and_filter.png', dpi=400)
plt.close(fig)
