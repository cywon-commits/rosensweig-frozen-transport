"""H* as a cusp of the core potential, solved directly, and its law in the channel coordinate kappa.

Model core (frt.model.Pattern, b = a1, n = (1, 0, -1), amplitude tanh(r / xi)), core at rc = x a1 + psi G2hat.
Cusp of the trap landscape in control space (az, el):  grad U = 0, det Hess = 0, n . grad(det Hess) = 0 (n = null vector).
Channel coordinate (rows = valleys of wave 1, exact in the valley approximation):
    kappa(H) = c2 + conj(c3) conj(c1) / |c1|,   V_row(t) = -Re[kappa e^{-it}],  t = phase of wave 2;
kappa = 0 at the lens, kappa ~ sqrt3 dgamma - (3/2) i dbeta near it.
Usage: python 33_core_cusp.py   (~2 min)
"""
from _common import *
import numpy as np, csv, sympy as sp
from scipy.optimize import least_squares
from frt.model import A1, G, A_LAT

a = A_LAT
X, Y, az, el, xs, ps, xi = sp.symbols('X Y az el x psi xi', real=True)
Hv = sp.Matrix([sp.cos(el) * sp.cos(az), sp.cos(el) * sp.sin(az), sp.sin(el)])
rc = xs * sp.Matrix(A1) + ps * sp.Matrix(G[1])
r = sp.sqrt(X ** 2 + Y ** 2); phi = sp.atan2(Y, X); T = sp.tanh(r / xi)
U = 0
for Gi, n in zip(G, (1, 0, -1)):
    ai = Hv[0] * Gi[0] + Hv[1] * Gi[1]; z = Hv[2]
    th = Gi[0] * (X + rc[0]) + Gi[1] * (Y + rc[1]) + n * phi
    U += -(T if n else 1) * ((z ** 2 - ai ** 2) * sp.cos(th) + 2 * z * ai * sp.sin(th))
Ux, Uy = sp.diff(U, X), sp.diff(U, Y)
Uxx, Uxy, Uyy = sp.diff(Ux, X), sp.diff(Ux, Y), sp.diff(Uy, Y)
det = Uxx * Uyy - Uxy ** 2
dX, dY = sp.diff(det, X), sp.diff(det, Y)
args = (X, Y, az, el, xs, ps, xi)
F = sp.lambdify(args, [Ux, Uy, det, Uyy * dX - Uxy * dY, -Uxy * dX + Uxx * dY, Uxx + Uyy], cse=True)


def eqs(p, x, psi, xi_):
    return F(*p, x, psi, xi_)[:5]          # five consistent equations (both forms of the cusp condition)


def solve(p0, x, psi, xi_):
    s = least_squares(lambda p: eqs(p, x, psi, xi_), p0, xtol=1e-13, ftol=1e-13, gtol=1e-13)
    return s.x, float(np.abs(s.fun).max()), F(*s.x, x, psi, xi_)[5]


def kappa(az_, el_):
    H = np.array([np.cos(el_) * np.cos(az_), np.cos(el_) * np.sin(az_), np.sin(el_)])
    c = (H[2] + 1j * (G @ H[:2])) ** 2
    return c[1] + np.conj(c[2]) * np.conj(c[0]) / abs(c[0])


def lens_distance(az_, el_):
    return np.degrees(np.arccos(np.clip(np.cos(el_) * np.cos(az_), -1, 1)))


def triangulate():
    """H* from the five opening radii of script 33b (point model); returns rows (psi4, az, el, max residual, radius of the centred loop)"""
    R = list(csv.DictReader(open(DATA / 'hstar_vs_psi.csv'))); out = []
    for p in sorted({float(r['psi4']) for r in R}):
        q = [r for r in R if float(r['psi4']) == p]
        cen = np.array([[float(r['centre_gamma_deg']), float(r['centre_elevation_deg'])] for r in q]); rr = np.array([float(r['opening_radius_deg']) for r in q])
        ok = np.isfinite(rr); best = None
        for g0 in ((0, 20), (0, -20), (20, 0), (-20, 0)):
            s = least_squares(lambda h: np.hypot(*(cen[ok] - h).T) - rr[ok], g0)
            best = s if best is None or s.cost < best.cost else best
        out.append((p, *best.x, float(np.abs(best.fun).max()), rr[0]))
    return np.array(out)


def nearest_cusp(psi, xi_, h_deg, n=80, seed=0):
    """min-type cusp (trace > 0) of the core at x = 1/6 nearest to the control point h_deg, or None"""
    rng = np.random.default_rng(seed); best = None
    for _ in range(n):
        p0 = [*(rng.uniform(-0.5, 0.5, 2) * a), *np.radians(np.array(h_deg) + rng.uniform(-4, 4, 2))]
        p, res, tr = solve(p0, 1 / 6, psi, xi_)
        d = float(np.hypot(*(np.degrees(p[2:]) - h_deg)))
        if res < 1e-9 and tr > 0 and (best is None or d < best[0]):
            best = (d, p)
    return best


def cusp_branch(p, xi_, psis):
    out = []
    for psi in psis:
        q, res, tr = solve(p, 1 / 6, psi, xi_)
        if res > 1e-8 or (out and np.linalg.norm(q - p) > 1.0):
            break
        p = q; out.append((psi, *np.degrees(p[2:]), *(p[:2] / a), tr, lens_distance(*p[2:])))
    return np.array(out)


if __name__ == '__main__':
    # (1) the two relaxed cores of script 29/30
    for nm, psi, xi_, h in (('eps = 0.1', 2.70, 2.2, (-3.1, 23.2)), ('eps = 0.3', 5.48, 2.9, (7.4, -27.3))):
        c = nearest_cusp(psi, xi_, h, n=200)
        print(nm, 'measured H*', h, 'nearest min-type cusp:', None if c is None or c[0] > 3 else
              (np.round(np.degrees(c[1][2:]), 2), 'distance from lens', round(lens_distance(*c[1][2:]), 2)))
    # (2) the two cusp branches at xi = 2.5 followed in the climb phase (psi unwrapped; psi4 = psi mod 4 pi)
    wrap = lambda p: (p + 2 * np.pi) % (4 * np.pi) - 2 * np.pi
    c = nearest_cusp(5.236, 2.5, (5.9, -29.7), n=200)[1]
    B1 = np.concatenate([cusp_branch(c, 2.5, np.arange(5.236, 2.99, -0.02))[::-1], cusp_branch(c, 2.5, np.arange(5.256, 10.01, 0.02))])
    c = nearest_cusp(-0.5236, 2.5, (3.13, -17.0), n=200)[1]
    B2 = np.concatenate([cusp_branch(c, 2.5, np.arange(-0.5236, -3.01, -0.02))[::-1], cusp_branch(c, 2.5, np.arange(-0.5036, 3.01, 0.02))])
    with open(DATA / 'core_cusp_branch.csv', 'w', newline='') as fh:
        w = csv.writer(fh); w.writerow(['branch', 'psi_unwrapped', 'cusp_gamma_deg', 'cusp_elevation_deg', 'trap_x_over_a', 'trap_y_over_a', 'transverse_curvature', 'distance_from_lens_deg'])
        for nm, B in ((1, B1), (2, B2)):
            w.writerows([nm, *np.round(r, 4)] for r in B)
    print('branch 1 psi', B1[0, 0], B1[-1, 0], 'distance', B1[:, 6].min(), B1[:, 6].max(), ' branch 2 psi', B2[0, 0], B2[-1, 0], 'distance', B2[:, 6].min(), B2[:, 6].max())
    # (3) measured H*: descending segments (opening radius falls with psi) against the cusp branches; channel coordinate
    Hs = triangulate(); rows = []; r0 = Hs[:, 4]; slope = np.roll(r0, -1) - np.roll(r0, 1)
    for (psi, az_, el_, res, rc_), sl in zip(Hs, slope):
        cand = [B[np.argmin(np.abs(wrap(B[:, 0] - psi)))] for B in (B1, B2)]
        cand = [b for b in cand if abs(wrap(b[0] - psi)) < 0.011]
        dc = min([abs(b[6] - rc_) for b in cand], default=np.nan)
        k = kappa(np.radians(az_), np.radians(el_))
        rows.append([round(psi, 4), round(az_, 2), round(el_, 2), round(res, 2), round(rc_, 2), 'cusp' if sl < 0 else 'fold',
                     '' if np.isnan(dc) else round(dc, 2), round(abs(k), 3), round(float((np.angle(k) - psi + np.pi) % (2 * np.pi) - np.pi), 3)])
        print(rows[-1], flush=True)
    with open(DATA / 'hstar_vs_psi_fit.csv', 'w', newline='') as fh:
        w = csv.writer(fh); w.writerow(['psi4', 'Hstar_gamma_deg', 'Hstar_elevation_deg', 'point_model_max_residual_deg', 'opening_radius_centred_deg',
                                        'segment', 'abs_difference_to_cusp_distance_deg', 'abs_kappa', 'arg_kappa_minus_psi'])
        w.writerows(rows)
    ph = np.array([r[8] for r in rows if r[5] == 'fold']); phm = float(np.angle(np.mean(np.exp(1j * ph))))
    print('fold segments: arg kappa - psi =', round(phm, 2), '+-', round(float(np.std(np.angle(np.exp(1j * (ph - phm))))), 2), 'n', len(ph))
    dd = np.array([(r[4], r[6]) for r in rows if r[5] == 'cusp' and r[6] != '']); print('cusp segments: |opening radius - cusp distance|', dd.tolist())

    fig, ax = plt.subplots(1, 3, figsize=(7.4, 2.6), gridspec_kw=dict(width_ratios=[1, 1.15, 1.15]))
    col = {'cusp': '#1f5fa8', 'fold': '#E08A1E'}; mk = {'cusp': 'o', 'fold': '^'}
    lab = {'cusp': 'radius falls with $\\psi$', 'fold': 'radius rises with $\\psi$'}
    for B in (B1, B2):
        ax[0].plot(B[:, 1], B[:, 2], '-', color='#1f5fa8', lw=1.0)
        bw = wrap(B[:, 0]); o = np.argsort(bw); cut = np.nonzero(np.diff(bw[o]) > 0.1)[0]
        for seg in np.split(o, cut + 1):
            ax[1].plot(bw[seg], B[seg, 6], '-', color='#1f5fa8', lw=1.0)
    for t in ('cusp', 'fold'):
        for good in (True, False):
            q = np.array([(r[1], r[2], r[0], r[4], r[8]) for r in rows if r[5] == t and (r[3] < 1.5) == good]).reshape(-1, 5)
            kw = dict(ms=3.8 if good else 2.6, color=col[t], mfc=col[t] if good else 'none', mew=0.7, ls='none', marker=mk[t])
            if good:
                ax[0].plot(q[:, 0], q[:, 1], **kw)
            ax[1].plot(q[:, 2], q[:, 3], label=lab[t] if good else None, **kw); ax[2].plot(q[:, 2], q[:, 4], **kw)
    ax[0].plot(0, 0, 'D', ms=4, color='#333333'); ax[0].set_xlim(-45, 45); ax[0].set_ylim(-45, 45); ax[0].set_aspect('equal')
    ax[0].set_xlabel('field azimuth (deg)'); ax[0].set_ylabel('field elevation (deg)'); ax[0].set_title('H* in control space', fontsize=8)
    ax[1].plot([], [], '-', color='#1f5fa8', lw=1.0, label='cusp equations')
    ax[1].set_xlabel(r'climb phase $\psi$ (rad)'); ax[1].set_ylabel('opening radius (deg)'); ax[1].set_ylim(0, 60)
    ax[1].legend(fontsize=5.5, frameon=False, loc='upper left', handletextpad=0.3)
    ax[2].axhline(phm, color='#E08A1E', lw=0.8, ls='--')
    ax[2].set_xlabel(r'climb phase $\psi$ (rad)'); ax[2].set_ylabel(r'$\arg\kappa(H^*)-\psi$ (rad)'); ax[2].set_ylim(-np.pi, np.pi)
    for a_ in ax:
        a_.xaxis.label.set_size(7.5); a_.yaxis.label.set_size(7.5); a_.tick_params(labelsize=7)
    fig.tight_layout(w_pad=0.6)
    for k, a_ in enumerate(ax):
        a_.text(-0.3, 1.07, 'abc'[k], transform=a_.transAxes, fontweight='bold', fontsize=10)
    fig.savefig(FIG / 'fig31_hstar_law.png', dpi=400); plt.close(fig)
