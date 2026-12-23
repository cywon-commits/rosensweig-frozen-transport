"""Mechanism of the sink opening: the dislocation core adds its own singular point H* to control space.

The colloid held at a core follows an orbit that closes after one loop because it snaps BACK by one site when its trap
folds (stacked arrivals).  On larger loops another fold comes first and it snaps ON into a neighbouring row (merged).
In control space the two fold lines meet at a point H*(core position, core width).  The sink opens when the loop
encloses H*: the opening radius is the distance from the loop centre to H*, tested with loops shifted by +-8 deg.
`follow` tracks the held orbit quasi-statically in the loop radius (also with a linear core, min(r / xi, 1));
`fence` records where in control space the snaps occur; `opening_radius` uses arrivals of independent colloids.
Usage: python 30_core_fence.py [--rerun]   (~20 min)
"""
from _common import *
import numpy as np, csv, subprocess, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from frt.model import A1, A_LAT, G, coeffs
from frt.transport import small_loop
a = A_LAT
EXE = CACHE / 'core_arrivals'
subprocess.run(['gcc', '-O3', '-march=native', '-ffast-math', '-o', str(EXE), str(Path(__file__).resolve().parents[1] / 'src/c/core_arrivals.c'), '-lm'], check=True)
N3 = np.array([1, 0, -1])


def grad(r, c, rc, xi, lin):
    d = r - rc; rr = np.hypot(*d) + 1e-12; ph = np.arctan2(d[1], d[0])
    if lin:
        A, dA = (rr / xi, 1 / xi) if rr < xi else (1.0, 0.0)
    else:
        A = np.tanh(rr / xi); dA = (1 - A * A) / xi
    A = np.where(N3 != 0, A, 1.0); dA = np.where(N3 != 0, dA, 0.0)
    e = c * np.exp(-1j * (G @ r + N3 * ph))
    gt = G + N3[:, None] * np.array([-d[1], d[0]]) / rr ** 2
    return -(e.real * dA) @ np.ones(3) * d / rr - (A * e.imag) @ gt


def hess(r, c, rc, xi, lin, h=1e-4):
    H = np.array([(grad(r + v, c, rc, xi, lin) - grad(r - v, c, rc, xi, lin)) / (2 * h) for v in (np.array([h, 0]), np.array([0, h]))])
    return 0.5 * (H + H.T)


def cycle(r, L, C, SC, rc, xi, lin, inner=25, meas=False):
    ks, R = [], []
    for c, s in zip(C, SC):
        for _ in range(inner):
            r = r - 0.3 * grad(r, c, rc, xi, lin) / s
        if meas:
            ks.append(np.linalg.eigvalsh(hess(r, c, rc, xi, lin))[0]); R.append(r)
    return r, np.array(ks), np.array(R)


def follow(job):
    x, psi, xi, lin = job
    rc = x * A1 + psi * G[1]; T = 300; out = []
    def setup(rho):
        L = np.asarray(small_loop(np.pi / 2, 0.0, np.radians(rho), T=T, sense=-1)); C = coeffs(L, 1.0)
        return L, C, np.abs(C).max(1)
    L, C, SC = setup(6.0)
    # the held particle at rho = 6: start upstream and near the core, keep a start that repeats after a loop
    best = None
    for s in np.concatenate([[[0, 0]], [[q * a * np.cos(t), q * a * np.sin(t)] for q in (.3, .7, 1.0) for t in np.linspace(0, 2 * np.pi, 9)[:-1]]]):
        r = rc + s
        for _ in range(2):
            r, _, _ = cycle(r, L, C, SC, rc, xi, lin, inner=12)
        r2, _, _ = cycle(r, L, C, SC, rc, xi, lin, inner=12)
        if np.hypot(*(r2 - r)) < 0.02 * a and np.hypot(*(r2 - rc)) < 1.5 * a:
            best = r2; break
    if best is None:
        return job, None, []
    r = best; rho, step = 6.0, 1.0
    while rho < 60 and step > 0.02:
        L, C, SC = setup(rho)
        r1, _, _ = cycle(r, L, C, SC, rc, xi, lin)
        r2, ks, R = cycle(r1, L, C, SC, rc, xi, lin, meas=True)
        if np.hypot(*(r2 - r1)) < 0.05 * a and np.hypot(*(r2 - rc)) < 2 * a:
            k = int(np.argmin(ks)); H = L[k]
            out.append((rho, float(ks[k]), float(np.degrees(np.arctan2(H[1], H[0]))), float(np.degrees(np.arcsin(H[2]))),
                        *((R[k] - rc) / a)))
            r = r2; rho += step
        else:
            rho += -step + step / 2 if out else step; step /= 2
    return job, (out[-1][0] if out and rho < 60 else None), out


def fence(job, rhos=np.arange(6, 45.1, 1.5), T=600, inner=40):
    """jumps of the held colloid along loops of growing radius: (rho, gamma, elevation, landing displacement / a, forward?)"""
    x, psi, xi = job; rc = x * A1 + psi * G[1]; out = []; r = None
    for rho in rhos:
        L = np.asarray(small_loop(np.pi / 2, 0.0, np.radians(rho), T=T, sense=-1)); C = coeffs(L, 1.0); SC = np.abs(C).max(1)
        if r is None:
            for s in np.concatenate([[[0, 0]], [[q * a * np.cos(t), q * a * np.sin(t)] for q in (.3, .7, 1.0) for t in np.linspace(0, 2 * np.pi, 9)[:-1]]]):
                q = rc + s
                for _ in range(2):
                    q, _, _ = cycle(q, L, C, SC, rc, xi, 0, inner=12)
                q2, _, _ = cycle(q, L, C, SC, rc, xi, 0, inner=12)
                if np.hypot(*(q2 - q)) < 0.02 * a and np.hypot(*(q2 - rc)) < 1.5 * a:
                    r = q2; break
            if r is None:
                return job, out
        for _ in range(2):
            p, R = r, []
            for c, s in zip(C, SC):
                for _ in range(inner):
                    p = p - 0.3 * grad(p, c, rc, xi, 0) / s
                R.append(p)
            closed = np.hypot(*(p - r)) < 0.1 * a
            if closed:
                r = p
        R = np.array(R); d = np.hypot(*np.diff(R, axis=0).T) / a; k = 0
        while k < len(d):
            if d[k] > 0.04:
                e = k
                while e + 1 < len(d) and d[e + 1] > 0.015:
                    e += 1
                H = L[k + 1]; J = (R[e + 1] - R[k]) / a
                out.append((float(rho), float(np.degrees(np.arctan2(H[1], H[0]))), float(np.degrees(np.arcsin(H[2]))), float(J[0]), float(J[1]), bool(closed)))
                k = e + 1
            k += 1
    return job, out


def opening_radius(job, T=600, inner=15):
    """opening radius (+-0.5 deg) of a loop centred at (gamma0, elevation0), from arrivals (src/c/core_arrivals.c)"""
    (x, psi, xi), g0, e0 = job; rc = x * A1 + psi * G[1]; lo, hi = 12.0, 44.0
    f = CACHE / f'oc_{psi:.2f}_{g0}_{e0}.loop'
    while hi - lo > 1:
        r = (lo + hi) / 2
        L = np.asarray(small_loop(np.pi / 2 - np.radians(e0), np.radians(g0), np.radians(r), T=T, sense=-1)); L.astype('<f8').tofile(f)
        o = subprocess.run([str(EXE), str(len(L)), str(inner), '4', str(f)], input='%.8f %.8f %f 0' % (*rc, xi), text=True, capture_output=True).stdout.split()
        lo, hi = (r, hi) if int(o[14]) >= 6 else (lo, r)
    f.unlink()
    return (lo + hi) / 2


CORES = {'eps01': (1 / 6, 2.70, 2.2), 'eps03': (1 / 6, 5.48, 2.9)}       # relaxed cores of script 29 at eps = 0.1, 0.3
CENTRES = [(0, 0), (0, 8), (0, -8), (8, 0), (-8, 0)]


def figure():
    F = list(csv.DictReader(open(DATA / 'core_fence_jumps.csv'))); O = list(csv.DictReader(open(DATA / 'core_opening_offcentre.csv')))
    C = list(csv.DictReader(open(DATA / 'core_opening_radius.csv')))
    fig, ax = plt.subplots(1, 4, figsize=(7.4, 2.45), gridspec_kw=dict(width_ratios=[1.15, 1.15, 0.95, 0.95]))
    Hs = {}
    for a_, (x, psi, xi), nm in zip(ax, CORES.values(), (0.1, 0.3)):
        q = [f for f in F if abs(float(f['psi4']) - psi) < 1e-6]
        o = [r for r in O if abs(float(r['psi4']) - psi) < 0.01]
        cen = np.array([[float(r['centre_gamma_deg']), float(r['centre_elevation_deg'])] for r in o]); rr = np.array([float(r['opening_radius_deg']) for r in o])
        from scipy.optimize import least_squares
        s = least_squares(lambda h: np.hypot(*(cen - h).T) - rr, [0, 20 if nm == .1 else -20]).x
        Hs[psi] = (s, cen, rr); print('H* for eps', nm, np.round(s, 1), 'distance from the lens', round(float(np.hypot(*s)), 1), 'residuals', np.round(np.hypot(*(cen - s).T) - rr, 2))
        for cl, col, mk, lab in ((True, '#6B6B6B', 'o', 'snaps back'), (False, '#00a087', '^', 'snaps on')):
            e = [(float(f['gamma_deg']), float(f['elevation_deg'])) for f in q if (f['orbit_closed'] == 'True') == cl]
            a_.plot(*np.array(e).T, mk, ms=2.6, color=col, label=lab)
        t = np.linspace(0, 2 * np.pi, 200)
        for r in (15, 40):
            a_.plot(r * np.cos(t), r * np.sin(t), ':', color='#999999', lw=0.7)
            a_.text(-r * .72, -np.sign(s[1]) * r * .72, f'{r}°', fontsize=5.5, color='#6B6B6B', ha='center', va='center', bbox=dict(fc='white', ec='none', pad=0.3))
        a_.plot(0, 0, 'D', ms=4, color='#333333'); a_.plot(*s, '*', ms=8, color='#C0392B', mec='white', mew=0.4)
        a_.set_xlim(-45, 45); a_.set_ylim(-45, 45); a_.set_aspect('equal'); a_.set_xlabel('field azimuth (deg)')
        a_.set_title(rf'core at $\varepsilon={nm}$', fontsize=8)
    ax[0].set_ylabel('field elevation (deg)'); ax[0].legend(fontsize=5.5, frameon=False, loc='lower right', handletextpad=0.1)
    for (psi, (s, cen, rr)), col, mk in zip(Hs.items(), ('#1f5fa8', '#E08A1E'), 'o^'):
        ax[2].errorbar(np.hypot(*(cen - s).T), rr, yerr=0.5, fmt=mk, ms=3.5, color=col, lw=0.7, label=rf'$\varepsilon={0.1 if psi < 4 else 0.3}$')
    ax[2].plot([12, 40], [12, 40], color='#333333', lw=0.7); ax[2].set_xlabel('loop centre to H* (deg)'); ax[2].set_ylabel('opening radius (deg)')
    ax[2].legend(fontsize=6, frameon=False, loc='upper left', handletextpad=0.1); ax[2].set_title('shifted loops', fontsize=8)
    for xi, col, mk in ((1.5, '#6B6B6B', 's'), (2.5, '#00a087', 'o')):
        e = [(float(r['opening_radius_full_core']), float(r['opening_radius_linear_core'])) for r in C if float(r['xi']) == xi]
        ax[3].plot(*np.array(e).T, mk, ms=3.5, mfc='none', color=col, label=rf'$\xi={xi}$')
    ax[3].plot([18, 40], [18, 40], color='#333333', lw=0.7); ax[3].set_xlabel('full core (deg)'); ax[3].set_ylabel('linear core (deg)')
    ax[3].legend(fontsize=6, frameon=False, loc='upper left', handletextpad=0.1); ax[3].set_title('opening radius', fontsize=8)
    for a_ in ax:
        a_.xaxis.label.set_size(7.5); a_.yaxis.label.set_size(7.5); a_.tick_params(labelsize=7)
    fig.tight_layout(w_pad=0.6)
    for k, a_ in enumerate(ax):
        a_.text(-0.3 if k != 1 else -0.18, 1.08, 'abcd'[k], transform=a_.transAxes, fontweight='bold', fontsize=10)
    fig.savefig(FIG / 'fig28_core_puncture.png', dpi=400); plt.close(fig)


if __name__ == '__main__':
    if '--rerun' in sys.argv:
        with ProcessPoolExecutor(2) as ex:
            F = list(ex.map(fence, CORES.values()))
            P = [(0, 0)] + [(1 / 6, p) for p in (2.70, 5.48, 3.67, 4.71, -5.76)]
            J = [(x, p, xi, l) for xi in (1.5, 2.5) for (x, p) in P for l in (0, 1)]
            rad = {j: rc for j, rc, o in ex.map(follow, J)}
            JO = [(c, *g) for c in CORES.values() for g in CENTRES]; ro = list(ex.map(opening_radius, JO))
        with open(DATA / 'core_fence_jumps.csv', 'w', newline='') as fh:
            w = csv.writer(fh); w.writerow(['x', 'psi4', 'xi', 'loop_radius_deg', 'gamma_deg', 'elevation_deg', 'jump_x_over_a', 'jump_y_over_a', 'orbit_closed'])
            w.writerows([round(j[0], 4), j[1], j[2]] + [round(v, 3) if not isinstance(v, bool) else v for v in q] for j, o in F for q in o)
        with open(DATA / 'core_opening_radius.csv', 'w', newline='') as fh:
            w = csv.writer(fh); w.writerow(['x', 'psi4', 'xi', 'opening_radius_full_core', 'opening_radius_linear_core'])
            w.writerows([round(x, 4), p, xi, rad[(x, p, xi, 0)], rad[(x, p, xi, 1)]] for xi in (1.5, 2.5) for (x, p) in P)
        with open(DATA / 'core_opening_offcentre.csv', 'w', newline='') as fh:
            w = csv.writer(fh); w.writerow(['psi4', 'xi', 'centre_gamma_deg', 'centre_elevation_deg', 'opening_radius_deg'])
            w.writerows([round(c[1], 2), c[2], g, e, r] for (c, g, e), r in zip(JO, ro))
    figure()
