"""What distinguishes a tilt boundary that stays closed from one that opens (bicrystals of script 35).

(A) boundary energy from the Swift-Hohenberg Lyapunov functional
        F = int [ -eps u^2 / 2 + ((1 + lap) u)^2 / 2 - g2 u^3 / 3 + u^4 / 4 ]
    (energy density smoothed over one cell, bulk level taken inside the grains);
(B) symmetry: a symmetric tilt boundary can only have the mirror x -> 2 xb - x combined with a shift s along y,
    s = 0 (mirror) or half a period (glide).  Best correlation of the strip with its reflection over xb and s;
(C) the trap that holds the pile, followed quasi-statically round the loop: step lengths and smallest Hessian
    eigenvalue (a fold shows as a jump); and the number of traps near the core for fields H over a cap.

Usage: python 36_boundary_structures.py [table|track|windows]   (no argument: fig34 from data/boundary_site_windows.csv)
"""
from _common import *
import numpy as np, csv, sys, importlib.util
from pathlib import Path
from scipy import ndimage
import scipy.fft as sfft
from frt.model import A_LAT, coeffs
from frt.transport import small_loop

a = A_LAT
EPS, G2 = 0.3, 1.0


def _mod(name, file):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(file))
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


s35 = _mod('s35', '35_boundary_control_space.py')


def load(m, sd):
    d = np.load(CACHE / f'bicrystal_m{m}_s{sd}.npz'); return d['u'].astype(float), float(d['dx'])


# ------------------------------------------------------------------ (A) energy
def energy(u, dx):
    """boundary energies (per unit length) of the two boundaries, and the rms of du/dt (convergence)"""
    N = u.shape[0]; L = N * dx
    k = 2 * np.pi * sfft.fftfreq(N, d=dx); KX, KY = np.meshgrid(k, k, indexing='ij'); K2 = KX ** 2 + KY ** 2
    Lu = np.real(sfft.ifft2((1 - K2) * sfft.fft2(u)))
    e = -EPS * u ** 2 / 2 + Lu ** 2 / 2 - G2 * u ** 3 / 3 + u ** 4 / 4
    rhs = EPS * u - np.real(sfft.ifft2((1 - K2) ** 2 * sfft.fft2(u))) + G2 * u ** 2 - u ** 3
    es = ndimage.gaussian_filter(e, a / dx, mode='wrap'); prof = es.mean(1); x = np.arange(N) * dx
    dist = np.minimum(np.abs(x - L / 4), np.abs(x - 3 * L / 4))
    bulk = np.median(prof[dist > L / 4 - 2 * a])                     # middle of the grains
    gam = [float(np.sum((prof - bulk)[np.abs(x - xb) < L / 4]) * dx) for xb in (L / 4, 3 * L / 4)]
    return gam, float(bulk), float(np.sqrt(np.mean(rhs ** 2)))


# ------------------------------------------------------------------ (B) symmetry
def refl_corr(u, dx, xb, s, w_over_a):
    """correlation of u with its reflection u(2 xb - x, y + s) on the strip |x - xb| < w (Fourier interpolation)"""
    N = u.shape[0]; L = N * dx; k = 2 * np.pi * sfft.fftfreq(N, d=dx); KX, KY = np.meshgrid(k, k, indexing='ij')
    V = np.real(sfft.ifft2(sfft.fft2(u[(-np.arange(N)) % N]) * np.exp(-1j * KX * 2 * xb) * np.exp(1j * KY * s)))
    x = np.arange(N) * dx; sel = np.abs((x - xb + L / 2) % L - L / 2) < w_over_a * a
    A = u[sel] - u[sel].mean(); B = V[sel] - V[sel].mean()
    return float((A * B).sum() / np.sqrt((A ** 2).sum() * (B ** 2).sum()))


def symmetry(u, dx, n):
    """for each boundary: best correlation of the core strip (|x - xb| < a) with its mirror image (s = 0) and its
    glide image (s = half a period), over the position of the plane"""
    L = u.shape[0] * dx; p = L / n; off = np.arange(-1.2, 1.21, 0.05) * a
    return [(max(refl_corr(u, dx, xb + d, 0.0, 1.0) for d in off), max(refl_corr(u, dx, xb + d, p / 2, 1.0) for d in off)) for xb in (L / 4, 3 * L / 4)]


def table():
    S = np.array([[float(v) for v in r] for r in list(csv.reader(open(DATA / 'boundary_sinks.csv')))[1:]])
    rows = []
    for m in s35.MS:
        phi, n, L, N, dx = s35.geometry(m)
        for sd in (0, 1):
            u, dx = load(m, sd); gam, bulk, res = energy(u, dx); sym = symmetry(u, dx, n)
            for b in (0, 1):
                q = S[(S[:, 0] == m) & (S[:, 2] == sd) & (S[:, 6] == b + 1)]
                def last(g0):
                    bad = q[(q[:, 3] == g0) & (q[:, 8] > 0), 5]; return int(bad.max()) if len(bad) else 0
                rows.append([m, round(2 * np.degrees(phi), 2), sd, b + 1, round(gam[b], 4), round(res, 6), round(sym[b][0], 3), round(sym[b][1], 3), last(0), last(60)])
    with open(DATA / 'boundary_structures.csv', 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['m', 'tilt_deg', 'seed', 'boundary', 'boundary_energy', 'rms_dudt', 'core_correlation_mirror', 'core_correlation_glide', 'largest_radius_with_sink_along', 'largest_radius_with_sink_across'])
        w.writerows(rows)
    return rows


# ------------------------------------------------------------------ (C) the trap that holds the pile
class Field:
    def __init__(self, m, sd):
        self.u, self.dx = load(m, sd); self.N = self.u.shape[0]; self.L = self.N * self.dx
        s18 = _mod('s18', '18_transport_on_kz.py'); s18.N, s18.DX, s18.Lbox = self.N, self.dx, self.L
        self.Gr, Bmax = s18.basis_gradients(self.u); self.amp = max(Bmax) / 3.0; self.coef = s18.coef

    def grad(self, P, H):
        c = self.coef(H); idx = (np.atleast_2d(P) / self.dx).T; g = np.zeros((2, idx.shape[1]))
        for ci, (gx, gy) in zip(c, self.Gr):
            if ci != 0:
                g[0] += ci * ndimage.map_coordinates(gx, idx, order=1, mode='grid-wrap'); g[1] += ci * ndimage.map_coordinates(gy, idx, order=1, mode='grid-wrap')
        return g.T / self.amp

    def descend(self, P, H, it=60):
        sc = np.abs(coeffs(H, 1.0)).max() + 1e-12
        for _ in range(it):
            P = P - 0.3 / sc * self.grad(P, H)
        return P

    def hess_min(self, p, H):
        h = self.dx / 2; sc = np.abs(coeffs(H, 1.0)).max() + 1e-12
        gxp, gxm, gyp, gym = (self.grad(p + d, H)[0] for d in ([h, 0], [-h, 0], [0, h], [0, -h]))
        Hm = np.array([[(gxp[0] - gxm[0]), (gyp[0] - gym[0])], [(gxp[1] - gxm[1]), (gyp[1] - gym[1])]]) / (2 * h) / sc
        return float(np.linalg.eigvalsh((Hm + Hm.T) / 2)[0])


def pile_site(m, sd, g0, sense, rho, boundary=0):
    """a site that holds a pile at this radius, on the given boundary (largest pile)"""
    phi, n, L, N, dx = s35.geometry(m)
    S, _ = s35.stall_sites(CACHE / f'bic_m{m}_s{sd}_g{g0}_{sense}_r{rho}.npz', L)
    q = S[np.abs(S[:, 0] - (L / 4 if boundary == 0 else 3 * L / 4)) < L / 8]
    return q[np.argmax(q[:, 2]), :2] if len(q) else None


def track(F, p0, g0, sense, rho, T=1500):
    """quasi-static following of one trap round the loop: largest step / a, smallest Hessian eigenvalue, net displacement / a"""
    Lp = np.asarray(small_loop(np.pi / 2, np.radians(g0), np.radians(rho), T=T, sense=sense))
    p = F.descend(np.array([p0]), Lp[0], it=400)[0]; start = p.copy(); steps = []; hm = []
    for k in range(1, T + 1):
        H = Lp[k % T]; q = F.descend(np.array([p]), H, it=40)[0]
        steps.append(np.hypot(*(q - p)) / a); p = q
        if k % 10 == 0:
            hm.append(F.hess_min(p, H))
    return max(steps), int(np.argmax(steps)) / T, min(hm), np.hypot(*(p - start)) / a


def count_map(F, site, g0, cap=57.0, step=3.0, win=1.0, ns=7):
    """number of traps within win*a of the site for fields H on a grid of the cap around the lens at azimuth g0
    (gnomonic-like grid: offsets (da, de) in degrees of azimuth * cos and elevation)"""
    gr = np.arange(-cap, cap + 1e-9, step); out = np.full((len(gr), len(gr)), np.nan)
    st = np.stack(np.meshgrid(np.linspace(-win, win, ns), np.linspace(-win, win, ns), indexing='ij'), -1).reshape(-1, 2) * a + site
    for i, da in enumerate(gr):
        for j, de in enumerate(gr):
            if np.hypot(da, de) > cap:
                continue
            el = np.radians(de); az = np.radians(g0) + np.radians(da) / max(np.cos(el), 0.2)
            H = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
            P = F.descend(st.copy(), H, it=250); P = P[np.hypot(*(P - site).T) < win * a]
            keep = []
            for p in P:
                if all(np.hypot(*(p - k_)) > 0.25 * a for k_ in keep):
                    keep.append(p)
            out[i, j] = len(keep)
    return gr, out


if __name__ == '__main__':
    what = sys.argv[1] if len(sys.argv) > 1 else ''
    if what == 'table':
        for r in table():
            print(*r)
    if what == 'track':
        CASES = [('21.8 closed', 4, 0, 35, (25, 35, 45)), ('21.8 open', 4, 1, 20, (20, 25, 35)), ('15.2 closed', 6, 1, 35, (25, 35, 45)), ('15.2 open', 6, 0, 25, (25, 30, 35))]
        rows = []
        for name, m, sd, rsite, rhos in CASES:
            F = Field(m, sd); site = pile_site(m, sd, 60, -1, rsite)
            for rho in rhos:
                mx, where, hm, net = track(F, site, 60, -1, rho)
                rows.append([name, m, sd, rho, round(mx, 3), round(where, 3), round(hm, 4), round(net, 3)]); print(*rows[-1], flush=True)
        with open(DATA / 'boundary_trap_tracking.csv', 'w', newline='') as fh:
            w = csv.writer(fh); w.writerow(['case', 'm', 'seed', 'loop_radius_deg', 'largest_step_over_a', 'loop_phase_of_largest_step', 'smallest_hessian_eigenvalue', 'net_displacement_over_a'])
            w.writerows(rows)
    if what == 'windows':
        # sites that hold piles in the driven runs, by distance to the nearest 5- and 7-fold cone; each followed quasi-statically for radii 20-48 deg
        from scipy.spatial import cKDTree
        from frt import sh
        CASES = [('21.8 closed b1 s-1', 4, 0, -1, 0, (25, 30, 35, 40, 45)), ('15.2 closed b2 s+1', 6, 1, 1, 1, (25, 30, 35, 40, 45)),
                 ('27.8 closed b2 s+1', 3, 1, 1, 1, (25, 30, 35, 40, 45)), ('21.8 open b1 s-1', 4, 1, -1, 0, (20,))]
        rows = []
        for name, m, sd, sense, b, radii in CASES:
            phi, n, L, N, dx = s35.geometry(m); u, _ = load(m, sd); P = np.mod(sh.peaks(u, dx), L); z = sh.coordination(P, L)
            t5 = cKDTree(P[z == 5], boxsize=L); t7 = cKDTree(P[z == 7], boxsize=L); F = Field(m, sd); reps = {}
            for rho in radii:
                S, _ = s35.stall_sites(CACHE / f'bic_m{m}_s{sd}_g60_{sense}_r{rho}.npz', L)
                S = S[(np.abs(S[:, 0] - (L / 4 if b == 0 else 3 * L / 4)) < L / 8) & (S[:, 2] >= 3)] if len(S) else S
                for s_ in S:
                    reps.setdefault((round(float(t5.query(s_[:2])[0] / a), 1), round(float(t7.query(s_[:2])[0] / a), 1)), s_[:2])
            for key, site in reps.items():
                for rho in range(20, 49, 2):
                    rows.append([name, key[0], key[1], rho, round(track(F, site, 60, sense, rho, T=900)[3], 2)]); print(*rows[-1], flush=True)
        with open(DATA / 'boundary_site_windows.csv', 'w', newline='') as fh:
            w = csv.writer(fh); w.writerow(['boundary', 'dist_to_5cone_over_a', 'dist_to_7cone_over_a', 'loop_radius_deg', 'net_displacement_over_a']); w.writerows(rows)
    if what == '':
        rows = [r for r in csv.reader(open(DATA / 'boundary_site_windows.csv'))][1:]
        groups = [('21.8°, open structure', '21.8 open b1 s-1', None), ('21.8°, closed structure', '21.8 closed b1 s-1', ('0.5', '1.3')), ('21.8°, closed structure', '21.8 closed b1 s-1', ('0.3', '0.8')),
                  ('15.2°, closed structure', '15.2 closed b2 s+1', ('0.6', '1.2')), ('27.8°, mirror structure', '27.8 closed b2 s+1', ('0.3', '0.6')), ('27.8°, mirror structure', '27.8 closed b2 s+1', ('1.1', '1.0'))]
        fig, ax = plt.subplots(figsize=(5.2, 2.7)); y = 0; yt = []; yl = []; prev = None
        for title, nm, key in groups:
            if prev is not None and title != prev:
                y -= 0.4
            prev = title; r = [q for q in rows if q[0] == nm and (key is None or (q[1], q[2]) == key)]
            if key is None:                                           # one site per radius
                r = list({q[3]: q for q in r}.values())
            for q in r:
                closed = abs(float(q[4])) < 0.25
                ax.plot(float(q[3]), y, 's', ms=6.5, mfc='#e02525' if closed else 'none', mec='#e02525' if closed else '#1f5fa8', mew=1)
            yt.append(y); yl.append(title + ('' if key is None else f'\nsite {key[0]} a from the 5-cone')); y -= 1
        ax.axvline(36.4, color='#999999', lw=0.7, ls=':'); ax.text(36.6, 0.55, 'isolated core: open\nfor all climb phases', fontsize=6, color='#666666', va='bottom')
        ax.set_yticks(yt); ax.set_yticklabels(yl, fontsize=6.5); ax.set_xlabel('loop radius (deg)', fontsize=8); ax.tick_params(axis='x', labelsize=7); ax.set_ylim(y + 0.6, 1.5); ax.set_xlim(19, 49.5)
        ax.plot([], [], 's', ms=6, mfc='#e02525', mec='#e02525', label='trap returns: sink'); ax.plot([], [], 's', ms=6, mfc='none', mec='#1f5fa8', label='trap is carried away')
        ax.legend(fontsize=6.5, frameon=False, loc='lower left', ncol=2, bbox_to_anchor=(0, 1.0))
        fig.savefig(FIG / 'fig34_boundary_site_windows.png', dpi=400); plt.close(fig)
