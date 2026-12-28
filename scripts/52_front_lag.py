"""Front-lag rule for the threshold radius (notes 5.49).

Pattern front: speed c1 sqrt(eps(r)); lattice of the nucleus behind it: c2 sqrt(eps(r)).  At r the pattern waits for the lattice
during dt = (1 / c2 - 1 / c1) int_0^r dr' / sqrt(eps(r')).  If foreign grains form once eps(r) dt reaches a fixed number, then for
a disc eps0 f(r / R) the threshold is
     R_half = r_l / M[f],   M[f] = max_x f(x) int_0^x dx' / sqrt(f(x')),
r_l = reach in a uniform medium.  c1, c2 and the number cancel.  f = 1 - x: M = 8 / 27, reached at x = 5 / 9.
A second version uses the exact hexagon front speed v_f(eps) of the amplitude equations for the lattice (notes 5.38):
     Lambda = max_r eps(r) int_0^r (1 / v_f - 1 / (4 sqrt(eps))) dr'.
Test: f = 1 - x^n with n = 1, 2, 4 and a flat disc (M = 1), non-resonant harmonics damped, g2 = 1, 256^2 box, same seeds.
Usage: python 52_front_lag.py run | shelf | (no argument: tables and figure)
"""
from _common import *
import numpy as np, csv, sys, importlib.util
from pathlib import Path
import scipy.fft as sfft
from scipy.ndimage import gaussian_filter
from scipy.optimize import minimize
from concurrent.futures import ProcessPoolExecutor


def _load(name, f):
    sp = importlib.util.spec_from_file_location(name, Path(__file__).with_name(f)); m = importlib.util.module_from_spec(sp); sp.loader.exec_module(m); return m


s44 = _load('s44', '44_spot_map.py')
DX, A_LAT, NS = np.pi / 4, 4 * np.pi / np.sqrt(3), 48
FLAT = 99
GRID = {1: (2.1, 2.6, 3.2, 3.7, 4.2), 2: (1.4, 1.8, 2.2, 2.7, 3.2, 3.8), 4: (1.0, 1.3, 1.6, 2.0, 2.5, 3.0), FLAT: (0.7, 0.9, 1.15, 1.45, 1.8, 2.2, 2.7)}      # R sqrt(eps0) / a
JOBS = [(0.2, n, x) for n in GRID for x in GRID[n]] + [(0.1, n, x) for n in (2, 4, FLAT) for x in GRID[n]]


def M(n):
    if n == FLAT:
        return 1.0, 1.0
    x = np.linspace(0, 1, 200001)[:-1]; f = 1 - x ** n; I = np.concatenate([[0], np.cumsum(0.5 * (f[1:] ** -0.5 + f[:-1] ** -0.5) * np.diff(x))]); j = np.argmax(f * I); return float((f * I)[j]), float(x[j])


def eps_field(e0, n, x, N):
    r = s44.grids(N)['R'] / (x / np.sqrt(e0) * A_LAT)
    if n == FLAT:
        return e0 - (e0 + 0.2) / (1 + np.exp(-np.clip((r - 1) * x / np.sqrt(e0) * A_LAT / 0.5, -50, 50)))
    return np.clip(e0 * (1 - r ** n), -0.2, None)


def grow(e0, eps, seed, N, T=None, rstop=None, dt=0.5):
    f4 = np.float32; g = s44.grids(N); K = g['K'][:, :N // 2 + 1]; f = 1 / (1 + np.exp(-(np.abs(K - 1) - 0.5) / 0.03)); D = (1 - K ** 2) ** 2; Lk = -(D * (1 - f) + np.maximum(D, 30) * f)
    E = f4(np.exp(Lk * dt)); Phi = f4(np.where(np.abs(Lk) > 1e-8, (np.exp(Lk * dt) - 1) / np.where(np.abs(Lk) > 1e-8, Lk, 1), dt)); eps = f4(eps)
    w = np.random.default_rng(9000 + seed).standard_normal((256, 256)); w = np.pad(w, (N - 256) // 2); iso = sfft.irfft2(sfft.rfft2(w) * (np.abs(K - 1) < 0.15), s=(N, N)); iso /= iso.std() * (N / 256)
    u = f4(1e-6 * np.exp(-g['R'] ** 2 / 18) * iso); uk = sfft.rfft2(u)
    for i in range(int((T or 60 / e0 + 400) / dt)):
        uk = E * uk + Phi * sfft.rfft2(eps * u + u * u - u ** 3); u = sfft.irfft2(uk, s=(N, N))
        if rstop and i % 20 == 19 and np.abs(u).max() > 0.3 and s44.order(u.astype(float), g)[1] >= rstop:
            break
    return u.astype(float)


def rings(u, N, rb):
    """Correlation of the local sixfold orientation with that of the core (r < 1.5 a), per ring; fraction turned by more than 12 deg."""
    g = s44.grids(N); sm = lambda a: gaussian_filter(a, 0.75 * A_LAT / DX, mode='wrap'); z = sm(u * sfft.ifft2(g['PH'] * sfft.fft2(u))); env = np.sqrt(sm(u * u)); q = z / np.abs(z); r = g['R'] / A_LAT
    q0 = z[r < 1.5].sum(); q0 /= abs(q0); c = q * np.conj(q0); out = []
    for lo, hi in zip(rb[:-1], rb[1:]):
        m = (r >= lo) & (r < hi) & (env > 0.15); out += [c[m].real.mean(), (np.abs(np.angle(c[m])) > np.radians(72)).mean()] if m.sum() > 20 else [np.nan, np.nan]
    return out


# discriminating profile: eps0 for r < r1 (0.9 a / sqrt(eps0): flat disc, 46 of 48 single), a shelf q eps0 out to r2, -0.2 beyond
SHELF = [(q, x2) for x2 in (1.4, 1.9, 2.4, 3.0, 3.8) for q in (0.5, 0.25)]
sname = lambda q, x2: CACHE / f'frontlag_shelf{q:g}_x{x2:g}.npy'


def sjob(c, e0=0.2, x1=0.9, N=256):
    q, x2 = c
    if not sname(*c).exists():
        r = s44.grids(N)['R']; st = lambda x: 1 / (1 + np.exp(np.clip((r - x / np.sqrt(e0) * A_LAT) / 0.5, -50, 50))); eps = -0.2 + (q * e0 + 0.2) * st(x2) + (1 - q) * e0 * st(x1)
        np.save(sname(*c), np.array([s44.order(grow(e0, eps, s, N, T=43.4 / (q * e0) + 3 * x2 / np.sqrt(e0) * A_LAT), s44.grids(N)) for s in range(NS)]))
    return c


name = lambda e0, n, x: CACHE / f'frontlag_e{e0:g}_n{n}_x{x:g}.npy'
XB = np.linspace(0, 1.3, 14)
RU = np.arange(0, 12.6, 0.5)


def job(c):
    e0, n, x = c
    if not name(*c).exists():
        N = 256; R = x / np.sqrt(e0); out = []
        for s in range(NS):
            u = grow(e0, eps_field(e0, n, x, N), s, N, T=43.4 / e0 + 3 * R * A_LAT); out.append(list(s44.order(u, s44.grids(N))) + rings(u, N, XB * R))
        np.save(name(*c), np.array(out, float))
    return c


def ujob(e0):
    f = CACHE / f'frontlag_uni_e{e0:g}.npy'
    if not f.exists():
        N = 512 if e0 < 0.15 else 256; np.save(f, np.array([rings(grow(e0, np.full((N, N), e0), s, N, rstop=11.0 if N == 256 else 18.0), N, RU) for s in range(NS)]))
    return e0


if __name__ == '__main__':
    if sys.argv[1:] == ['run']:
        with ProcessPoolExecutor(2) as ex:
            for c in ex.map(job, JOBS):
                print(c, flush=True)
            for c in ex.map(ujob, (0.4, 0.2, 0.1)):
                print('uni', c, flush=True)
    if sys.argv[1:] == ['shelf']:
        with ProcessPoolExecutor(2) as ex:
            for c in ex.map(sjob, SHELF):
                print(c, flush=True)
    if not sys.argv[1:]:
        single = lambda a: (a[:, 0] > 0.95).astype(float); D = {}                                  # (eps0, shape, x) -> verdicts of the 48 seeds
        for c in JOBS:
            D[c] = single(np.load(name(*c)))
        for q, x2 in SHELF:
            D[0.2, f'shelf{q:g}', x2] = single(np.load(sname(q, x2)))

        def prof(n, x):
            """rho = r sqrt(eps0) / a and f = eps / eps0 up to the edge of the supercritical disc"""
            rho = np.linspace(0, x, 4001)[:-1] + x / 8000
            return rho, (np.ones_like(rho) if n == FLAT else np.where(rho < 0.9, 1.0, float(n[5:])) if isinstance(n, str) else 1 - (rho / x) ** n)

        def lag(n, x, a):
            rho, f = prof(n, x); return (f ** a * np.cumsum(f ** -0.5) * (rho[1] - rho[0])).max()

        def vf(e, g2=1.0):
            """pushed hexagon front of the amplitude equations (notes 5.38), at least its pulled speed"""
            e = np.asarray(e, float); return np.where(e < 8 * g2 ** 2 / 15, (-g2 + 3 * np.sqrt(g2 ** 2 + 15 * np.maximum(e, 0))) / np.sqrt(15), 2 * np.sqrt(2 * np.maximum(e, 0)))

        def lagvf(n, x, a=1.0, e0=0.2):
            """growth collected while waiting for the lattice: max_r eps(r) int_0^r (1 / v_f - 1 / (4 sqrt eps)) dr', where positive"""
            rho, f = prof(n, x); e = e0 * f; g = np.maximum(1 / vf(e) - 1 / (4 * np.sqrt(e)), 0); return (e ** a * np.cumsum(g)).max() * (rho[1] - rho[0]) * A_LAT / np.sqrt(e0)
        RULES = {'lag': lambda n, x, a: lag(n, x, 1.0), 'lag with v_f': lambda n, x, a: lagvf(n, x), 'lag, free power': lag, 'integral of (eps/eps0)^p dr': lambda n, x, a: (prof(n, x)[1] ** a).sum() * x / 4000,
                 'radius where eps = c eps0': lambda n, x, a: prof(n, x)[0][prof(n, x)[1] >= a].max()}

        def fit(keys, rule, a0, D=D):
            free = rule not in ('lag', 'lag with v_f'); keys = list(keys); y = np.array([D[k].mean() for k in keys]); N_ = np.array([len(D[k]) for k in keys])
            def f(v):
                a = v[3] if free else 1.0
                if free and not (0.02 < a < (0.98 if 'radius' in rule else 6)):
                    return 1e6
                S = np.array([RULES[rule](k[1], k[2], a) for k in keys]); P = np.clip(1 / (1 + np.exp(-v[2])) / (1 + np.exp(-np.clip(v[1] * (v[0] - np.log(S)), -50, 50))), 1e-9, 1 - 1e-9); return -np.sum(N_ * (y * np.log(P) + (1 - y) * np.log(1 - P)))
            r = min((minimize(f, [v0, 4, 3] + ([a0_] if free else []), method='Nelder-Mead', options=dict(maxiter=1500, xatol=1e-3, fatol=1e-3)) for v0 in (0.0, 0.4) for a0_ in a0), key=lambda r: r.fun); return r
        sat = lambda keys: -sum(len(D[k]) * (m * np.log(np.clip(m, 1e-12, 1)) + (1 - m) * np.log(np.clip(1 - m, 1e-12, 1))) for k in keys for m in [D[k].mean()])
        smooth = [k for k in D if k[0] == 0.2 and k[1] in (1, 2, 4)]; power = [k for k in D if k[0] == 0.2 and not isinstance(k[1], str)]; allk = [k for k in D if k[0] == 0.2]
        print('deviance = 2 (nll - nll of free fractions), eps0 = 0.2; seeds are shared between conditions, so only differences between rules are read')
        for lab, ks in (('n = 1, 2, 4', smooth), ('+ flat', power), ('+ shelves', allk)):
            print(f'  {lab} ({len(ks)} conditions):', {rl: (round(2 * (r.fun - sat(ks))), round(float(r.x[3]), 2) if len(r.x) > 3 else None, round(float(np.exp(r.x[0])), 2)) for rl in RULES for r in [fit(ks, rl, (0.5, 1.5) if 'radius' not in rl else (0.4, 0.7))]}, '(deviance, parameter, critical value)')
        print('critical growth ln(gain) of the lag rule with v_f, from the measured half radii R sqrt(eps0) / a:')
        for e0, n, h in ((0.1, 1, 3.95), (0.2, 1, 3.54), (0.4, 1, 3.15), (0.1, 2, 2.98), (0.2, 2, 2.18), (0.1, 4, 2.05), (0.2, 4, 1.73), (0.1, FLAT, 1.55), (0.2, FLAT, 1.40)):
            print(f'  eps0 {e0} shape {n}: {lagvf(n, h, 1.0, e0):.2f}', end=';')
        print()
        rows = []
        for e0, n in dict.fromkeys(k[:2] for k in D):
            ks = [k for k in D if k[:2] == (e0, n)]; print(' eps0', e0, 'shape', n, [(k[2], int(D[k].sum())) for k in ks]); rows += [[e0, 'flat' if n == FLAT else n, k[2], 48, int(D[k].sum())] for k in ks]
        with open(DATA / 'disc_shapes.csv', 'w', newline='') as fh:
            w = csv.writer(fh); w.writerow(['eps0', 'shape (n: 1 - x^n; shelf q: eps0 inside 0.9, q eps0 out to R)', 'R_sqrt_eps0_over_a', 'n_runs', 'n_single_crystal']); w.writerows(rows)

        fig, ax = plt.subplots(1, 3, figsize=(7.6, 2.5)); st = {1: ('#08306b', 'o', 'cone'), 2: ('#2171b5', 's', 'parabola'), 4: ('#6baed6', '^', r'$1-x^4$'), FLAT: ('#c0392b', 'D', 'flat'), 'shelf0.5': ('#E08A1E', 'v', r'shelf $0.5\,\varepsilon_0$'), 'shelf0.25': ('#7a4a00', 'P', r'shelf $0.25\,\varepsilon_0$')}
        for n, (col, mk, lab) in st.items():
            ks = [k for k in D if k[:2] == (0.2, n)]; y = [D[k].mean() for k in ks]; kw = dict(marker=mk, ms=3.5, lw=1, color=col, label=lab)
            ax[0].plot([k[2] for k in ks], y, '-', **kw); ax[1].plot([lagvf(n, k[2]) for k in ks], y, '-', **kw); r = fit(allk, 'integral of (eps/eps0)^p dr', (1.5,)) if n == 1 else r; ax[2].plot([RULES['integral of (eps/eps0)^p dr'](n, k[2], r.x[3]) for k in ks], y, '-', **kw)
        ax[0].set_xlabel(r'disc radius $R\sqrt{\varepsilon_0}/a$'); ax[1].set_xlabel(r'growth during the lag, $\Lambda$'); ax[2].set_xlabel(rf'$\sqrt{{\varepsilon_0}}\int(\varepsilon/\varepsilon_0)^{{{r.x[3]:.1f}}}dr\,/a$')
        for k, a_ in enumerate(ax):
            a_.set_ylim(-0.03, 1.03); a_.set_ylabel('single-crystal fraction'); a_.xaxis.label.set_size(8); a_.yaxis.label.set_size(8); a_.tick_params(labelsize=7); a_.text(-0.26, 1.05, 'abc'[k], transform=a_.transAxes, fontweight='bold', fontsize=10)
        ax[2].legend(fontsize=6, frameon=False, loc='center left', bbox_to_anchor=(1.0, 0.5)); fig.tight_layout(); fig.savefig(FIG / 'fig46_front_lag.png', dpi=400); plt.close(fig)
