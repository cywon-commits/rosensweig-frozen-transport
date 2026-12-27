"""The threshold constant of the unseeded ramp, measured with a controlled source (notes 5.41).

A static supercritical disc eps(r) = eps0 (1 - r / R) (the profile of the ramp at nucleation, frozen), no noise, and at t = 0
a small spot at the centre: a Gaussian envelope of radius rho0 times
   (i)  an isotropic random field on the ring |k| = 1  (the noise-grown first spot), or
   (ii) a hexagon of random orientation plus eta times the isotropic field.
Three lengths are varied independently: R, xi = 2 / sqrt(eps0) and rho0.  Verdict when the disc has filled: single crystal if
the sixfold orientation order of the pattern is > 0.95.  Two sets: a strong spot (amplitude 0.03, nonlinear after one decade of
growth) and a weak spot (1e-6 or 1e-10, so that the linear mode of the disc forms first, as in the ramp), the latter also for
g2 = 0.7 and 1.3.
Usage: python 43_spot_in_disc.py run | weak | (no argument: tables and figure)
"""
from _common import *
import numpy as np, csv, sys
import scipy.fft as sfft
from scipy.ndimage import gaussian_filter
from concurrent.futures import ProcessPoolExecutor
from frt import sh

N, DX, A_LAT = 256, np.pi / 4, 4 * np.pi / np.sqrt(3)
RS = (1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.5, 8.0, 10.0)
SCAN = [(e0, R, rho0, np.inf) for e0 in (0.1, 0.2, 0.3) for rho0 in (3.0, 6.0) for R in RS]
ETA = [(0.2, R, 4.5, eta) for R in (4.0, 8.0) for eta in (0.0, 0.03, 0.1, 0.3, 1.0)]
SEEDS = range(24)
_G = {}


def grids():
    if not _G:
        KX, KY = np.meshgrid(2 * np.pi * np.fft.fftfreq(N, DX), 2 * np.pi * np.fft.fftfreq(N, DX), indexing='ij')
        xs = np.arange(N) * DX - N * DX / 2; X, Y = np.meshgrid(xs, xs, indexing='ij')
        _G.update(KX=KX, KY=KY, K=np.hypot(KX, KY), X=X, Y=Y, R=np.hypot(X, Y), PH=np.exp(6j * np.arctan2(KY, KX)) * (np.hypot(KX, KY) > 0))
    return _G


def order(u):
    """Sixfold orientation order of the pattern (|mean exp(6 i theta)| over the patterned region) and the patterned area."""
    g = grids(); sm = lambda a: gaussian_filter(a, 0.75 * A_LAT / DX, mode='wrap')
    z6 = sm(u * np.fft.ifft2(g['PH'] * np.fft.fft2(u))); env = np.sqrt(sm(u * u)); ok = env > 0.15
    if ok.sum() < 50:
        return np.nan, 0.0
    return float(np.abs((z6[ok] / np.abs(z6[ok])).mean())), float(ok.sum() * DX * DX)


def one(e0, R, rho0, eta, seed, g2=1.0, dt=0.5, a0=0.03):
    g = grids(); rng = np.random.default_rng(9000 + seed); Rr = R * A_LAT
    K2 = g['K'] ** 2; Lk = -(1 - K2) ** 2; E = np.exp(Lk * dt); Phi = np.where(np.abs(Lk) > 1e-8, (np.exp(Lk * dt) - 1) / np.where(np.abs(Lk) > 1e-8, Lk, 1), dt)
    eps = np.clip(e0 * (1 - g['R'] / Rr), -0.2, None); envl = np.exp(-g['R'] ** 2 / (2 * rho0 ** 2))
    iso = np.fft.ifft2(np.fft.fft2(rng.standard_normal((N, N))) * (np.abs(g['K'] - 1) < 0.15)).real; iso /= iso.std()
    th = rng.uniform(0, np.pi / 3); hexa = sum(np.cos(np.cos(th + j * np.pi / 3) * g['X'] + np.sin(th + j * np.pi / 3) * g['Y']) for j in range(3)) / np.sqrt(1.5)
    u = a0 * envl * (iso if np.isinf(eta) else hexa + eta * iso); uk = np.fft.fft2(u)
    T = 30 / e0 + 3 * Rr + 1.3 * np.log(0.03 / a0) / e0
    for n in range(int(T / dt)):
        uk = E * uk + Phi * sfft.fft2(eps * u + g2 * u * u - u ** 3); u = sfft.ifft2(uk).real
    o, area = order(u)
    return [e0, R, rho0, eta, seed, o, np.sqrt(area / np.pi) / A_LAT]


def cond(c):
    f = CACHE / f'spotdisc_e{c[0]:g}_R{c[1]:g}_rho{c[2]:g}_eta{c[3]:g}.npy'
    if not f.exists():
        np.save(f, np.array([one(*c, s) for s in SEEDS], float))
    return c


# second set: a weak spot (a0 = 1e-6 or 1e-10), so that the linear mode of the disc forms before anything is nonlinear, as in the ramp
WEAK = ([(e0, R, 3.0, 1e-6, 1.0) for e0 in (0.1, 0.2, 0.3) for R in RS] + [(0.2, R, 6.0, 1e-6, 1.0) for R in RS] + [(0.2, R, 3.0, 1e-10, 1.0) for R in RS]
        + [(0.2, R, 3.0, 1e-6, g2) for g2 in (0.7, 1.3) for R in RS])
WSEEDS = range(16)


def wname(c):
    return CACHE / f'spotweak_e{c[0]:g}_R{c[1]:g}_rho{c[2]:g}_a{c[3]:g}_g{c[4]:g}.npy'


def wcond(c):
    if not wname(c).exists():
        np.save(wname(c), np.array([one(c[0], c[1], c[2], np.inf, s, g2=c[4], a0=c[3]) for s in WSEEDS], float))
    return c


def load(c):
    return np.load(CACHE / f'spotdisc_e{c[0]:g}_R{c[1]:g}_rho{c[2]:g}_eta{c[3]:g}.npy')


if __name__ == '__main__':
    if sys.argv[1:] == ['run']:
        with ProcessPoolExecutor(2) as ex:
            for c in ex.map(cond, ETA + SCAN):
                print(c, flush=True)
    if sys.argv[1:] == ['weak']:
        with ProcessPoolExecutor(2) as ex:
            for c in ex.map(wcond, WEAK):
                print(c, flush=True)
    if not sys.argv[1:]:
        from scipy.optimize import minimize
        rows = []
        for c in SCAN + ETA:
            a_ = load(c); rows.append(['strong (a0 = 0.03)', c[0], c[1], c[2], c[3], 0.03, 1.0, len(a_), int((a_[:, 5] > 0.95).sum()), round(float(np.median(a_[:, 6])), 2)])
        W = {c: np.load(wname(c))[:, 5] > 0.95 for c in WEAK}
        for c in WEAK:
            rows.append(['weak', c[0], c[1], c[2], np.inf, c[3], c[4], len(W[c]), int(W[c].sum()), round(float(np.median(np.load(wname(c))[:, 6])), 2)])
        with open(DATA / 'spot_in_disc.csv', 'w', newline='') as fh:
            w = csv.writer(fh); w.writerow(['set', 'eps0', 'R_over_a', 'rho0', 'eta (inf = isotropic spot)', 'a0', 'g2', 'n_seeds', 'n_single_crystal', 'median_pattern_radius_over_a']); w.writerows(rows)
        cnt = lambda e0, rho0, a0, g2: [int(W[(e0, R, rho0, a0, g2)].sum()) for R in RS]
        print('weak isotropic spot, single crystals of 16; columns R/a =', RS)
        LINES = (('eps0 0.1', (0.1, 3.0, 1e-6, 1.0)), ('eps0 0.2', (0.2, 3.0, 1e-6, 1.0)), ('eps0 0.3', (0.3, 3.0, 1e-6, 1.0)), ('eps0 0.2, rho0 6', (0.2, 6.0, 1e-6, 1.0)),
                 ('eps0 0.2, a0 1e-10', (0.2, 3.0, 1e-10, 1.0)), ('eps0 0.2, g2 0.7', (0.2, 3.0, 1e-6, 0.7)), ('eps0 0.2, g2 1.3', (0.2, 3.0, 1e-6, 1.3)))
        ref = np.concatenate([W[(0.2, R, 3.0, 1e-6, 1.0)] for R in RS])
        for lab, c in LINES:
            o = np.concatenate([W[(c[0], R, c[1], c[2], c[3])] for R in RS])
            print(f' {lab:20s}', cnt(*c), f'; same verdict as eps0 0.2: {int((o == ref).sum())} of {len(ref)}' if c[0] == 0.2 and lab != 'eps0 0.2' else '')
        print('strong isotropic spot (a0 = 0.03), single crystals of 24:')
        for e0 in (0.1, 0.2, 0.3):
            for rho0 in (3.0, 6.0):
                print(f' eps0 {e0} rho0 {rho0}:', [r[8] for r in rows if r[0][0] == 's' and r[1] == e0 and r[3] == rho0 and np.isinf(r[4])])
        print('strong hexagon spot + eta * isotropic (eps0 0.2, rho0 4.5), of 24: eta = 0, 0.03, 0.1, 0.3, 1')
        for R in (4.0, 8.0):
            print(f' R {R} a:', [r[8] for r in rows if r[0][0] == 's' and r[2] == R and not np.isinf(r[4])])

        def half(sel, p=0.0):
            """Logistic fit of the verdict against ln(R eps0^p); returns nll and the value of R eps0^p at which half are single."""
            D = np.array([(c[0], c[1] * A_LAT, x) for c in WEAK if sel(c) for x in W[c]], float); y = D[:, 2]; x = np.log(D[:, 1]) + p * np.log(D[:, 0])
            f = lambda v: np.sum(np.logaddexp(0, -(v[0] - v[1] * x)) * y + np.logaddexp(0, v[0] - v[1] * x) * (1 - y))
            r = min((minimize(f, [b0 * np.median(x), b0], method='Nelder-Mead', options=dict(xatol=1e-6, fatol=1e-9, maxiter=4000)) for b0 in (2, 5, 10)), key=lambda r_: r_.fun)
            return r.fun, np.exp(r.x[0] / r.x[1])
        print('half of the runs single at:')
        for lab, c in LINES[1:]:
            h = half(lambda k, c=c: (k[0], k[2], k[3], k[4]) == c)[1]; print(f' {lab:20s} R = {h / A_LAT:.2f} a = {h * np.sqrt(c[0]) / 2:.1f} xi')
        base = lambda k: k[2:] == (3.0, 1e-6, 1.0)
        print(' eps0 = 0.2 and 0.3 together: nll with R/a', round(half(lambda k: base(k) and k[0] > 0.15, 0.0)[0], 1), ', with R/xi', round(half(lambda k: base(k) and k[0] > 0.15, 0.5)[0], 1))

        fig, ax = plt.subplots(1, 3, figsize=(7.4, 2.4)); cols = {0.1: '#9ecae1', 0.2: '#4292c6', 0.3: '#08306b'}; Ra = np.array(RS)
        for e0 in (0.1, 0.2, 0.3):
            fr = np.array(cnt(e0, 3.0, 1e-6, 1.0)) / 16
            ax[0].plot(Ra, fr, '-o', ms=3, lw=1, color=cols[e0], label=rf'$\varepsilon_0={e0:g}$'); ax[1].plot(Ra * A_LAT * np.sqrt(e0) / 2, fr, '-o', ms=3, lw=1, color=cols[e0])
        for lab, c, col, mk, ls in ((r'$g_2=0.7$', (0.2, 3.0, 1e-6, 0.7), '#E08A1E', 's', '-'), (r'$g_2=1$', (0.2, 3.0, 1e-6, 1.0), '#4292c6', 'o', '-'), (r'$g_2=1.3$', (0.2, 3.0, 1e-6, 1.3), '#c0392b', '^', '-'),
                                  (r'$g_2=1$, wider spot', (0.2, 6.0, 1e-6, 1.0), '#4292c6', 'o', '--'), (r'$g_2=1$, weaker spot', (0.2, 3.0, 1e-10, 1.0), '#4292c6', 'o', ':')):
            ax[2].plot(Ra, np.array(cnt(*c)) / 16, ls, marker=mk, ms=3, lw=1, color=col, mfc='none' if ls != '-' else col, label=lab)
        ax[0].set_xlabel(r'disc radius $R/a$'); ax[1].set_xlabel(r'disc radius / decay length, $R/\xi$'); ax[2].set_xlabel(r'disc radius $R/a$ ($\varepsilon_0=0.2$)')
        for k, a_ in enumerate(ax):
            a_.set_xscale('log'); a_.set_xticks([2, 5, 10, 20] if k == 1 else [1.5, 3, 5, 10]); a_.set_xticklabels(['2', '5', '10', '20'] if k == 1 else ['1.5', '3', '5', '10']); a_.minorticks_off()
            a_.set_ylim(-0.03, 1.03); a_.set_ylabel('single-crystal fraction'); a_.xaxis.label.set_size(8); a_.yaxis.label.set_size(8); a_.tick_params(labelsize=7)
            a_.text(-0.26, 1.05, 'abc'[k], transform=a_.transAxes, fontweight='bold', fontsize=10)
        ax[0].legend(fontsize=6.5, frameon=False, loc='lower left'); ax[2].legend(fontsize=6, frameon=False, loc='lower left')
        fig.tight_layout(); fig.savefig(FIG / 'fig40_spot_in_disc.png', dpi=400); plt.close(fig)
