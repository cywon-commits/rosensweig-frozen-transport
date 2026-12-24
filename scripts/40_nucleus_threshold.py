"""Which speed decides whether an unseeded ramp front starts as one crystal?

Same ramp and noise as script 32 (eps = -0.2 + mu t - (mu / v) r, additive noise F = 1e-10, 256^2 box), but each run is
stopped when the ordered patch has reached the area of a disc of radius 8 a, so that the verdict (psi6 phase order of
the cones inside the patch > 0.95) does not depend on a fixed threshold radius.  Recorded: the local eps at the centre
when the pattern first becomes nonlinear (eps_jump).
Sets: g2 = 1 with mu = 3e-3 ... 1e-4; g2 = 0.5 and 1.5 at mu = 1e-3 (the hexagon front speed is proportional to g2).
Usage: python 40_nucleus_threshold.py run | (no argument: table and figure)
"""
from _common import *
import numpy as np, csv, sys, importlib.util
from pathlib import Path
import scipy.fft as sfft
from scipy.ndimage import gaussian_filter
from concurrent.futures import ProcessPoolExecutor
from frt import sh

spec = importlib.util.spec_from_file_location('s32', Path(__file__).with_name('32_front_nucleus.py'))
s32 = importlib.util.module_from_spec(spec); spec.loader.exec_module(s32)
N, DX, A_LAT = 256, np.pi / 4, 4 * np.pi / np.sqrt(3)
VS = (0.05, 0.1, 0.15, 0.2, 0.3, 0.45)
COND = [(1.0, mu, v) for mu in (3e-3, 1e-3, 3e-4, 1e-4) for v in VS] + [(g2, 1e-3, v) for g2 in (0.5, 1.5) for v in VS]
SEEDS = range(16)
AREA = np.pi * (8 * A_LAT) ** 2


def one(g2, mu, v, seed, F=1e-10, dt=0.5, floor=-0.2, emax=0.3):
    rng = np.random.default_rng(5000 + seed); KX, KY = sh.wavenumbers(N, DX)
    K2 = (KX ** 2 + KY ** 2).astype(np.float32); Lk = -(1 - K2) ** 2; E = np.exp(Lk * dt).astype(np.float32)
    Phi = np.where(np.abs(Lk) > 1e-8, (np.exp(Lk * dt) - 1) / np.where(np.abs(Lk) > 1e-8, Lk, 1), dt).astype(np.float32)
    x = np.abs(np.arange(N) * DX - N * DX / 2); R = np.hypot(x[:, None], x[None]).astype(np.float32)
    u = (1e-6 * rng.standard_normal((N, N))).astype(np.float32); uk = sfft.rfft2(u); namp = np.float32(np.sqrt(2 * F * dt) / DX)
    tj = np.nan; n = 0; nmax = int((-floor / mu + (emax - floor) / mu) / dt)
    while n < nmax:
        t = n * dt; n += 1
        eps = np.clip(floor + mu * t - (mu / v) * R, floor, emax).astype(np.float32)
        uk = E * uk + Phi * sfft.rfft2(eps * u + g2 * u * u - u * u * u); u = sfft.irfft2(uk, s=(N, N)).astype(np.float32)
        u = u + namp * rng.standard_normal((N, N)).astype(np.float32); uk = sfft.rfft2(u)
        if n % 10 == 0:
            if np.isnan(tj):
                if np.abs(u).max() > 0.3:
                    tj = t + floor / mu
            elif n % 20 == 0:
                env = np.sqrt(gaussian_filter(u * u, 4 / DX, mode='wrap'))
                if (env > 0.15).sum() * DX * DX >= AREA:
                    break
    ro, q = s32.analyse(u)
    if q is None:
        return [g2, mu, v, seed, mu * tj, ro, 0, 0, np.nan, t + floor / mu]
    nA, kA, oA = s32.ring(q, 0, ro - 1.5 * A_LAT)
    return [g2, mu, v, seed, round(float(mu * tj), 5), round(ro, 1), nA, kA, round(oA, 4), round(t + floor / mu, 1)]


def cond(c):
    f = CACHE / f'nucthr_g{c[0]:g}_mu{c[1]:g}_v{c[2]:g}.npy'
    if not f.exists():
        np.save(f, np.array([one(*c, s) for s in SEEDS], float))
    return c


if __name__ == '__main__':
    if sys.argv[1:] == ['run']:
        with ProcessPoolExecutor(2) as ex:
            for c in ex.map(cond, sorted(COND, key=lambda c: -c[1])):
                print(c, flush=True)
    else:
        from scipy.optimize import minimize
        T = {c: np.load(CACHE / f'nucthr_g{c[0]:g}_mu{c[1]:g}_v{c[2]:g}.npy') for c in COND}
        with open(DATA / 'nucleus_threshold.csv', 'w', newline='') as fh:
            w = csv.writer(fh)
            w.writerow(['g2', 'mu', 'v', 'n_seeds', 'n_single_crystal', 'median_psi6_order', 'median_eps_jump', 'median_ordered_radius', 'median_cones', 'valid'])
            for c in COND:
                a_ = T[c]; w.writerow([*c, len(a_), int(np.sum(a_[:, 8] > 0.95)), round(float(np.nanmedian(a_[:, 8])) if np.isfinite(a_[:, 8]).any() else np.nan, 3),
                                       round(float(np.nanmedian(a_[:, 4])), 4), float(np.median(a_[:, 5])), float(np.median(a_[:, 6])), int(c[1] < 2e-3)])   # mu = 3e-3 nucleates above the cap eps = 0.3

        def half(g2, mu):
            vs = np.array(VS); n = np.array([np.sum(T[(g2, mu, v)][:, 8] > 0.95) for v in VS]); m = np.array([len(T[(g2, mu, v)]) for v in VS]); lv = np.log(vs)

            def nll(p):
                q = np.clip(1 / (1 + np.exp((lv - p[0]) / abs(p[1]))), 1e-6, 1 - 1e-6); return -np.sum(n * np.log(q) + (m - n) * np.log(1 - q))
            r = minimize(nll, [np.log(0.12), 0.3], method='Nelder-Mead')
            grid = np.linspace(np.log(0.02), np.log(0.6), 300)
            prof = np.array([minimize(lambda s: nll([g, s[0]]), [abs(r.x[1])], method='Nelder-Mead').fun for g in grid]); ok = grid[prof < r.fun + 1.92]
            return n / m, float(np.exp(r.x[0])), float(np.exp(ok.min())), float(np.exp(ok.max()))

        H = {k: half(*k) for k in ((1.0, 1e-3), (1.0, 3e-4), (1.0, 1e-4), (0.5, 1e-3), (1.5, 1e-3))}
        with open(DATA / 'nucleus_threshold_half.csv', 'w', newline='') as fh:
            w = csv.writer(fh); w.writerow(['g2', 'mu', 'v_half', 'low', 'high'])
            for k, h in H.items():
                w.writerow([*k, round(h[1], 4), round(h[2], 4), round(h[3], 4)]); print(k, [round(x, 3) for x in h[1:]])
        FS = [r for r in csv.DictReader(open(DATA / 'hexagon_front_speed.csv'))]
        fig, ax = plt.subplots(1, 4, figsize=(7.6, 2.3))
        e = np.linspace(-0.059, 0.3, 200); ax[0].plot(e, (-1 + 3 * np.sqrt(1 + 15 * e)) / np.sqrt(15), '-', color='#333333', lw=1, label='amplitude equation')
        ax[0].plot(e[e > 0], 4 * np.sqrt(e[e > 0]), ':', color='#999999', lw=1, label=r'linear spreading $4\sqrt{\varepsilon}$')
        for o, mk, col, lab in (('k', 'o', '#1f5fa8', r'normal $\parallel\mathbf{k}$'), ('a', 's', '#E08A1E', r'normal $\perp\mathbf{k}$')):
            q = np.array([(float(r['eps']), float(r['front_speed'])) for r in FS if r['g2'] == '1.0' and r['orientation'] == o])
            ax[0].plot(q[:, 0], q[:, 1], mk, ms=3, mfc='none', mec=col, label=lab)
            q = np.array([(float(r['g2']), float(r['front_speed'])) for r in FS if float(r['eps']) == 0 and r['orientation'] == o])
            ax[1].plot(q[:, 0], q[:, 1], mk, ms=4, mfc='none', mec=col)
        ax[0].set_xlabel(r'$\varepsilon$'); ax[0].set_ylabel('hexagon front speed'); ax[0].legend(fontsize=5.5, frameon=False, loc='upper left'); ax[0].set_ylim(0, 2.6)
        g = np.linspace(0, 1.6, 10); ax[1].plot(g, 2 * g / np.sqrt(15), '-', color='#333333', lw=1); ax[1].text(0.1, 0.8, r'$2g_2/\sqrt{15}$', fontsize=7)
        for (g2, mu), col in (((1.0, 1e-3), '#c0392b'), ((0.5, 1e-3), '#c0392b'), ((1.5, 1e-3), '#c0392b')):
            h = H[(g2, mu)]; ax[1].errorbar([g2], [h[1]], yerr=[[h[1] - h[2]], [h[3] - h[1]]], fmt='D', ms=3.5, color=col, capsize=2, lw=0.8)
        ax[1].text(0.85, 0.2, 'threshold speed\nof the ramp', fontsize=6, color='#c0392b'); ax[1].set_xlabel(r'$g_2$'); ax[1].set_ylabel(r'speed at $\varepsilon=0$'); ax[1].set_ylim(0, 1.0); ax[1].set_xlim(0, 1.7)
        for mu, col, mk in ((1e-3, '#1f5fa8', 'o'), (3e-4, '#E08A1E', 's'), (1e-4, '#00a087', '^')):
            ax[2].plot(VS, H[(1.0, mu)][0], '-', marker=mk, ms=3.5, lw=1, color=col, label=rf'$\mu={mu:g}$')
        ax[2].set_xscale('log'); ax[2].set_xticks([0.05, 0.1, 0.2, 0.45]); ax[2].set_xticklabels(['0.05', '0.1', '0.2', '0.45']); ax[2].minorticks_off(); ax[2].set_xlabel(r'threshold speed $v$'); ax[2].set_ylabel('single-crystal fraction'); ax[2].legend(fontsize=6, frameon=False); ax[2].set_ylim(-0.03, 1.03)
        mus = np.array([1e-3, 3e-4, 1e-4]); hv = np.array([H[(1.0, m)][1:] for m in mus])
        ax[3].errorbar(mus, hv[:, 0], yerr=[hv[:, 0] - hv[:, 1], hv[:, 2] - hv[:, 0]], fmt='o', ms=4, color='#333333', capsize=2, lw=0.8)
        mm = np.array([7e-5, 1.4e-3]); ax[3].plot(mm, hv[0, 0] * (mm / 1e-3) ** 0.25, '--', color='#999999', lw=1); ax[3].text(8e-5, 0.062, r'$\propto\mu^{1/4}$', fontsize=7, color='#777777')
        ax[3].set_xscale('log'); ax[3].set_yscale('log'); ax[3].set_ylim(0.05, 0.3); ax[3].set_yticks([0.05, 0.1, 0.2, 0.3]); ax[3].set_yticklabels(['0.05', '0.1', '0.2', '0.3']); ax[3].minorticks_off()
        ax[3].set_xlabel(r'ramp rate $\mu$'); ax[3].set_ylabel('half-probability speed')
        for k, a_ in enumerate(ax):
            a_.xaxis.label.set_size(8); a_.yaxis.label.set_size(7.5); a_.tick_params(labelsize=6.5)
            a_.text(-0.34, 1.06, 'abcd'[k], transform=a_.transAxes, fontweight='bold', fontsize=10)
        fig.tight_layout(w_pad=0.5); fig.savefig(FIG / 'fig37_front_speed_and_threshold.png', dpi=400); plt.close(fig)
