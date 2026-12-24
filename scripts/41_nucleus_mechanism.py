"""What sets the threshold speed of the unseeded ramp?  Three probes at mu = 1e-3 (ramp and noise as in script 40):
 (1) g2 = 0.7 ... 1.3 in steps of 0.15;
 (2) noise strength F = 1e-14, 1e-10, 1e-6 at g2 = 1;
 (3) time resolution: the psi6 phase order of the cones in the ordered patch when its area first equals that of a
     disc of radius 3.5, 5, 6.5 and 8 a, and the distance of the first nonlinear spot from the centre.
Usage: python 41_nucleus_mechanism.py run | (no argument: table and figure)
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
MU = 1e-3
STAGES = (3.5, 5.0, 6.5, 8.0)
COND = [(g2, 1e-10, v) for g2 in (0.7, 0.85, 1.0, 1.15, 1.3) for v in VS] + [(1.0, F, v) for F in (1e-14, 1e-6) for v in VS]
SEEDS = range(16)


def one(g2, F, v, seed, mu=MU, dt=0.5, floor=-0.2, emax=0.3, N=N, STAGES=STAGES):
    rng = np.random.default_rng(7000 + seed); KX, KY = sh.wavenumbers(N, DX)
    K2 = (KX ** 2 + KY ** 2).astype(np.float32); Lk = -(1 - K2) ** 2; E = np.exp(Lk * dt).astype(np.float32)
    Phi = np.where(np.abs(Lk) > 1e-8, (np.exp(Lk * dt) - 1) / np.where(np.abs(Lk) > 1e-8, Lk, 1), dt).astype(np.float32)
    xs = np.arange(N) * DX - N * DX / 2; R = np.hypot(xs[:, None], xs[None]).astype(np.float32)
    u = (1e-6 * rng.standard_normal((N, N))).astype(np.float32); uk = sfft.rfft2(u); namp = np.float32(np.sqrt(2 * F * dt) / DX)
    tj = np.nan; rn = np.nan; n = 0; nmax = int((-floor / mu + (emax - floor) / mu) / dt); k = 0; out = []
    while n < nmax and k < len(STAGES):
        t = n * dt; n += 1
        eps = np.clip(floor + mu * t - (mu / v) * R, floor, emax).astype(np.float32)
        uk = E * uk + Phi * sfft.rfft2(eps * u + g2 * u * u - u * u * u); u = sfft.irfft2(uk, s=(N, N)).astype(np.float32)
        u = u + namp * rng.standard_normal((N, N)).astype(np.float32); uk = sfft.rfft2(u)
        if n % 10 == 0:
            if np.isnan(tj):
                if np.abs(u).max() > 0.3:
                    tj = t + floor / mu; rn = float(R.flat[np.argmax(np.abs(u))])
            else:
                env = np.sqrt(gaussian_filter(u * u, 4 / DX, mode='wrap')); area = (env > 0.15).sum() * DX * DX
                while k < len(STAGES) and area >= np.pi * (STAGES[k] * A_LAT) ** 2:
                    ro, q = s32.analyse(u)
                    if q is None:
                        out += [np.nan, 0, mu * (t + floor / mu)]
                    else:
                        nA, kA, oA = s32.ring(q, 0, ro - 1.0 * A_LAT); out += [oA, nA, mu * (t + floor / mu)]
                    k += 1
    out += [np.nan, 0, np.nan] * (len(STAGES) - k)
    return [g2, F, v, seed, mu * tj, rn] + out


def cond(c):
    f = CACHE / f'nucmech_g{c[0]:g}_F{c[1]:g}_v{c[2]:g}.npy'
    if not f.exists():
        np.save(f, np.array([one(*c, s) for s in SEEDS], float))
    return c


# (4) is the verdict scale-free?  The supercritical disc at nucleation has radius R_u = v eps_jump / mu, which grows as mu falls;
# larger boxes and patch radii up to 20 a for mu = 3e-4 and 1e-4 (and 12 a for mu = 1e-3)
BIG = [(1e-3, 256, (4, 6, 8, 10, 12)), (3e-4, 512, (4, 8, 12, 16, 20)), (1e-4, 512, (4, 8, 12, 16, 20))]


def big(job):
    mu, n, stages, v = job
    f = CACHE / f'nucbig_mu{mu:g}_v{v:g}.npy'
    if not f.exists():
        np.save(f, np.array([one(1.0, 1e-10, v, s, mu=mu, N=n, STAGES=stages) for s in SEEDS], float))
    return job


def big512(v):
    f = CACHE / f'nucbig512_mu0.001_v{v:g}.npy'
    if not f.exists():
        np.save(f, np.array([one(1.0, 1e-10, v, s, mu=1e-3, N=512, STAGES=(4, 8, 12, 16, 20)) for s in SEEDS], float))
    return v


if __name__ == '__main__':
    if sys.argv[1:] == ['big512']:                                  # mu = 1e-3 in the 512^2 box as well: is the 256^2 box large enough?
        with ProcessPoolExecutor(2) as ex:
            for j in ex.map(big512, VS):
                print(j, flush=True)
    if sys.argv[1:] == ['big']:
        with ProcessPoolExecutor(2) as ex:
            for j in ex.map(big, [(mu, n, st, v) for mu, n, st in BIG for v in VS]):
                print(j[0], j[3], flush=True)
    if sys.argv[1:] == ['run']:
        with ProcessPoolExecutor(2) as ex:
            for c in ex.map(cond, COND):
                print(c, flush=True)
    if not sys.argv[1:]:
        def last_order(a_, ns):
            o = np.full(len(a_), np.nan)
            for j in range(ns):
                x = a_[:, 6 + 3 * j]; o = np.where(np.isfinite(x), x, o)
            return o
        rows = []; M = {}
        for c in COND:
            a_ = np.load(CACHE / f'nucmech_g{c[0]:g}_F{c[1]:g}_v{c[2]:g}.npy'); M[c] = last_order(a_, 4) > 0.95
            rows.append(['256', c[0], MU, c[1], c[2], len(a_), int(M[c].sum()), round(float(np.nanmedian(a_[:, 4])), 4)])
        for mu, n, st in BIG:
            for v in VS:
                f = CACHE / f'nucbig_mu{mu:g}_v{v:g}.npy'
                if f.exists():
                    a_ = np.load(f); rows.append([str(n), 1.0, mu, 1e-10, v, len(a_), int((last_order(a_, 5) > 0.95).sum()), round(float(np.nanmedian(a_[:, 4])), 4)])
        for v in VS:
            f = CACHE / f'nucbig512_mu0.001_v{v:g}.npy'
            if f.exists():
                a_ = np.load(f); rows.append(['512', 1.0, 1e-3, 1e-10, v, len(a_), int((last_order(a_, 5) > 0.95).sum()), round(float(np.nanmedian(a_[:, 4])), 4)])
        for r in csv.DictReader(open(DATA / 'nucleus_threshold.csv')):               # script 40 (other seeds, 256^2, verdict at 8 a)
            if r['valid'] == '1':
                rows.append(['256 (script 40)', float(r['g2']), float(r['mu']), 1e-10, float(r['v']), int(r['n_seeds']), int(r['n_single_crystal']), float(r['median_eps_jump'])])
        with open(DATA / 'nucleus_mechanism.csv', 'w', newline='') as fh:
            w = csv.writer(fh); w.writerow(['box', 'g2', 'mu', 'noise_F', 'v', 'n_seeds', 'n_single_crystal', 'median_eps_jump', 'Ru_over_a', 'Ru_over_xi_lin'])
            for r in rows:
                Ru = r[4] * r[7] / r[2]; w.writerow(r + [round(Ru / A_LAT, 2), round(Ru * np.sqrt(r[7]) / 2, 2)])
        ref = np.concatenate([M[(1.0, 1e-10, v)] for v in VS])
        for g2 in (0.7, 0.85, 1.15, 1.3):
            print('g2', g2, 'same verdict as g2 = 1 in', int((np.concatenate([M[(g2, 1e-10, v)] for v in VS]) == ref).sum()), 'of 96 runs')
        fig, ax = plt.subplots(1, 3, figsize=(7.4, 2.4))
        for g2, col in zip((0.7, 0.85, 1.0, 1.15, 1.3), ('#9ecae1', '#4292c6', '#08519c', '#f4a030', '#c0392b')):
            ax[0].plot(VS, [M[(g2, 1e-10, v)].mean() for v in VS], '-o', ms=3, lw=1, color=col, label=rf'$g_2={g2:g}$')
        for F, col, mk in ((1e-14, '#00a087', '^'), (1e-10, '#08519c', 'o'), (1e-6, '#8a5fbf', 's')):
            ax[1].plot(VS, [M[(1.0, F, v)].mean() for v in VS], '-', marker=mk, ms=3.5, lw=1, color=col, label=rf'$F=10^{{{int(np.log10(F))}}}$')
        for lab, sel, col, mk in ((r'$\mu=10^{-3}$, three $F$', lambda r: r[0] == '256' and r[1] == 1.0, '#08519c', 'o'), (r'$\mu=3\times10^{-4}$', lambda r: r[2] == 3e-4 and r[1] == 1.0, '#E08A1E', 's'),
                                  (r'$\mu=10^{-4}$', lambda r: r[2] == 1e-4 and r[1] == 1.0, '#00a087', '^')):
            q = np.array([(r[4] * r[7] / r[2] * np.sqrt(r[7]) / 2, r[6] / r[5]) for r in rows if sel(r)])
            ax[2].plot(q[:, 0], q[:, 1], mk, ms=3.5, mfc='none', mec=col, label=lab)
        for a_ in ax[:2]:
            a_.set_xscale('log'); a_.set_xticks([0.05, 0.1, 0.2, 0.45]); a_.set_xticklabels(['0.05', '0.1', '0.2', '0.45']); a_.minorticks_off(); a_.set_xlabel(r'threshold speed $v$')
        ax[2].set_xscale('log'); ax[2].set_xlabel(r'disc radius at nucleation / coherence length'); ax[2].set_xticks([2, 5, 10, 20, 50]); ax[2].set_xticklabels(['2', '5', '10', '20', '50']); ax[2].minorticks_off()
        for k, a_ in enumerate(ax):
            a_.set_ylim(-0.03, 1.03); a_.set_ylabel('single-crystal fraction'); a_.legend(fontsize=6, frameon=False)
            a_.xaxis.label.set_size(8); a_.yaxis.label.set_size(8); a_.tick_params(labelsize=7); a_.text(-0.26, 1.05, 'abc'[k], transform=a_.transAxes, fontweight='bold', fontsize=10)
        fig.tight_layout(); fig.savefig(FIG / 'fig38_nucleus_mechanism.png', dpi=400); plt.close(fig)
