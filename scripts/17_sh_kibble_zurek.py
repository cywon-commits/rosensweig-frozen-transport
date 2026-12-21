"""Kibble-Zurek defect formation in ramped hexagonal Swift-Hohenberg patterns (frt.sh).

du/dt = eps(t) u - (1 + lap)^2 u + g2 u^2 - u^3 + noise, eps = -0.2 + mu t, 512^2 grid (dx = pi/4, about
3500 cones), noise F = 1e-10.  The ramp stops at twice the freeze-out eps_hat (a time ~ eps_hat/mu after the
jump, which scales like the KZ time), capped at eps = 0.6.  Defects: Delaunay coordination of the pattern's
maxima (5- and 7-fold cones).  Mean field predicts eps_hat ~ mu^(1/2) and defect density ~ mu^(1/2).
Also the orientation correlation length xi6 (1/e length of the psi6 correlation).  The fits use
mu <= 1e-3: at mu = 3e-3 the jump comes so late (eps ~ 0.26) that stripes mix in (other coordinations).
Result: eps_hat ~ mu^0.54 (KZ 1/2 with its logarithm), but the 5/7 density follows rho ~ 1/xi6 (grain-boundary
lines, not points), so it scales like the domain size, ~ mu^0.15-0.2, for every g2.
Final fields are kept in cache/sh_*.npz for the transport script (18).  ~25 min.
Usage: python 17_sh_kibble_zurek.py [--rerun]
"""
from _common import *
import numpy as np
import csv, sys
from concurrent.futures import ProcessPoolExecutor
from frt import sh

DX, N = np.pi / 4, 512
G2S = (0.6, 1.0, 1.5)
MUS = (3e-5, 1e-4, 3e-4, 1e-3, 3e-3)
SEEDS = (0, 1, 2)


def one(job):
    g2, mu, seed = job
    f = CACHE / f'sh_g{g2}_mu{mu:g}_s{seed}.npz'
    if f.exists() and '--rerun' not in sys.argv:
        d = np.load(f)
        return job, float(d['eps_hat']), float(d['eps_end']), d['u']
    u, eh, ee, _ = sh.ramp(N=N, dx=DX, g2=g2, mu=mu, seed=seed, eps_max=0.6)
    np.savez_compressed(f, u=u, eps_hat=eh if eh is not None else np.nan, eps_end=ee)
    return job, eh, ee, u


if __name__ == '__main__':
    jobs = [(g2, mu, s) for g2 in G2S for mu in MUS for s in SEEDS]
    with ProcessPoolExecutor(max_workers=2) as ex:
        res = list(ex.map(one, jobs))
    area = (N * DX) ** 2
    rows = []
    for (g2, mu, s), eh, ee, u in res:
        st = sh.defect_stats(u, DX)
        rows.append([g2, mu, s, eh, round(ee, 4), st['n_peaks'], st['n5'], st['n7'], st['n_other'],
                     round(st['defect_fraction'], 4), (st['n5'] + st['n7'] + st['n_other']) / area])
        print(rows[-1], flush=True)
    with open(DATA / 'sh_kz_defects.csv', 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['g2', 'mu', 'seed', 'eps_hat', 'eps_end', 'n_cones', 'n5', 'n7', 'n_other_coordination',
                    'defect_fraction', 'defect_density_per_area'])
        w.writerows(rows)
    XI = {}
    for (g2, mu, s), eh, ee, u in res:
        if mu <= 1e-3:
            XI[(g2, mu, s)] = sh.orientation_length(u, DX)[0]
    with open(DATA / 'sh_kz_orientation_length.csv', 'w', newline='') as fh:
        w = csv.writer(fh); w.writerow(['g2', 'mu', 'seed', 'xi6'])
        for k, v in XI.items():
            w.writerow([*k, round(v, 2)])
    R = np.array([[r[0], r[1], r[3], r[10]] for r in rows], float)
    fits = []
    mus = np.array([m_ for m_ in MUS if m_ <= 1e-3])
    for g2 in G2S:
        m = R[:, 0] == g2
        eh = np.array([np.nanmean(R[m & (R[:, 1] == mu), 2]) for mu in mus])
        rd = np.array([np.mean(R[m & (R[:, 1] == mu), 3]) for mu in mus])
        se = np.array([np.std(R[m & (R[:, 1] == mu), 3]) for mu in mus])
        xi = np.array([np.mean([XI[(g2, mu, s)] for s in SEEDS]) for mu in mus])
        pe = np.polyfit(np.log(mus), np.log(eh), 1)[0]
        pd = np.polyfit(np.log(mus), np.log(rd), 1)[0]
        px = np.polyfit(np.log(mus), np.log(xi), 1)[0]
        fits.append((g2, pe, pd, eh, rd, se, xi, px))
        print(f'g2={g2}: eps_hat ~ mu^{pe:.2f}, defect density ~ mu^{pd:.2f}, xi6 ~ mu^{px:.2f}, '
              f'rho*xi6 = {np.round(rd * xi, 4).tolist()}, rho*xi6^2 = {np.round(rd * xi ** 2, 2).tolist()}', flush=True)
    with open(DATA / 'sh_kz_exponents.csv', 'w', newline='') as fh:
        w = csv.writer(fh); w.writerow(['g2', 'exponent_eps_hat', 'exponent_defect_density', 'exponent_xi6', 'fit_range_mu'])
        for f in fits:
            w.writerow([f[0], round(f[1], 3), round(f[2], 3), round(f[7], 3), '3e-5..1e-3'])

    fig, ax = plt.subplots(1, 3, figsize=(7.4, 2.6), gridspec_kw=dict(width_ratios=[1, 1, 1]))
    cols = {0.6: '#1f5fa8', 1.0: '#00a087', 1.5: '#E08A1E'}
    for g2, pe, pd, eh, rd, se, xi, px in fits:
        ax[0].plot(mus, eh, 'o-', ms=3.5, lw=0.9, color=cols[g2], label=fr'$g_2={g2:g}$: {pe:.2f}')
        ax[1].errorbar(mus, rd, yerr=se, fmt='o-', ms=3.5, lw=0.9, capsize=2, color=cols[g2], label=fr'$\rho$, $g_2={g2:g}$: {pd:.2f}')
        ax[1].plot(mus, rd[0] * xi[0] / xi, 's--', ms=3, lw=0.8, mfc='none', color=cols[g2])
    ax[0].plot(mus, 0.15 * (mus / 1e-3) ** 0.5, color='#6B6B6B', lw=0.8, ls='--', label=r'$\mu^{1/2}$')
    r0 = np.mean([f[4][-1] for f in fits])
    ax[1].plot(mus, r0 * (mus / 1e-3) ** 0.5, color='#6B6B6B', lw=0.8, ls='--', label=r'$\mu^{1/2}$ (points)')
    for a_ in ax[:2]:
        a_.set_xscale('log'); a_.set_yscale('log'); a_.set_xlabel(r'ramp rate $\mu$')
        a_.legend(fontsize=5.8, frameon=False, loc='upper left')
    ax[1].set_ylim(1e-3, 3e-2)
    ax[0].set_ylabel(r'freeze-out $\hat\varepsilon$'); ax[0].set_title('jump', fontsize=8)
    ax[1].set_ylabel('5/7 cones per area'); ax[1].set_title(r'filled: $\rho$; open: $\propto 1/\xi_6$', fontsize=8)
    u = np.load(CACHE / 'sh_g1.0_mu0.0001_s0.npz')['u']
    n = 160
    ax[2].imshow(u[:n, :n].T, cmap='gray', origin='lower', extent=[0, n * DX, 0, n * DX])
    P = sh.peaks(u, DX)
    z = sh.coordination(P, N * DX)
    sel = (P[:, 0] < n * DX) & (P[:, 1] < n * DX)
    for zz, c_, mk_ in [(5, '#C0392B', 'o'), (7, '#1f5fa8', 's')]:
        q = sel & (z == zz)
        ax[2].plot(P[q, 0], P[q, 1], mk_, ms=3.2, mfc='none', mew=0.9, color=c_, label=f'{zz}-fold')
    ax[2].set_xlabel('x'); ax[2].set_ylabel('y'); ax[2].set_title(r'$g_2=1$, $\mu=10^{-4}$', fontsize=8)
    ax[2].legend(fontsize=6, frameon=True, loc='upper right', framealpha=0.85)
    fig.tight_layout()
    for k, a_ in enumerate(ax):
        a_.text(-0.25, 1.06, 'abc'[k], transform=a_.transAxes, fontweight='bold', fontsize=10)
    fig.savefig(FIG / 'fig15_sh_kibble_zurek.png', dpi=400)
    plt.close(fig)
