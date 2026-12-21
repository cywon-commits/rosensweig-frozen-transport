"""How the largest defect-free front speed depends on the ramp rate (5.19: v-hat = xi-hat / t-hat ~ mu^(1/4)).

Same threshold front as script 20 (frt.sh.ramp_front, g2 = 1, 512^2, two seeds) at mu = 1e-4 and 3e-4; the
mu = 1e-3 sweep of script 20 joins from its cache.  For each mu: the uniform-ramp scales of script 17 (seed means of
eps-hat and xi6) give t-hat = eps-hat / mu and v-hat = xi6 / t-hat.  The onset speed v_c is the geometric mean of
the fastest front with no 5/7 cone in either seed and the slowest with one.  ~40 min on two cores.
Usage: python 23_front_vs_mu.py [--rerun]
"""
from _common import *
import numpy as np
import csv, sys
from concurrent.futures import ProcessPoolExecutor
from frt import sh

DX, N, G2 = np.pi / 4, 512, 1.0
VS = {1e-4: (0.03, 0.04, 0.05, 0.08, 0.12, 0.2, 0.3), 3e-4: (0.05, 0.08, 0.12, 0.2, 0.3, 0.5),
      1e-3: (0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 1.0, 2.0)}   # 0.04 and 0.3 added to narrow the onset brackets
SEEDS = (0, 1)


def cache(mu, v, seed):
    if mu == 1e-3:
        return CACHE / f'front_v{v:g}_s{seed}.npz'          # script 20's files
    return CACHE / f'front_mu{mu:g}_v{v:g}_s{seed}.npz'


def one(job):
    mu, v, seed = job
    f = cache(mu, v, seed)
    if f.exists() and '--rerun' not in sys.argv:
        return job, np.load(f)['u']
    u = sh.ramp_front(N=N, dx=DX, g2=G2, mu=mu, v=v, seed=seed)
    np.savez_compressed(f, u=u)
    return job, u


if __name__ == '__main__':
    jobs = [(mu, v, s) for mu, vs in VS.items() for v in vs for s in SEEDS]
    # longest first, so the two workers finish together
    jobs.sort(key=lambda j: -(0.5 / j[0] + 284 / j[1]))
    with ProcessPoolExecutor(max_workers=2) as ex:
        res = dict(ex.map(one, jobs))
    area = (N * DX) ** 2
    uni_d = list(csv.DictReader(open(DATA / 'sh_kz_defects.csv')))
    uni_x = list(csv.DictReader(open(DATA / 'sh_kz_orientation_length.csv')))
    rows, summ = [], []
    for mu, vs in VS.items():
        eh = np.mean([float(r['eps_hat']) for r in uni_d if float(r['g2']) == G2 and float(r['mu']) == mu])
        xi = np.mean([float(r['xi6']) for r in uni_x if float(r['g2']) == G2 and float(r['mu']) == mu])
        rho_u = np.mean([float(r['defect_density_per_area']) for r in uni_d if float(r['g2']) == G2 and float(r['mu']) == mu])
        th = eh / mu; vhat = xi / th
        clean = []
        for v in vs:
            dens = []
            for s in SEEDS:
                st = sh.defect_stats(res[(mu, v, s)], DX)
                d = (st['n5'] + st['n7'] + st['n_other']) / area
                dens.append(d)
                rows.append([mu, v, s, st['n_peaks'], st['n5'] + st['n7'] + st['n_other'], d])
            clean.append(max(dens) == 0)
        vc_lo = max([v for v, c in zip(vs, clean) if c], default=np.nan)
        vc_hi = min([v for v, c in zip(vs, clean) if not c], default=np.nan)
        vcg = float(np.sqrt(vc_lo * vc_hi))
        summ.append([mu, round(eh, 4), round(xi, 1), round(th, 0), round(vhat, 3), vc_lo, vc_hi,
                     round(vcg, 3), rho_u, round(mu / vc_hi, 5), round(mu / vc_lo, 5)])
        print(summ[-1], flush=True)
    with open(DATA / 'front_vs_mu.csv', 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['mu', 'front_speed_v', 'seed', 'n_cones', 'n_defect_cones', 'defect_density_per_area'])
        w.writerows(rows)
    with open(DATA / 'front_vs_mu_summary.csv', 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['mu', 'eps_hat_uniform', 'xi6_uniform', 't_hat', 'v_hat_xi_over_t', 'fastest_clean_v',
                    'slowest_defective_v', 'v_c_geometric_mean', 'uniform_defect_density',
                    'critical_eps_gradient_low_mu_over_vhi', 'critical_eps_gradient_high_mu_over_vlo'])
        w.writerows(summ)
    mus = np.array([s[0] for s in summ]); vc = np.array([s[7] for s in summ]); vh = np.array([s[4] for s in summ])
    print('exponent of v_c:', np.polyfit(np.log(mus), np.log(vc), 1)[0], ' of v_hat:', np.polyfit(np.log(mus), np.log(vh), 1)[0])

    fig, ax = plt.subplots(1, 2, figsize=(6.6, 2.7))
    cols = {1e-4: '#1f5fa8', 3e-4: '#00a087', 1e-3: '#C0392B'}
    labs = {1e-4: r'$\mu=10^{-4}$', 3e-4: r'$\mu=3\times10^{-4}$', 1e-3: r'$\mu=10^{-3}$'}
    for s_ in summ:
        mu, rho_u = s_[0], s_[8]
        vs = np.array(VS[mu])
        dm = np.array([np.mean([r[5] for r in rows if r[0] == mu and r[1] == v]) for v in vs])
        ax[0].plot(mu / vs, np.maximum(dm / rho_u, 3e-3), 'o-', ms=3, lw=0.9, color=cols[mu], label=labs[mu])
    ax[0].axhline(1, color='#6B6B6B', lw=0.7, ls='--')
    ax[0].text(1.2e-2, 1.2, 'uniform ramp', fontsize=6, color='#6B6B6B')
    ax[0].text(6e-3, 3.6e-3, 'none (drawn at 3e-3)', fontsize=6, color='#6B6B6B')
    ax[0].set_xscale('log'); ax[0].set_yscale('log'); ax[0].set_ylim(2e-3, 3)
    ax[0].set_xlabel(r'gradient of $\varepsilon$ behind the front, $\mu/v$'); ax[0].set_ylabel('defect density / uniform ramp')
    ax[0].legend(fontsize=6, frameon=False, loc='lower left')
    mm = np.logspace(np.log10(6e-5), np.log10(1.6e-3), 20)
    for s_ in summ:
        ax[1].plot([s_[0], s_[0]], [s_[5], s_[6]], '-', color=cols[s_[0]], lw=2.2, alpha=0.5)
    ax[1].plot(mus, vc, 'o', ms=4, color='#333333', label=r'onset $v_c$ (bar: bracket)')
    ax[1].plot(mus, vh, 's', ms=4, mfc='none', color='#E08A1E', label=r'$\hat\xi/\hat t$ of uniform ramp')
    ax[1].plot(mm, vc[-1] * (mm / mus[-1]) ** 0.25, ':', color='#6B6B6B', lw=0.9, label=r'$\propto\mu^{1/4}$')
    ax[1].plot(mm, mm / 0.004, '--', color='#6B6B6B', lw=0.7, label=r'$\mu/v=0.004$')
    ax[1].set_xscale('log'); ax[1].set_yscale('log')
    ax[1].set_xlabel(r'ramp rate $\mu$'); ax[1].set_ylabel('front speed')
    ax[1].legend(fontsize=6, frameon=False, loc='upper left')
    fig.tight_layout()
    for k, a_ in enumerate(ax):
        a_.text(-0.24, 1.04, 'ab'[k], transform=a_.transAxes, fontweight='bold', fontsize=10)
    fig.savefig(FIG / 'fig21_front_vs_mu.png', dpi=400)
    plt.close(fig)
