"""Inhomogeneous Kibble-Zurek: a threshold front grown from one point (frt.sh.ramp_front).

eps(x, t) = clip(-0.2 + mu t - (mu / v) r(x), -0.2, 0.3), so eps = 0 sweeps outward at speed v.  Same g2 = 1,
mu = 1e-3, 512^2 box as script 17.  If the front is slow compared with the speed at which the ordered region can
follow (v-hat ~ xi-hat / t-hat of the uniform ramp), the whole box inherits the orientation of the first nucleus.
Compared with the uniform ramp at the same mu (script 17).  ~10 min.  Usage: python 20_front_ramp.py [--rerun]
"""
from _common import *
import numpy as np
import csv, sys
from concurrent.futures import ProcessPoolExecutor
from frt import sh

DX, N, MU, G2 = np.pi / 4, 512, 1e-3, 1.0
VS = (0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0)
SEEDS = (0, 1)


def one(job):
    v, seed = job
    f = CACHE / f'front_v{v:g}_s{seed}.npz'
    if f.exists() and '--rerun' not in sys.argv:
        return job, np.load(f)['u']
    u = sh.ramp_front(N=N, dx=DX, g2=G2, mu=MU, v=v, seed=seed)
    np.savez_compressed(f, u=u)
    return job, u


if __name__ == '__main__':
    jobs = [(v, s) for v in VS for s in SEEDS]
    with ProcessPoolExecutor(max_workers=2) as ex:
        res = list(ex.map(one, jobs))
    area = (N * DX) ** 2
    rows = []
    for (v, s), u in res:
        st = sh.defect_stats(u, DX)
        xi = sh.orientation_length(u, DX)[0]
        dens = (st['n5'] + st['n7'] + st['n_other']) / area
        rows.append([v, s, st['n_peaks'], st['n5'], st['n7'], dens, round(min(xi, N * DX), 1)])
        print(rows[-1], flush=True)
    uni = [float(r['defect_density_per_area']) for r in csv.DictReader(open(DATA / 'sh_kz_defects.csv'))
           if float(r['g2']) == G2 and float(r['mu']) == MU]
    with open(DATA / 'front_ramp.csv', 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['front_speed_v', 'seed', 'n_cones', 'n5', 'n7', 'defect_density_per_area', 'xi6_(largest_radius_~L/2_if_no_decay_to_1/e)'])
        w.writerows(rows)
        w.writerow(['uniform', 'mean of 3', '', '', '', round(float(np.mean(uni)), 6), ''])
    print('uniform ramp, same mu:', np.mean(uni), flush=True)

    fig, ax = plt.subplots(1, 3, figsize=(7.4, 2.6), gridspec_kw=dict(width_ratios=[1.1, 1, 1]))
    a_ = ax[0]
    vv = np.array(VS)
    dm = [np.mean([r[5] for r in rows if r[0] == v]) for v in VS]
    for r in rows:
        a_.plot(r[0], max(r[5], 2e-5), 'o', ms=3.2, mfc='none', color='#1f5fa8')
    a_.plot(vv, np.maximum(dm, 2e-5), '-', color='#1f5fa8', lw=0.9, label='front ramp')
    a_.axhline(np.mean(uni), color='#C0392B', lw=0.9, ls='--', label=r'uniform ramp, same $\mu$')
    xi_u = np.mean([float(r['xi6']) for r in csv.DictReader(open(DATA / 'sh_kz_orientation_length.csv'))
                    if float(r['g2']) == G2 and float(r['mu']) == MU])
    eh = np.nanmean([float(r['eps_hat']) for r in csv.DictReader(open(DATA / 'sh_kz_defects.csv'))
                     if float(r['g2']) == G2 and float(r['mu']) == MU])
    vhat = xi_u / (eh / MU)
    print(f'uniform ramp: xi6 = {xi_u:.1f}, eps_hat = {eh:.4f}, t_hat = {eh / MU:.0f}, v_hat = xi/t_hat = {vhat:.2f}', flush=True)
    a_.axvline(vhat, color='#6B6B6B', lw=0.7, ls=':')
    a_.text(vhat * 1.1, 1.0e-4, r'$\hat\xi/\hat t$', fontsize=6.5, color='#6B6B6B')
    a_.set_xscale('log'); a_.set_yscale('log'); a_.set_ylim(1.5e-5, 6e-2)
    a_.set_xlabel('front speed v'); a_.set_ylabel('5/7 cones per area')
    a_.text(0.025, 2.6e-5, 'none (drawn at 2e-5)', fontsize=6, color='#1f5fa8')
    a_.set_title(r'$g_2=1$, $\mu=10^{-3}$', fontsize=8); a_.legend(fontsize=6, frameon=False, loc='upper left')
    for a_, v in zip(ax[1:], (0.05, 1.0)):
        u = dict(res)[(v, 0)]
        n = 200
        a_.imshow(u[:n, :n].T, cmap='gray', origin='lower', extent=[0, n * DX, 0, n * DX])
        P = sh.peaks(u, DX); z = sh.coordination(P, N * DX)
        q = (P[:, 0] < n * DX) & (P[:, 1] < n * DX) & (z != 6)
        a_.plot(P[q, 0], P[q, 1], 'o', ms=3, mfc='none', mew=0.8, color='#E08A1E')
        a_.set_title(f'front speed v = {v:g}', fontsize=8); a_.set_xlabel('x'); a_.set_ylabel('y')
    fig.tight_layout()
    for k, a_ in enumerate(ax):
        a_.text(-0.32 if k == 0 else -0.25, 1.06, 'abc'[k], transform=a_.transAxes, fontweight='bold', fontsize=10)
    fig.savefig(FIG / 'fig18_front_ramp.png', dpi=400)
    plt.close(fig)
