"""Where do the defects of the circular front come from: the noise-grown nucleus, or the front itself?

Planar fronts (script 27b) grown from a single-crystal seed stay defect-free to v = 0.3 and nearly so beyond,
while the same front grown from noise does not.  Here the circular front of script 20 (mu = 1e-3, g2 = 1, 512^2)
is started from a single-crystal disk of radius 15 at the centre (frt.sh.ramp_front(seed_radius=15)), for
v = 0.3, 0.5, 1, 2 and two noise seeds, and compared with the unseeded runs of script 20.  Defects are counted
within r < 170 of the centre, inside the periodic seam where a grown crystal meets itself.  fig25b also shows
the planar fronts of script 27b.  ~25 min on two cores.
"""
from _common import *
import numpy as np
import csv, sys
from concurrent.futures import ProcessPoolExecutor
from frt import sh

DX, N, MU = np.pi / 4, 512, 1e-3
VS = (0.2, 0.3, 0.5, 1.0, 2.0)
SEEDS = (0, 1)
RCUT = 170.0


def count(u):
    P = np.array(sh.peaks(u, DX)); L = N * DX
    z = sh.coordination(P, L)
    d = (P - L / 2 + L / 2) % L - L / 2
    inside = np.hypot(d[:, 0], d[:, 1]) < RCUT
    return int(inside.sum()), int(np.sum(inside & (z != 6)))


def one(job):
    v, s = job
    f = CACHE / f'front_seeded_v{v:g}_s{s}.npz'
    if f.exists() and '--rerun' not in sys.argv:
        u = np.load(f)['u']
    else:
        u = sh.ramp_front(N=N, dx=DX, g2=1.0, mu=MU, v=v, seed=s, seed_radius=15.0)
        np.savez_compressed(f, u=u)
    u0 = np.load(CACHE / f'front_v{v:g}_s{s}.npz')['u']
    return job, count(u), count(u0)


if __name__ == '__main__':
    jobs = sorted([(v, s) for v in VS for s in SEEDS], key=lambda j: j[0])
    with ProcessPoolExecutor(max_workers=2) as ex:
        res = list(ex.map(one, jobs))
    rows = []
    for (v, s), (nc, nd), (nc0, nd0) in sorted(res):
        rows.append([v, s, nc, nd, nc0, nd0])
        print(rows[-1], flush=True)
    with open(DATA / 'seeded_circular_front.csv', 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['front_speed_v', 'seed', 'n_cones_r_lt_170_seeded', 'n_defect_seeded', 'n_cones_r_lt_170_unseeded', 'n_defect_unseeded'])
        w.writerows(rows)
    pl = list(csv.DictReader(open(DATA / 'planar_front.csv')))
    areap = (512 * DX - 80.0) * 128 * DX
    circ = {}
    for r in csv.DictReader(open(DATA / 'front_vs_mu.csv')):
        if float(r['mu']) == MU:
            circ.setdefault(float(r['front_speed_v']), []).append(float(r['defect_density_per_area']))
    fig, ax = plt.subplots(1, 3, figsize=(7.4, 2.6), gridspec_kw=dict(width_ratios=[1, 1, 0.8]))
    vsp = sorted({float(r['front_speed_v']) for r in pl})
    for o, col, ls, lab in (('Gy', '#1f5fa8', '-', r'seed $G_1\parallel y$'), ('none', '#E08A1E', '-', 'from noise'),
                            ('Gx', '#9BBFA9', ':', r'seed $G_1\parallel x$ (box misfit)')):
        d = [np.mean([int(r['n_defect_cones']) for r in pl if r['seed_orientation'] == o and float(r['front_speed_v']) == v]) / areap for v in vsp]
        ax[0].plot(vsp, np.maximum(d, 2e-5), 'o' + ls, ms=3, lw=0.9, color=col, label=lab)
    vc = sorted(circ)
    ax[0].plot(vc, [max(np.mean(circ[v]), 2e-5) for v in vc], 's--', ms=3, lw=0.8, color='#333333', label='circular, from noise')
    ax[0].set_title('planar fronts', fontsize=8)
    area = np.pi * RCUT ** 2
    for k, (lab, col, ls) in enumerate((('from a seed', '#1f5fa8', '-'), ('from noise', '#333333', '--'))):
        d = [np.mean([r[3 if k == 0 else 5] for r in rows if r[0] == v]) / area for v in VS]
        ax[1].plot(VS, np.maximum(d, 2e-5), 'o' + ls, ms=3, lw=0.9, color=col, label=f'circular, {lab}')
    ax[1].set_title(f'circular fronts (r < {RCUT:.0f})', fontsize=8)
    for a_ in ax[:2]:
        a_.set_xscale('log'); a_.set_yscale('log'); a_.set_ylim(1.5e-5, 5e-3)
        a_.set_xlabel(r'front speed $v$ ($\mu=10^{-3}$)')
        a_.legend(fontsize=5.5, frameon=False, loc='upper left')
        a_.text(0.02 if a_ is ax[0] else 0.21, 2.4e-5, 'none (drawn at 2e-5)', fontsize=5.5, color='#6B6B6B')
    ax[0].set_ylabel('5/7 cones per area')
    u = np.load(CACHE / 'front_seeded_v1_s0.npz')['u']
    ax[2].imshow(u.T, origin='lower', cmap='gray', extent=[0, N * DX, 0, N * DX])
    ax[2].add_patch(plt.Circle((N * DX / 2, N * DX / 2), RCUT, fill=False, color='#E08A1E', lw=0.8))
    ax[2].set_title('from a seed, v = 1', fontsize=8); ax[2].set_xticks([]); ax[2].set_yticks([])
    fig.tight_layout()
    for k, a_ in enumerate(ax):
        a_.text(-0.25 if k < 2 else -0.05, 1.06, 'abc'[k], transform=a_.transAxes, fontweight='bold', fontsize=10)
    fig.savefig(FIG / 'fig25b_front_origin.png', dpi=400)
    plt.close(fig)
