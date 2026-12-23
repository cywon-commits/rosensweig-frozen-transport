"""Limits of large loops on a KZ polycrystal (mu = 1e-3, seed 0, f = 0.75, 20 loops): dipolar tolerance at 44-60 deg,
loops beyond 60 deg (three lenses of some grains inside), and density inhomogeneity.

Density measure: counts in an 8 x 8 grid of boxes (6.9 a each); coefficient of variation at the start and after 20 loops.
Crowding: share of colloids with a neighbour closer than 0.7 a after 20 loops.
Usage: python 38_big_loops.py run | (no argument: table and figure)
"""
from _common import *
import numpy as np, csv, sys, importlib.util
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from scipy.spatial import cKDTree

spec = importlib.util.spec_from_file_location('s37', Path(__file__).with_name('37_kz_radius_scan.py'))
s37 = importlib.util.module_from_spec(spec); spec.loader.exec_module(s37)
s31 = s37.s31; a = s37.a
NEW = [(rho, 'none', 0, 20) for rho in (60, 64, 68)] + \
      [(rho, lam, 0, 20) for rho, lam in ((56, 0.3), (48, 0.3), (60, 0.1), (64, 0.1), (56, 0.2), (48, 0.2), (68, 0.1), (60, 0.3), (52, 0.3), (44, 0.3))]
ALL = [j for j in s37.JOBS + s37.EXTRA if j[2] == 0] + NEW


def run(job):
    s31.run(job); return job


def density(job):
    W, D = s31.load(job); Lb = s31.N * s31.DX; out = []
    for P in (W[0], W[-1]):
        P = np.mod(P, Lb); h, _, _ = np.histogram2d(P[:, 0], P[:, 1], bins=8, range=[[0, Lb], [0, Lb]])
        out.append(float(h.std() / h.mean()))
    P = np.mod(W[-1], Lb); d, _ = cKDTree(P, boxsize=Lb).query(P, k=2)
    return out[0], out[1], float((d[:, 1] < 0.7 * a).mean())


if __name__ == '__main__':
    if sys.argv[1:] == ['run']:
        with ProcessPoolExecutor(2) as ex:
            for j in ex.map(run, NEW):
                print(j, flush=True)
    else:
        rows = [list(j[:2]) + [round(v, 4) for v in s37.stats(j)] + [round(v, 4) for v in density(j)] for j in ALL if s37.scan_name(j).exists()]
        with open(DATA / 'big_loops.csv', 'w', newline='') as fh:
            w = csv.writer(fh)
            w.writerow(['loop_radius_deg', 'interactions', 'permanently_stalled', 'stalled_per_loop_last5', 'drift_over_a_per_loop_last10', 'drift_direction_deg',
                        'steps_of_one_a', 'steps_of_sqrt3_a', 'density_cv_start', 'density_cv_after_20_loops', 'share_with_neighbour_within_0.7a'])
            w.writerows(rows)
        for r in sorted(rows, key=lambda r: (str(r[1]), r[0])):
            print(*r)
        old = {(float(r['loop_radius_deg']), float(r['Lambda'])): float(r['late_drift_over_a_per_loop']) for r in csv.DictReader(open(DATA / 'loop40_dipolar.csv')) if r['kz_seed'] == '0'}
        fig, ax = plt.subplots(1, 3, figsize=(7.4, 2.4))
        for lam, col, mk, lab in (('none', '#1f5fa8', 'o', 'no interactions'), (0.1, '#E08A1E', 's', r'$\Lambda=0.1$'), (0.2, '#8a5fbf', 'D', r'$\Lambda=0.2$'), (0.3, '#c0392b', '^', r'$\Lambda=0.3$')):
            q = sorted((r[0], r[4], r[9], r[3]) for r in rows if r[1] == lam)
            if lam in (0.2, 0.3):
                q = sorted(q + [(rho, old[(rho, lam)], np.nan, np.nan) for rho in (30, 40) if (rho, lam) in old])
            q = np.array(q)
            ax[0].plot(q[:, 0], q[:, 1], '-', marker=mk, ms=3.5, lw=1, color=col, label=lab)
            ax[1].plot(q[:, 0], q[:, 3], '-', marker=mk, ms=3.5, lw=1, color=col)
            ax[2].plot(q[:, 0], q[:, 2], '-', marker=mk, ms=3.5, lw=1, color=col)
        for a_ in ax:
            a_.axvline(60, color='#bbbbbb', lw=0.6, ls=':'); a_.set_xlabel('loop radius (deg)')
        ax[0].set_ylabel('drift per loop / a'); ax[0].set_ylim(0, 2.0); ax[0].legend(fontsize=6.5, frameon=False, loc='lower right')
        ax[1].set_ylabel('stalled per loop'); ax[1].set_ylim(0, 0.4)
        ax[2].set_ylabel('density variation after 20 loops'); ax[2].set_ylim(bottom=0)
        for k, a_ in enumerate(ax):
            a_.xaxis.label.set_size(8); a_.yaxis.label.set_size(8); a_.tick_params(labelsize=7)
            a_.text(-0.3, 1.05, 'abc'[k], transform=a_.transAxes, fontweight='bold', fontsize=10)
        fig.tight_layout(); fig.savefig(FIG / 'fig36_big_loops.png', dpi=400); plt.close(fig)
