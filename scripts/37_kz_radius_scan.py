"""Is 40 deg the best loop radius on a Kibble-Zurek polycrystal?  Fine scan of the radius (script 31's runs:
mu = 1e-3, g2 = 1, f = 0.75, 20 loops) without interactions and at the operating point (soft core, Lambda = 0.1).

5.35 found boundary structures in which a second sink turns on near 38 deg; this tests whether that shows up as a
smaller optimum radius on real patterns.   Usage: python 37_kz_radius_scan.py run | extra | (no argument: table and figure)
"""
from _common import *
import numpy as np, csv, sys, importlib.util
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

spec = importlib.util.spec_from_file_location('s31', Path(__file__).with_name('31_loop40_dipolar.py'))
s31 = importlib.util.module_from_spec(spec); spec.loader.exec_module(s31)
a = s31.a
RADII = (28, 30, 32, 34, 36, 38, 40, 42, 44)
JOBS = [(rho, lam, 0, 20) for lam in ('none', 0.1) for rho in RADII] + [(rho, lam, s, 20) for s in (1, 2) for lam in ('none', 0.1) for rho in (32, 36, 40, 44)]
EXTRA = [(rho, lam, 0, 20) for lam in ('none', 0.1) for rho in (48, 52, 56)]      # beyond 44 deg (second batch)


def scan_name(job):
    rho, lam, s, nl = job
    return CACHE / f'scan_r{rho}_L{lam}_s{s}.bin'


s31.fname = scan_name


def run(job):
    s31.run(job); return job


def stats(job):
    """permanently stalled fraction (no step > a/2 in the last 10 loops), drift per loop over the last 10 loops, its direction"""
    W, D = s31.load(job); nl = job[3]
    st = np.hypot(*np.moveaxis(np.diff(D, axis=0), -1, 0)) / a < 0.5
    late = (D[-1] - D[nl // 2]).mean(0) / a / (nl - nl // 2)
    step = np.hypot(*np.moveaxis(np.diff(D, axis=0), -1, 0))[-10:] / a          # step lengths in the last 10 loops
    one, rt3 = float(((step > 0.8) & (step < 1.2)).mean()), float(((step > 1.5) & (step < 1.95)).mean())
    return float(st[-10:].all(0).mean()), float(st[-5:].mean()), float(np.hypot(*late)), float(np.degrees(np.arctan2(late[1], late[0]))), one, rt3


if __name__ == '__main__':
    if sys.argv[1:] in (['run'], ['extra']):
        with ProcessPoolExecutor(2) as ex:
            for j in ex.map(run, JOBS if sys.argv[1] == 'run' else EXTRA):
                print(j, flush=True)
    else:
        rows = [list(j[:3]) + [round(v, 4) for v in stats(j)] for j in JOBS + EXTRA if scan_name(j).exists()]
        with open(DATA / 'kz_radius_scan.csv', 'w', newline='') as fh:
            w = csv.writer(fh); w.writerow(['loop_radius_deg', 'interactions', 'kz_seed', 'permanently_stalled', 'stalled_per_loop_last5', 'drift_over_a_per_loop_last10', 'drift_direction_deg', 'steps_of_one_a', 'steps_of_sqrt3_a'])
            w.writerows(rows)
        for r in rows:
            print(*r)
        fig, ax = plt.subplots(1, 3, figsize=(7.4, 2.4))
        for lam, col, lab in (('none', '#1f5fa8', 'no interactions'), (0.1, '#E08A1E', r'soft core, $\Lambda=0.1$')):
            for s, mk, ls in ((0, 'o', '-'), (1, 's', ':'), (2, '^', ':')):
                q = np.array(sorted((r[0], r[3], r[5], r[8]) for r in rows if r[1] == lam and r[2] == s))
                if len(q):
                    ax[0].plot(q[:, 0], q[:, 1], ls, marker=mk, ms=3.5, lw=1, color=col, label=lab if s == 0 else None)
                    ax[1].plot(q[:, 0], q[:, 2], ls, marker=mk, ms=3.5, lw=1, color=col)
                    ax[2].plot(q[:, 0], q[:, 3], ls, marker=mk, ms=3.5, lw=1, color=col)
        ax[0].set_xlabel('loop radius (deg)'); ax[0].set_ylabel('permanently stalled fraction'); ax[0].set_ylim(bottom=0); ax[0].legend(fontsize=6.5, frameon=False)
        ax[1].set_xlabel('loop radius (deg)'); ax[1].set_ylabel('drift per loop / a'); ax[1].set_ylim(0, 1.8); ax[1].axhline(1, color='#bbbbbb', lw=0.6, ls=':')
        ax[2].set_xlabel('loop radius (deg)'); ax[2].set_ylabel(r'steps of length $\sqrt{3}\,a$'); ax[2].set_ylim(0, 1)
        for k, a_ in enumerate(ax):
            a_.xaxis.label.set_size(8); a_.yaxis.label.set_size(8); a_.tick_params(labelsize=7)
            a_.text(-0.3, 1.05, 'abc'[k], transform=a_.transAxes, fontweight='bold', fontsize=10)
        fig.tight_layout(); fig.savefig(FIG / 'fig35_kz_radius_scan.png', dpi=400); plt.close(fig)
