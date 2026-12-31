"""Loop-radius scan on Kibble-Zurek polycrystals, three seeds, for the paper (Sec. VIII).

The ramped patterns (mu = 1e-3, g2 = 1, 512^2) are regenerated with the corrected time-step coefficient of
frt.sh (see README, correction of 2026-12-28); the earlier transport runs (scripts 31, 37, 38) used patterns made
before that correction and had one seed beyond 44 deg.  Set-up as scripts 31/37: f = 0.75, 20 loops, loops around the
lens at azimuth 0 of the reference orientation; no interactions, or soft core with induced dipoles.
Jobs: radius 28 ... 68 deg (step 4) x {none, Lambda = 0.1} x seeds 0, 1, 2; Lambda = 0.3 at 40 ... 60 deg x seeds 0, 1, 2.
Output: data/kz_scan_seeds.csv (one row per run) and data/kz_scan_seeds_patterns.csv (the three patterns).
Usage: python 42_kz_scan_seeds.py fields | time | run | (no argument: table)
"""
from _common import *
import numpy as np, csv, sys, time, importlib.util
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from frt import sh

MU, G2, SEEDS = 1e-3, 1.0, (0, 1, 2)
RADII = tuple(range(28, 69, 4))
JOBS = ([(rho, 'none', s, 20) for s in SEEDS for rho in RADII] + [(rho, 0.1, s, 20) for s in SEEDS for rho in RADII]
        + [(rho, 0.3, s, 20) for s in SEEDS for rho in (40, 44, 48, 52, 56, 60)])


def field_file(s):
    return CACHE / f'sh_g{G2}_mu{MU:g}_s{s}.npz'


def make_field(s):
    if not field_file(s).exists():
        u, eh, ee, _ = sh.ramp(N=512, dx=np.pi / 4, g2=G2, mu=MU, seed=s, eps_max=0.6)
        np.savez_compressed(field_file(s), u=u, eps_hat=eh if eh is not None else np.nan, eps_end=ee)
    return s


_S38 = None


def modules():
    """scripts 31/37/38 (set-up, statistics), loaded once per process; they compile the C program when imported,
    which must not happen while another process runs it, so the compilation is skipped if the program exists"""
    global _S38
    if _S38 is None:
        import subprocess
        real = subprocess.run

        def once(cmd, *a, **k):
            if cmd[0] == 'gcc' and Path(cmd[cmd.index('-o') + 1]).exists():
                return None
            return real(cmd, *a, **k)
        subprocess.run = once
        try:
            spec = importlib.util.spec_from_file_location('s38', Path(__file__).with_name('38_big_loops.py'))
            _S38 = importlib.util.module_from_spec(spec); spec.loader.exec_module(_S38)
        finally:
            subprocess.run = real
        _S38.s31.fname = lambda job: CACHE / f'scan42_r{job[0]}_L{job[1]}_s{job[2]}.bin'
    return _S38


def run(job):
    s38 = modules(); t0 = time.time(); s38.s31.run(job)
    return job, time.time() - t0


if __name__ == '__main__':
    CACHE.mkdir(exist_ok=True)
    arg = sys.argv[1:2]
    if arg == ['fields']:
        with ProcessPoolExecutor(2) as ex:
            list(ex.map(make_field, SEEDS))
        rows = []
        for s in SEEDS:
            d = np.load(field_file(s)); st = sh.defect_stats(d['u'], np.pi / 4); xi6 = sh.orientation_length(d['u'], np.pi / 4)[0]
            rows.append([s, round(float(d['eps_hat']), 4), round(float(d['eps_end']), 4), st['n_peaks'], st['n5'], st['n7'], st['n_other'], round(st['defect_fraction'], 4), round(float(xi6), 2)])
            print(rows[-1], flush=True)
        with open(DATA / 'kz_scan_seeds_patterns.csv', 'w', newline='') as fh:
            w = csv.writer(fh); w.writerow(['kz_seed', 'eps_hat', 'eps_end', 'n_cones', 'n5', 'n7', 'n_other_coordination', 'defect_fraction', 'xi6']); w.writerows(rows)
    elif arg == ['time']:
        for job in ((40, 'none', 0, 20), (40, 0.1, 0, 20)):
            print(*run(job), flush=True)
    elif arg == ['run']:
        with ProcessPoolExecutor(2) as ex:
            for j, dt in ex.map(run, JOBS):
                print(j, f'{dt:.0f} s', flush=True)
    else:
        s38 = modules(); rows = []
        for j in JOBS:
            if s38.s31.fname(j).exists():
                rows.append(list(j[:3]) + [round(v, 4) for v in s38.s37.stats(j)] + [round(v, 4) for v in s38.density(j)])
        with open(DATA / 'kz_scan_seeds.csv', 'w', newline='') as fh:
            w = csv.writer(fh)
            w.writerow(['loop_radius_deg', 'interactions', 'kz_seed', 'permanently_stalled', 'stalled_per_loop_last5', 'drift_over_a_per_loop_last10', 'drift_direction_deg',
                        'steps_of_one_a', 'steps_of_sqrt3_a', 'density_cv_start', 'density_cv_after_20_loops', 'share_with_neighbour_within_0.7a'])
            w.writerows(rows)
        for r in rows:
            print(*r)
        print(len(rows), 'of', len(JOBS), 'runs')
