"""Symmetric tilt boundaries under large loops: what a boundary receives, and whether the closed ones open.

(1) Counting.  Each grain has its own transport vector (lens-counting rule, script 43), so a boundary with normal n receives
    f (D_A - D_B) . n / A_c colloids per loop and unit length.  For the bicrystals of script 35 (grains +-phi,
    cot(phi) = (2m+1)/sqrt3) this is, per period of the boundary:
        loop around the lens at 0  (along the boundary):  2          below rho = 60 deg - phi,  2 (m - 1) above
        loop around the lens at 60 (across):              1          below,                     m - 1     above
    Measured here: the mean step of the colloids in the middle of each grain (first three loops) against the rule, and the
    net number of colloids that each boundary gains per period and loop (see net_gain).
(2) Do the five boundaries that hold a sink up to 45 deg for loops across the boundary (script 36) open at larger radii?
    Radii 46 ... 56 deg; accumulating sites as in script 35 (three or more colloids on one site, not moving in the last four loops).
    Control: 45 deg, to be compared with data/boundary_sinks.csv.
Bicrystals are relaxed again as in script 35 (same seeds).  Non-interacting colloids, one per trap, 10 loops.
Output: data/boundary_flux_large_loops.csv.   Usage: python 47_boundary_flux_large_loops.py relax | run | (no argument: table)
"""
from _common import *
import numpy as np, csv, sys, importlib.util
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

spec = importlib.util.spec_from_file_location('s35', Path(__file__).with_name('35_boundary_control_space.py'))
s35 = importlib.util.module_from_spec(spec); spec.loader.exec_module(s35)
a = s35.a; AC = np.sqrt(3) / 2 * a * a
RHOS = (30, 45, 46, 48, 50, 52, 56)
JOBS = [(m, sd, g0, sense, rho) for rho in RHOS for m in s35.MS for sd in (0, 1) for g0, sense in s35.CONF]


def rule(theta, g0, rho):
    """lens-counting rule: transport vector (units of a) of a grain rotated by theta for a circle of radius rho around azimuth g0"""
    v = np.zeros(2); k = 0
    for n in range(-3, 4):
        g = theta + 60 * n
        if abs((g - g0 + 180) % 360 - 180) < rho:
            v += [-np.sin(np.radians(g)), np.cos(np.radians(g))]; k += 1
    return v, k


def net_gain(P0, pos, L, n, loops=2):
    """net number of colloids gained by each boundary per period and loop.  After a whole loop every colloid sits in one of the
    traps of the start (the field is back), which held one colloid each; the gain of a boundary is the sum of (occupation - 1)
    over the traps between the mid-planes of its two grains.  Valid while nothing has crossed a mid-plane, hence the first loops."""
    from scipy.spatial import cKDTree
    P0 = P0 % L; occ = np.bincount(cKDTree(P0, boxsize=L).query(pos[loops - 1] % L)[1], minlength=len(P0))
    return [float((occ[np.abs((P0[:, 0] - xb + L / 2) % L - L / 2) < L / 8] - 1).sum() / n / loops) for xb in (L / 4, 3 * L / 4)]


def measure(job):
    """one row per run"""
    m, sd, g0, sense, rho = job
    phi, n, L, N, dx = s35.geometry(m); ph = np.degrees(phi)
    f = CACHE / f'bic_m{m}_s{sd}_g{g0}_{sense}_r{rho}.npz'
    d = np.load(f); P0 = d['P0'].astype(float); pos = d['pos'].astype(float); D = d['D'].astype(float)
    S, _ = s35.stall_sites(f, L)
    vA, kA = rule(ph, g0, rho); vB, kB = rule(-ph, g0, rho)
    pred = abs((vA - vB)[0]) * a * (2 * np.pi / np.sin(phi)) / AC
    g = net_gain(P0, pos, L, n)
    acc = [int(np.sum(S[np.abs(S[:, 0] - xb) < L / 8][:, 2] >= 3)) for xb in (L / 4, 3 * L / 4)]
    st = D[2] / 3 / a; out = [m, round(2 * ph, 2), sd, g0, sense, rho, n, round(60 - ph, 2), kA, kB, round(float(pred), 3), round(g[0], 3), round(g[1], 3), acc[0], acc[1]]
    for xc, v in ((L / 2, vA), (0.0, vB)):
        sel = np.abs((P0[:, 0] - xc + L / 2) % L - L / 2) < L / 16; mean = st[sel].mean(0)
        out += [round(float(np.hypot(*v)), 3), round(float(np.hypot(*mean)), 3), round(float(np.hypot(*(np.abs(mean) - np.abs(v)))), 3)]
    return [out]


def _relax(j):
    return s35.relax_job(j)


def _run(j):
    return s35.run_job(j)


if __name__ == '__main__':
    CACHE.mkdir(exist_ok=True)
    if sys.argv[1:] == ['relax']:
        with ProcessPoolExecutor(2) as ex:
            for j in ex.map(_relax, [(m, sd) for m in s35.MS for sd in (0, 1)]):
                print('relaxed', j, flush=True)
    elif sys.argv[1:] == ['run']:
        with ProcessPoolExecutor(2) as ex:
            for i, j in enumerate(ex.map(_run, JOBS)):
                if i % 28 == 27:
                    print(i + 1, 'of', len(JOBS), flush=True)
    else:
        rows = []
        for j in JOBS:
            if (CACHE / f'bic_m{j[0]}_s{j[1]}_g{j[2]}_{j[3]}_r{j[4]}.npz').exists():
                rows += measure(j)
        with open(DATA / 'boundary_flux_large_loops.csv', 'w', newline='') as fh:
            w = csv.writer(fh)
            w.writerow(['m', 'tilt_deg', 'seed', 'lens_azimuth_deg', 'sense', 'loop_radius_deg', 'periods', 'second_lens_enters_at_deg', 'lenses_grain_A', 'lenses_grain_B',
                        'rule_gain_per_period_per_loop', 'gain_boundary_1', 'gain_boundary_2', 'accumulating_sites_boundary_1', 'accumulating_sites_boundary_2',
                        'rule_step_A', 'measured_step_A', 'step_error_A', 'rule_step_B', 'measured_step_B', 'step_error_B'])
            w.writerows(rows)
        print(len(rows), 'rows')
