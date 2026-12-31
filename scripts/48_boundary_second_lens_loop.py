"""Tilt boundaries under the loop around the other lens: is the late opening a property of one dislocation or of the boundary?

A period of the symmetric tilt boundary holds two dislocations, b = a1 and b = a1 - a2.  The loop around the lens of the mean
lattice at 60 deg (scripts 35, 47) transports along +-(a1 - a2): the dislocation a1 - a2 is transparent and a1 takes the row.
Around the lens at 120 deg the transport is along +-a1 and the roles are exchanged.  The reflection in the boundary plane maps
the field azimuth gamma to -gamma, which is 120 deg for gamma = 60 deg because the energy is even in the field: for a boundary
that is symmetric under this reflection, or under the glide, the two loops must give the same sinks.
Runs: lens at 120 deg, both senses, radii 15 ... 56 deg, the 14 relaxed bicrystals of script 35.  Non-interacting colloids, 10 loops.
Output: data/boundary_second_lens_loop.csv - per boundary the largest radius with an accumulating sink for the two loops.
Usage: python 48_boundary_second_lens_loop.py run | (no argument: table)
"""
from _common import *
import numpy as np, csv, sys, importlib.util
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

spec = importlib.util.spec_from_file_location('s35', Path(__file__).with_name('35_boundary_control_space.py'))
s35 = importlib.util.module_from_spec(spec); spec.loader.exec_module(s35)
RHOS = (15, 20, 25, 30, 35, 40, 45, 46, 48, 50, 52, 56)
JOBS = [(m, sd, 120, sense, rho) for rho in RHOS for m in s35.MS for sd in (0, 1) for sense in (-1, 1)]


def _run(j):
    return s35.run_job(j)


def sinks(m, sd, g0, sense, rho):
    """accumulating sites (three or more colloids, not moving in the last four loops) at the two boundaries"""
    phi, n, L, N, dx = s35.geometry(m)
    S, _ = s35.stall_sites(CACHE / f'bic_m{m}_s{sd}_g{g0}_{sense}_r{rho}.npz', L)
    return [int(np.sum(S[np.abs(S[:, 0] - xb) < L / 8][:, 2] >= 3)) for xb in (L / 4, 3 * L / 4)]


if __name__ == '__main__':
    if sys.argv[1:] == ['run']:
        with ProcessPoolExecutor(2) as ex:
            for i, j in enumerate(ex.map(_run, JOBS)):
                if i % 56 == 55:
                    print(i + 1, 'of', len(JOBS), flush=True)
    else:
        old = {}                                                   # lens at 60 deg: scripts 35 (15 ... 45 deg) and 47 (45 ... 56 deg)
        for r in csv.DictReader(open(DATA / 'boundary_sinks.csv')):
            if r['lens_azimuth_deg'] == '60' and int(r['accumulating_sites']) > 0:
                k = (int(r['m']), int(r['seed']), int(r['boundary'])); old[k] = max(old.get(k, 0), int(r['loop_radius_deg']))
        for r in csv.DictReader(open(DATA / 'boundary_flux_large_loops.csv')):
            if r['lens_azimuth_deg'] == '60':
                for b in (1, 2):
                    if int(r[f'accumulating_sites_boundary_{b}']) > 0:
                        k = (int(r['m']), int(r['seed']), b); old[k] = max(old.get(k, 0), int(r['loop_radius_deg']))
        new = {}
        for m, sd, g0, sense, rho in JOBS:
            for b, v in enumerate(sinks(m, sd, g0, sense, rho)):
                if v:
                    k = (m, sd, b + 1); new[k] = max(new.get(k, 0), rho)
        S = {(int(r['m']), int(r['seed']), int(r['boundary'])): r for r in csv.DictReader(open(DATA / 'boundary_structures.csv'))}
        rows = []
        for k in sorted(S):
            phi = s35.geometry(k[0])[0]
            rows.append([k[0], S[k]['tilt_deg'], k[1], k[2], round(60 - np.degrees(phi), 2), S[k]['core_correlation_mirror'], S[k]['core_correlation_glide'], old.get(k, 0), new.get(k, 0)])
            print(*rows[-1])
        with open(DATA / 'boundary_second_lens_loop.csv', 'w', newline='') as fh:
            w = csv.writer(fh); w.writerow(['m', 'tilt_deg', 'seed', 'boundary', 'second_lens_enters_at_deg', 'core_correlation_mirror', 'core_correlation_glide',
                                            'largest_radius_with_sink_lens60', 'largest_radius_with_sink_lens120']); w.writerows(rows)
