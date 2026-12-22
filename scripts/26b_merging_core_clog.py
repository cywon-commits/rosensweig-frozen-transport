"""Does a core that merges arrivals (instead of stacking them) also escape the clog?

Script 26: the arrival mode of a sink depends on where its core sits along its Burgers vector.  The b = a1 - a2 core
at x = 0 is the mirror image of the b = a1 core at x = 1/2 and merges arrivals into a row for the 30-deg loop,
while the b = a1 core at x = 0 (scripts 13/14) stacks them.  Here: the fed strip of scripts 13/14 (f = 0.75,
Lambda = 0, soft core sigma = 0.6a, seed 2, 80 loops) with the b = a1 - a2 core at x = 0, for the 6 and 30 deg
loops, next to the b = a1 runs of script 14; and the arrival mode without interactions for both at 6 and 12 deg.
~25 min.  (First written as a test of a 'chirality' b.D > 0 vs < 0; script 26 (D) showed it is the core position.)
"""
from _common import *
import numpy as np
import csv, sys, subprocess, warnings
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from frt.model import A1, A2, Pattern

warnings.filterwarnings('ignore')
src = open(Path(__file__).with_name('14_clog_dipolar.py')).read().split("if __name__ == '__main__':")[0]
src = src.replace("EXE = CACHE / 'clog'", "EXE = CACHE / 'clog_chiral'")
S14 = {'__name__': 's14', '__file__': str(Path(__file__).with_name('14_clog_dipolar.py'))}
exec(compile(src, '14_clog_dipolar.py', 'exec'), S14)
spec_src = open(Path(__file__).with_name('26_sink_zero_geometry.py')).read().split("if __name__ == '__main__':")[0]
S26 = {'__name__': 's26', '__file__': str(Path(__file__).with_name('26_sink_zero_geometry.py'))}
exec(compile(spec_src, '26_sink_zero_geometry.py', 'exec'), S26)

DISL2 = Pattern(b=(A1 - A2).copy(), rc=(0.0, 0.0), xi=S14['XI'])


def fname(rho):
    return S14['CACHE'] / f'clogchiral_r{rho}_b_a1-a2_f0.75_s2.bin'


def run(rho):
    L = S14['LOOPS'][rho]
    S, inflow = S14['sites_for'](L, DISL2)
    P0 = S[np.random.default_rng(2).random(len(S)) < 0.75]
    fout = fname(rho)
    S14['write_input'](fout.with_suffix('.in'), L, P0, inflow, 0.0, S14['NLOOPS'], 2, DISL2, 0.75)
    subprocess.run([str(S14['EXE']), str(fout.with_suffix('.in')), str(fout)], check=True)


def rate(path):
    R = S14['stats'](S14['read_output'](path)); t = np.arange(1, len(R) + 1); sel = t > 30
    return float(np.polyfit(t[sel], R[sel, 0], 1)[0]), int(R[-1, 0])


if __name__ == '__main__':
    todo = [r for r in (6, 30) if '--rerun' in sys.argv or not fname(r).exists()]
    with ThreadPoolExecutor(max_workers=2) as ex:
        futs = [ex.submit(run, r) for r in todo]
        arr = []
        for b in ('a1', 'a1-a2'):
            for rho in (6, 12):
                job, pairs, core, mode = S26['arrivals']((b, 1.5, rho, 0))
                arr.append([b, rho, mode] + pairs)
                print('arrivals', arr[-1], flush=True)
        for f_ in futs:
            f_.result()
    rows = []
    for rho in (6, 30):
        r_ref, n_ref = rate(S14['fname']((rho, 0.0)))
        r_new, n_new = rate(fname(rho))
        rows.append([rho, round(r_ref, 3), n_ref, round(r_new, 3), n_new])
        print('clog', rows[-1], flush=True)
    with open(DATA / 'merging_core_clog.csv', 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['loop_radius_deg', 'growth_b_a1_per_loop', 'stalled_b_a1_end', 'growth_b_a1-a2_per_loop', 'stalled_b_a1-a2_end'])
        w.writerows(rows)
        w.writerow([])
        w.writerow(['burgers', 'loop_radius_deg', 'arrival_mode_noninteracting', 'pairs_loop1', 'pairs_loop2', 'pairs_loop3', 'pairs_loop4', 'pairs_loop5'])
        w.writerows(arr)
