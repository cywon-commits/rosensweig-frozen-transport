"""An isolated model core (b = a1, x = 1/6, xi = 2.5) under loops around each lens of the lattice: is it closed
(arrivals stack at the core) or open (they merge into a neighbouring row), as a function of the climb phase psi?

Lens azimuth g0 and sense s give D at 90 deg + g0 for s = -1 (opposite for s = +1); (b x D) / A_c = +1 (a sink)
for (g0, s) = (0, -1), (60, -1), (180, +1), (240, +1); 0 for g0 = 120, 300.  Script 33b covered (0, -1) only.
Output data/core_classes.csv.  ~10 min on two cores.
"""
from _common import *
import numpy as np, csv, subprocess
from concurrent.futures import ProcessPoolExecutor
from frt.model import A1, G
from frt.transport import small_loop

EXE = CACHE / 'core_arrivals'
PSI = -2 * np.pi + np.arange(24) * np.pi / 6
XI = 2.5
RHOS = (15, 20, 25, 30, 35, 40, 45, 50)
JOBS = [(g0, s, r) for g0, s in ((0, -1), (60, -1), (60, 1)) for r in RHOS] + [(g0, s, 30) for g0 in (120, 300) for s in (-1, 1)]


def run(job):
    g0, s, rho = job
    f = CACHE / f'cls_{g0}_{s}_{rho}.loop'
    L = np.asarray(small_loop(np.pi / 2, np.radians(g0), np.radians(rho), T=600, sense=s)); L.astype('<f8').tofile(f)
    inp = ''.join('%.8f %.8f %f 0\n' % (*(A1 / 6 + p * G[1]), XI) for p in PSI)
    out = subprocess.run([str(EXE), str(len(L)), '15', '4', str(f)], input=inp, text=True, capture_output=True).stdout.strip().split('\n')
    f.unlink()
    return [(g0, s, rho, round(float(p), 4), int(o.split()[13]), int(o.split()[14])) for p, o in zip(PSI, out)]


if __name__ == '__main__':
    with ProcessPoolExecutor(2) as ex:
        R = [r for rows in ex.map(run, JOBS) for r in rows]
    with open(DATA / 'core_classes.csv', 'w', newline='') as fh:
        w = csv.writer(fh); w.writerow(['lens_azimuth_deg', 'sense', 'loop_radius_deg', 'psi4', 'pairs_after_4_loops', 'pairs_at_core_after_4_loops'])
        w.writerows(R)
    for g0, s in sorted({(r[0], r[1]) for r in R}):
        print(f'lens {g0} sense {s:+d}: fraction of psi with arrivals stacked at the core (>= 6 pairs at the core)')
        for rho in sorted({r[2] for r in R if (r[0], r[1]) == (g0, s)}):
            q = [r for r in R if r[:3] == (g0, s, rho)]
            print(f'   rho {rho}: stacked {sum(r[5] >= 6 for r in q)}/24, merged {sum(r[5] < 6 and r[4] > 0 for r in q)}/24, no pairs {sum(r[4] == 0 for r in q)}/24   stacked psi: {[round(r[3], 2) for r in q if r[5] >= 6]}')
