"""Do vacancies raise the dipolar tolerance of a perfect lattice?  (open question 2 of the paper)

Set-up of script 09 (perfect lattice, induced pattern, patch of 10a x 10a, soft core 0.6a, dipoles with fixed scale,
300 field directions per loop, 6 loops, circles of radius rho around the lens at azimuth 0), but with a random fraction
1 - f of the colloids removed at the start.  Measured over the last three loops, for the colloids within 3a of the centre:
  exact   share that moves one step per loop within 0.05 a   (the lockstep criterion of script 09)
  step    share that moves one step per loop within 0.25 a
  stalled share that moves less than half a step per loop
f = 1 repeats script 09 as a control.  Output: data/vacancies_dipolar_tolerance.csv.  ~12 min on two cores.
Usage: python 45_vacancies_dipolar_tolerance.py
"""
from _common import *
import numpy as np, csv
from concurrent.futures import ProcessPoolExecutor
from frt.model import A2, A_LAT, coeffs, Pattern
from frt.transport import small_loop
from frt.interact import populate_rect
from frt.dipolar import drive_dip

a = A_LAT; a2n = np.linalg.norm(A2); Dhat = -A2 / a2n; perf = Pattern()
RHO_M = float(np.degrees(np.arccos(1 / np.sqrt(3))))
CASES = [(6, 0.125, 1.0, 0), (20, 0.3, 1.0, 0), (45, 0.3, 1.0, 0)]
CASES += [(r, lam, 0.75, s) for s in (0, 1) for r, lam in ((6, 0.125), (6, 0.2), (6, 0.3), (20, 0.3), (30, 0.35), (45, 0.3), (RHO_M, 0.3))]
CASES += [(r, lam, f, 0) for f in (0.9, 0.5) for r, lam in ((6, 0.2), (45, 0.3))]


def run(case):
    r, lam, f, seed = case
    L = small_loop(np.pi / 2, 0.0, np.radians(r), T=300, sense=+1)
    P = populate_rect(perf, coeffs(L[0], 1.0), -5 * a, 5 * a, -5 * a, 5 * a, a / 5)
    if f < 1:
        P = P[np.random.default_rng(seed).random(len(P)) < f]
    snaps = [P.copy()]
    for _ in range(6):
        P = drive_dip(perf, L, P, lam, 0.6 * a, U0dd=1.0); snaps.append(P.copy())
    S = np.array(snaps); disp = ((S[-1] - S[-4]) @ Dhat) / (3 * a2n); inner = np.hypot(S[-4][:, 0], S[-4][:, 1]) < 3 * a
    d = disp[inner]
    return [round(float(r), 2), lam, f, seed, int(inner.sum()), round(float(np.mean(np.abs(d - 1) < 0.05)), 3), round(float(np.mean(np.abs(d - 1) < 0.25)), 3),
            round(float(np.mean(d < 0.5)), 3), round(float(d.mean()), 3)]


if __name__ == '__main__':
    with ProcessPoolExecutor(2) as ex, open(DATA / 'vacancies_dipolar_tolerance.csv', 'w', newline='') as fh:
        w = csv.writer(fh); w.writerow(['radius_deg', 'Lambda', 'occupancy', 'seed', 'colloids', 'exact_step_share', 'step_share', 'stalled_share', 'mean_steps_per_loop'])
        for row in ex.map(run, CASES):
            w.writerow(row); fh.flush(); print(*row, flush=True)
