"""Does a short passage near a lens destroy a lattice under dipoles?  (open question 2 of the paper)

A single perfect grain under a large loop that is not centred on its lens: circle of radius 44 deg around the azimuth
-theta, which is the loop of the polycrystal runs seen from a grain rotated by theta.  Its lenses lie at theta + 60 n, and
delta is the smallest distance between the circle and a lens.  The linear criterion (script 09) makes the lattice unstable
wherever the field is closer to a lens than Lambda / (0.303 / 30 deg), which is an arc of the loop, not all of it.
  theta = -19: lenses at -19 and 41 inside, delta = 3 deg, rule step sqrt(3) a
  theta =  -1: lens at -1 inside, delta = 15 deg, rule step a
Set-up of script 09 (patch 10a x 10a, soft core 0.6a, 6 loops); T field directions per loop (300 as in the polycrystal runs,
1200 = four times slower).  Measured over the last three loops, colloids within 3a of the centre.
Output: data/soft_arc_passage.csv.   Usage: python 46_soft_arc_passage.py
"""
from _common import *
import numpy as np, csv
from concurrent.futures import ProcessPoolExecutor
from frt.model import A_LAT, coeffs, Pattern
from frt.transport import small_loop
from frt.interact import populate_rect
from frt.dipolar import drive_dip

a = A_LAT; perf = Pattern(); RHO = 44
CASES = [(th, lam, f, T) for T in (300, 1200) for th in (-19, -1) for lam in (0.1, 0.3) for f in (1.0, 0.75)]


def rule(th):
    v = np.zeros(2)
    for n in (-1, 0, 1):
        g = th + 60 * n
        if abs(g) < RHO:
            v += [-np.sin(np.radians(g)), np.cos(np.radians(g))]
    return v


def run(case):
    th, lam, f, T = case
    L = small_loop(np.pi / 2, np.radians(-th), np.radians(RHO), T=T, sense=+1)
    P = populate_rect(perf, coeffs(L[0], 1.0), -5 * a, 5 * a, -5 * a, 5 * a, a / 5)
    if f < 1:
        P = P[np.random.default_rng(0).random(len(P)) < f]
    snaps = [P.copy()]
    for _ in range(6):
        P = drive_dip(perf, L, P, lam, 0.6 * a, U0dd=1.0); snaps.append(P.copy())
    S = np.array(snaps); d = (S[-1] - S[-4]) / (3 * a); inner = np.hypot(S[-4][:, 0], S[-4][:, 1]) < 3 * a
    m = np.hypot(*d[inner].T); mean = d[inner].mean(0); r = rule(th); rn = np.hypot(*r)
    # the sign of the transport depends on the sense of the loop: compare along +-rule
    proj = abs(float(mean @ r) / rn ** 2)
    return [th, min(abs(abs(th + 60 * n) - RHO) for n in (-1, 0, 1)), lam, f, T, int(inner.sum()), round(float(rn), 3), round(float(np.median(m)), 3),
            round(proj, 3), round(float(np.mean(m < 0.5)), 3), round(float(np.mean(np.abs(m - rn) < 0.05)), 3)]


if __name__ == '__main__':
    with ProcessPoolExecutor(2) as ex, open(DATA / 'soft_arc_passage.csv', 'w', newline='') as fh:
        w = csv.writer(fh); w.writerow(['grain_angle_deg', 'delta_deg', 'Lambda', 'occupancy', 'field_steps_per_loop', 'colloids', 'rule_step_over_a', 'median_step_over_a',
                                        'mean_drift_over_rule', 'stalled_share', 'exact_step_share'])
        for row in ex.map(run, CASES):
            w.writerow(row); fh.flush(); print(*row, flush=True)
