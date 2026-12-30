"""Trajectories for Fig. 2 of the paper: the three lens loops of the induced pattern (radius 6 deg), a loop that
encloses no lens, and rotations of the field in vertical planes of azimuth 10 and 30 deg for the remanent and the
induced pattern.  -> data/paper_trajectories.csv.  ~10 s.
"""
from _common import *
import csv
import numpy as np
from frt.model import coeffs, gradU, to_lattice, A_LAT
from frt.transport import small_loop, great_circle, transport


def settle(c, r0):
    r = np.array([r0], float)
    for _ in range(4000):
        r = r - 0.25 * gradU(r, c) / np.abs(c).max()
    return r


with open(DATA / 'paper_trajectories.csv', 'w', newline='') as f:
    w = csv.writer(f)
    w.writerow(['case', 'step', 'phase', 'x', 'y', 'n1', 'n2'])
    cases = [(f'lens{g}', small_loop(np.pi / 2, np.radians(g), np.radians(6), T=1500), 1.0) for g in (0, 60, 120)]
    cases.append(('nolens30', small_loop(np.pi / 2, np.radians(30), np.radians(6), T=1500), 1.0))
    for g in (10, 30):
        cases.append((f'rotation{g}_induced', great_circle(np.radians(g), T=1500), 1.0))
        cases.append((f'rotation{g}_remanent', great_circle(np.radians(g), T=1500), 0.0))
    for name, L, lam in cases:
        r0 = settle(coeffs(L[0], lam), [0.3, 0.3])
        tr = transport(np.concatenate([L, L[:1]]), r0, lam, inner=200)[:, 0]
        d = to_lattice(tr[-1] - tr[0])[0]
        step = np.hypot(*np.diff(tr, axis=0).T)
        print(f'{name}: displacement per loop = ({d[0]:+.3f}, {d[1]:+.3f}) lattice vectors; largest step {step.max() / A_LAT:.4f} a '
              f'at fraction {np.argmax(step) / len(L):.3f} (median {np.median(step) / A_LAT:.5f} a)')
        for k, p in enumerate(tr):
            n = to_lattice(p - tr[0])[0]
            w.writerow([name, k, f'{k / len(L):.5f}', f'{p[0]:.5f}', f'{p[1]:.5f}', f'{n[0]:.5f}', f'{n[1]:.5f}'])
