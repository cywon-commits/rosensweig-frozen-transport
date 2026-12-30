"""Robustness of the induced-pattern results beyond first order, and diamagnetic colloids.

eps : pattern field / drive field (keeps the |h|^2 term);  eta : weight of the second height harmonic.
Writes data/robustness.csv.  ~3 min.
"""
from _common import *
import numpy as np
import csv
from frt.model import to_lattice, lam_of_rho
from frt.transport import great_circle, small_loop, drive_full, global_min_full


def disp(loop, eps, eta, sign, lam=1.0, nper=2):
    r = global_min_full(loop[0], lam, 1.0, eps, eta, sign)
    out = []
    for _ in range(nper):
        r1 = drive_full(loop, r, lam=lam, eps=eps, eta=eta, sign=sign)
        out.append(np.round(to_lattice(r1 - r)[0], 2))
        r = r1
    return out


rows = []
for eps, eta, sign in [(0.05, 0, 1), (0.3, 0, 1), (0.6, 0, 1), (0.3, 0.3, 1), (0.05, 0, -1), (0.3, 0.3, -1)]:
    tag = 'para' if sign > 0 else 'dia'
    d = disp(great_circle(np.radians(30), T=600, frac=0.5), eps, eta, sign, nper=4)[-1]
    rows.append(['half_turn_az30', eps, eta, tag, 0, *d])
    for g0 in (0, 60, 120, 30):
        for rad in (6, 12, 20):
            d = disp(small_loop(np.pi / 2, np.radians(g0), np.radians(rad), T=400), eps, eta, sign)[-1]
            rows.append([f'lens_loop_g{g0}', eps, eta, tag, rad, *d])
    print(eps, eta, tag, 'done', flush=True)
for rho in (0.9, 1.1):
    d = disp(great_circle(np.radians(30), T=600), 0.3, 0.3, 1, lam=lam_of_rho(rho))[-1]
    rows.append([f'full_turn_rho{rho}', 0.3, 0.3, 'para', 0, *d])
with open(DATA / 'robustness.csv', 'w', newline='') as f:
    w = csv.writer(f)
    w.writerow(['loop', 'eps', 'eta', 'colloid', 'radius_deg', 'n1', 'n2'])
    w.writerows(rows)
