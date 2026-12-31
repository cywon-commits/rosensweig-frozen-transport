"""Do the grains whose lens lies close to the loop fail under dipoles?  (open question 2 of the paper)

For every colloid and loop of the runs of script 42: grain angle theta at the start of the loop, the angular distance
delta = min over lenses n and the two edges of | |theta + 60 n| - rho |  between the loop and the nearest lens of that grain,
and whether the colloid moved less than a/2 in the loop (stalled).  Colloids inside grains only (sixfold order > 0.8), loops 6-20.
Linear criterion of the perfect lattice: threshold Lambda_c = 0.303 * delta / 30 deg (Eq. kmin with the measured maximum).
Output: data/kz_stall_vs_lens_distance.csv.   Usage: python 44_kz_stall_vs_lens_distance.py
"""
from _common import *
import numpy as np, csv, importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location('s42', Path(__file__).with_name('42_kz_scan_seeds.py'))
s42 = importlib.util.module_from_spec(spec); spec.loader.exec_module(s42)
s31 = s42.modules().s31; a = s31.a
BINS = np.array([0, 2.5, 5, 10, 15, 20, 30.001])

if __name__ == '__main__':
    U = {s: np.load(s42.field_file(s))['u'] for s in s42.SEEDS}
    acc = {}
    for job in s42.JOBS:
        rho, lam, s, nl = job
        if rho < 40 or rho > 60:
            continue
        W, D = s31.load(job)
        for l in range(5, nl):
            th, coh = s31.grain_theta(U[s], W[l]); good = coh > 0.8
            dl = np.min([np.abs(np.abs(th + 60 * n) - rho) for n in (-1, 0, 1)], axis=0)
            st = np.hypot(*(D[l + 1] - D[l]).T) < a / 2
            k = np.digitize(dl[good], BINS) - 1
            A = acc.setdefault(lam, np.zeros((len(BINS) - 1, 2)))
            np.add.at(A[:, 0], k, 1); np.add.at(A[:, 1], k, st[good])
    rows = []
    for lam, A in acc.items():
        for i in range(len(BINS) - 1):
            rows.append([lam, BINS[i], round(BINS[i + 1], 1), int(A[i, 0]), round(A[i, 1] / max(A[i, 0], 1), 5), round(0.303 * BINS[i] / 30, 3), round(0.303 * BINS[i + 1] / 30, 3)])
            print(*rows[-1])
    with open(DATA / 'kz_stall_vs_lens_distance.csv', 'w', newline='') as fh:
        w = csv.writer(fh); w.writerow(['interactions', 'delta_from_deg', 'delta_to_deg', 'colloid_loops', 'stalled_share', 'linear_threshold_from', 'linear_threshold_to']); w.writerows(rows)
