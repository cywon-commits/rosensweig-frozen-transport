"""H*(psi) along the mirror line x = 1/6 measured by transport: opening radii (+-0.3 deg) of five loops (centred and
shifted by +-8 deg in azimuth or elevation) for 24 climb phases, model core xi = 2.5.  ~10 min on two cores."""
from _common import *
import numpy as np, csv, subprocess, importlib.util
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from frt.model import A1, G
from frt.transport import small_loop
EXE = CACHE / 'core_arrivals'
CEN = [(0, 0), (0, 8), (0, -8), (8, 0), (-8, 0)]
PSI = -2 * np.pi + np.arange(24) * np.pi / 6
XI = 2.5


def opening(job):
    k, (g0, e0) = job; rc = A1 / 6 + PSI[k] * G[1]; lo, hi = (5.0 if (g0, e0) == (0, 0) else 9.5), 45.0   # a shifted loop must still enclose the lens
    f = CACHE / f'hs_{k}_{g0}_{e0}.loop'
    def mode(r):
        L = np.asarray(small_loop(np.pi / 2 - np.radians(e0), np.radians(g0), np.radians(r), T=600, sense=-1)); L.astype('<f8').tofile(f)
        o = subprocess.run([str(EXE), str(len(L)), '15', '4', str(f)], input='%.8f %.8f %f 0' % (*rc, XI), text=True, capture_output=True).stdout.split()
        return int(o[14]) >= 6                                   # True: stacked
    s_lo, s_hi = mode(lo), mode(hi)
    if s_lo == s_hi:
        f.unlink(); return k, g0, e0, np.nan, s_lo
    for _ in range(7):
        r = (lo + hi) / 2
        lo, hi = (r, hi) if mode(r) == s_lo else (lo, r)
    f.unlink()
    return k, g0, e0, (lo + hi) / 2, s_lo


if __name__ == '__main__':
    old = {}
    if (DATA / 'hstar_vs_psi.csv').exists():                      # keep finished bisections
        for r in csv.DictReader(open(DATA / 'hstar_vs_psi.csv')):
            if r['opening_radius_deg'] != 'nan':
                old[(round(float(r['psi4']), 4), int(r['centre_gamma_deg']), int(r['centre_elevation_deg']))] = (float(r['opening_radius_deg']), r.get('stacked_at_5deg', r.get('stacked_at_smallest_radius')) == 'True')
    todo = [(k, c) for k in range(24) for c in CEN if (round(float(PSI[k]), 4), *c) not in old]
    with ProcessPoolExecutor(2) as ex:
        new = list(ex.map(opening, todo))
    R = [(k, g, e, *old[(round(float(PSI[k]), 4), g, e)]) for k in range(24) for (g, e) in CEN if (round(float(PSI[k]), 4), g, e) in old] + new
    R.sort(key=lambda q: (q[0], CEN.index((q[1], q[2]))))
    with open(DATA / 'hstar_vs_psi.csv', 'w', newline='') as fh:
        w = csv.writer(fh); w.writerow(['psi4', 'xi', 'centre_gamma_deg', 'centre_elevation_deg', 'opening_radius_deg', 'stacked_at_smallest_radius'])
        w.writerows([round(float(PSI[k]), 4), XI, g, e, r, s] for k, g, e, r, s in R)
