"""Control for 5.22/5.26: is the defect production of the circular front a property of the front's geometry?

The strip (script 27) shows that in one dimension the ordered edge leads the threshold at all speeds where the
circular front of script 20 already makes defects (mu = 1e-3, v = 0.3-0.5), and that no order nucleates ahead
of it.  Here the same ramp (mu = 1e-3, g2 = 1, slope mu / v) with a planar threshold in a 512 x 128 box periodic
in y, grown from a single-crystal seed (G1 along y or along x) or from noise; defects (non-six cones) are
counted for 60 < x < L - 20, away from the seed and the wrap-around seam.  The G1-along-x seed does not fit
the box (13.9 cells across y), so its runs carry strain defects at every speed; G1 along y fits (8 cells).
Plotted with script 27c (fig25b).  ~15 min on two cores.
"""
from _common import *
import numpy as np
import csv, sys
from concurrent.futures import ProcessPoolExecutor
from frt import sh

DX, NX, NY, MU = np.pi / 4, 512, 128, 1e-3
VS = (0.1, 0.2, 0.3, 0.5, 1.0, 2.0)
ORIENTS = ('Gy', 'Gx', 'none')
SEEDS = (0, 1)


def one(job):
    o, v, s = job
    f = CACHE / f'planar_{o}_v{v:g}_s{s}.npz'
    if f.exists() and '--rerun' not in sys.argv:
        u = np.load(f)['u']
    else:
        u = sh.ramp_planar(Nx=NX, Ny=NY, dx=DX, mu=MU, v=v, seed_orient=o, seed_width=20.0 if o != 'none' else 0.0, seed=s)
        np.savez_compressed(f, u=u)
    return job, sh.defects_rect(u, DX, 60.0, NX * DX - 20.0)


if __name__ == '__main__':
    jobs = [(o, v, s) for o in ORIENTS for v in VS for s in SEEDS]
    jobs.sort(key=lambda j: j[1])
    with ProcessPoolExecutor(max_workers=2) as ex:
        res = list(ex.map(one, jobs))
    rows = []
    for (o, v, s), (nc, nd) in sorted(res):
        rows.append([o, v, s, MU / v, nc, nd])
        print(rows[-1], flush=True)
    circ = {}
    for r in csv.DictReader(open(DATA / 'front_vs_mu.csv')):
        if float(r['mu']) == MU:
            circ.setdefault(float(r['front_speed_v']), []).append(float(r['defect_density_per_area']))
    with open(DATA / 'planar_front.csv', 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['seed_orientation', 'front_speed_v', 'seed', 'slope_mu_over_v', 'n_cones_counted', 'n_defect_cones'])
        w.writerows(rows)

    # plotted together with the seeded circular fronts in script 27c (fig25b)
