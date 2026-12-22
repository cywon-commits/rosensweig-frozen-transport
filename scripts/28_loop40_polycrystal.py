"""The 40-deg loop on a real KZ polycrystal (mu = 1e-3, g2 = 1, seed 0): per-grain transport and stalls.

Symmetry prediction (5.25): in a grain rotated by theta (|theta| <= 30 deg) the 40-deg loop encloses its own lens and,
for |theta| > 20 deg, the neighbouring one, so it carries
    |theta| < 20 deg : a,          along theta            (as the 30-deg loop: a along theta for every grain)
    |theta| > 20 deg : sqrt(3) a,  along theta -+ 30 deg  (within 10 deg of the reference direction)
Mean drift for uniform theta: 1.23 a per loop (30-deg loop: 0.95 a).  The speed jump a <-> sqrt(3) a between grains
makes flux continuity n1 D1.N = n2 D2.N impossible beyond n = 1 in the slow grain, so pile-ups at high filling are
possible; at the cores of the boundaries the single-wave zeros (5.25) may open sinks.
Runs (gridded integrator of script 22): non-interacting f = 0.75 (per-grain vectors), and soft core / Lambda = 0.1 at
f = 0.5 and 0.75.  Grain orientation of each colloid's start from psi6 of the cone lattice.  ~50 min on two cores.
"""
from _common import *
import numpy as np
import csv, struct, subprocess, sys, importlib.util
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from scipy.spatial import cKDTree
from frt.transport import small_loop
from frt.model import coeffs
from frt import sh

spec = importlib.util.spec_from_file_location('s22', Path(__file__).with_name('22_kz_operating_point.py'))
s22 = importlib.util.module_from_spec(spec); spec.loader.exec_module(s22)
a, N, DX, INNER, NLOOP = s22.a, s22.N, s22.DX, s22.INNER, s22.NLOOP
T = 300
LOOPS = {rho: small_loop(np.pi / 2, 0.0, np.radians(rho), T=T, sense=-1) for rho in (30, 40)}
SCS = {rho: np.array([np.abs(coeffs(H, 1.0)).max() for H in L]) + 1e-12 for rho, L in LOOPS.items()}
JOBS = [(40, 'none', 0.75), (40, 'core', 0.5), (40, 'core', 0.75), (40, 'L0.1', 0.5), (40, 'L0.1', 0.75),
        (30, 'none', 0.75)]
U = np.load(CACHE / 'sh_g1.0_mu0.001_s0.npz')['u']
GR, BMAX = s22.s18.basis_gradients(U)
AMP = max(BMAX) / 3.0


def fname(rho, inter, f):
    return CACHE / f'loop{rho}_{inter}_f{f}.bin'


def start_positions(rho, f):
    L = LOOPS[rho]
    s22.L = L                                    # traps() relaxes in the field of L[0]
    P = s22.traps(GR, AMP)
    return P[np.random.default_rng(7).random(len(P)) < f]


def run(job):
    rho, inter, f = job
    P = start_positions(rho, f)
    k, lam = s22.INTER[inter]
    fout = fname(*job); fin = fout.with_suffix('.in')
    with open(fin, 'wb') as fh:
        fh.write(struct.pack('<5i', N, T, INNER, NLOOP, len(P)))
        fh.write(struct.pack('<9d', DX, 0.2, k, 0.6 * a if k > 0 else 0.0, 0.05 * a, lam, 1.0, 3 * a, a))
        for gx, gy in GR:
            fh.write((gx / AMP).astype('<f4').tobytes()); fh.write((gy / AMP).astype('<f4').tobytes())
        fh.write(np.column_stack([np.asarray(LOOPS[rho]), SCS[rho]]).astype('<f8').tobytes())
        fh.write(np.asarray(P, '<f8').tobytes())
    subprocess.run([str(s22.EXE), str(fin), str(fout)], check=True)
    np.save(fout.with_suffix('.p0.npy'), P)


def grain_theta(points):
    """local lattice rotation (deg, in (-30, 30]) at given points from psi6 of the cone lattice, averaged over 1.5a"""
    Lb = N * DX; Pk = np.mod(np.array(sh.peaks(U, DX)), Lb)
    ps = sh.psi6(Pk, Lb)
    tree = cKDTree(Pk, boxsize=Lb)
    nb = tree.query_ball_point(np.mod(points, Lb), 1.5 * a)
    out = np.empty(len(points))
    for i, idx in enumerate(nb):
        z = ps[idx].mean() if len(idx) else ps[tree.query(np.mod(points[i], Lb))[1]]
        out[i] = (np.degrees(np.angle(z)) - 180.0) / 6.0
    return (out + 30.0) % 60.0 - 30.0


def steps(path):
    raw = np.fromfile(path, '<f8'); n = raw.size // (4 * NLOOP)
    D = raw.reshape(NLOOP, 2, n, 2)[:, 1]
    st = np.diff(np.concatenate([np.zeros((1, n, 2)), D]), axis=0)
    return st, D


if __name__ == '__main__':
    todo = [j for j in JOBS if '--rerun' in sys.argv or not fname(*j).exists()]
    with ThreadPoolExecutor(max_workers=2) as ex:
        list(ex.map(run, todo))
    # per-grain first-loop vectors (non-interacting)
    pg = {}
    for rho in (30, 40):
        st, D = steps(fname(rho, 'none', 0.75))
        P0 = np.load(fname(rho, 'none', 0.75).with_suffix('.p0.npy'))
        th = grain_theta(P0)
        v1 = st[0] / a
        mag = np.hypot(v1[:, 0], v1[:, 1]); ang = np.degrees(np.arctan2(v1[:, 1], v1[:, 0])) - 90.0   # reference D along +y
        pg[rho] = (th, mag, ang)
    rows = []
    for rho in (30, 40):
        th, mag, ang = pg[rho]
        bins = np.arange(-30, 31, 5)
        for lo, hi in zip(bins[:-1], bins[1:]):
            sel = (np.abs(th) >= lo) & (np.abs(th) < hi) if lo >= 0 else None
        for lo, hi in ((0, 10), (10, 20), (20, 25), (25, 30.01)):
            sel = (np.abs(th) >= lo) & (np.abs(th) < hi) & (mag > 0.5)
            if sel.sum() == 0:
                continue
            rows.append([rho, f'{lo}-{int(hi)}', int(sel.sum()), round(float(np.median(mag[sel])), 3),
                         round(float(np.median(np.abs(((ang[sel] - th[sel]) + 90) % 180 - 90))), 1),
                         round(float(np.median(np.abs((ang[sel] + 90) % 180 - 90))), 1)])
            print('grain', rows[-1], flush=True)
    with open(DATA / 'loop40_per_grain.csv', 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['loop_radius_deg', 'abs_grain_theta_deg', 'n_moving', 'median_first_step_over_a',
                    'median_abs_angle_step_minus_theta_deg', 'median_abs_angle_step_from_reference_deg'])
        w.writerows(rows)
    # stalls and throughput
    rows2 = []
    for job in JOBS:
        st, D = steps(fname(*job))
        m = np.hypot(st[..., 0], st[..., 1]) / a; stl = m < 0.5
        net = D[-1] / (NLOOP * a)
        rows2.append(list(job) + [round(float(stl[-5:].mean()), 4), round(float(stl[-10:].all(0).mean()), 4),
                                  round(float(np.hypot(*net.mean(0))), 3), round(float(np.hypot(net[:, 0], net[:, 1]).mean()), 3)])
        print('stall', rows2[-1], flush=True)
    ref = {r[2]: r for r in csv.reader(open(DATA / 'operating_point_robust.csv')) if r[0] == '0.001' and r[1] == '0' and r[3] == '0.75'}
    with open(DATA / 'loop40_polycrystal.csv', 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['loop_radius_deg', 'interactions', 'f', 'stalled_last5', 'stalled_all_last10',
                    'mean_drift_vector_over_a_per_loop', 'mean_net_displacement_over_a_per_loop'])
        w.writerows(rows2)

    fig, ax = plt.subplots(1, 3, figsize=(7.4, 2.5))
    for rho, col in ((30, '#6B6B6B'), (40, '#00a087')):
        th, mag, ang = pg[rho]
        sel = mag > 0.3
        ax[0].scatter(np.abs(th[sel]), mag[sel], s=2, color=col, alpha=0.25, lw=0, label=f'{rho}° loop')
    ax[0].plot([0, 20], [1, 1], color='#333333', lw=0.8); ax[0].plot([20, 30], [np.sqrt(3)] * 2, color='#333333', lw=0.8)
    ax[0].plot([0, 30], [1, 1], ':', color='#6B6B6B', lw=0.8)
    ax[0].set_xlabel(r'grain rotation $|\theta|$ (deg)'); ax[0].set_ylabel('first-loop step / a')
    ax[0].set_ylim(0, 2.3); ax[0].legend(fontsize=6, frameon=False, loc='upper left', markerscale=4)
    ax[0].set_title('step length (line: prediction)', fontsize=8)
    for rho, col in ((30, '#6B6B6B'), (40, '#00a087')):
        th, mag, ang = pg[rho]
        sel = mag > 0.3
        ax[1].scatter(th[sel], (ang[sel] + 90) % 180 - 90, s=2, color=col, alpha=0.25, lw=0)
    tt = np.linspace(-30, 30, 121)
    ax[1].plot(tt, tt, ':', color='#6B6B6B', lw=0.8)
    pred = np.where(np.abs(tt) < 20, tt, tt - 30 * np.sign(tt))
    ax[1].plot(tt, pred, color='#333333', lw=0.8)
    ax[1].set_xlabel(r'grain rotation $\theta$ (deg)'); ax[1].set_ylabel('step direction (deg)'); ax[1].set_ylim(-45, 45)
    ax[1].set_title('step direction', fontsize=8)
    labs, vals, cl = [], [], []
    for r in rows2:
        labs.append(f"{r[0]}° {r[1]} f{r[2]}"); vals.append(r[4]); cl.append('#00a087' if r[0] == 40 else '#6B6B6B')
    for key, nm in (('core', 'core'), ('L0.1', 'L0.1')):
        if key in ref:
            labs.append(f"30° {nm} f0.75"); vals.append(float(ref[key][5])); cl.append('#6B6B6B')
    y = np.arange(len(labs))[::-1]
    ax[2].barh(y, vals, color=cl, height=0.7)
    for yy, v in zip(y, vals):
        ax[2].text(v + 0.004, yy, f'{v:.3f}', va='center', fontsize=5.5)
    ax[2].set_yticks(y); ax[2].set_yticklabels(labs, fontsize=5.5); ax[2].set_xlim(0, max(vals) * 1.3 + 0.02)
    ax[2].set_xlabel('stalled in all of the last 10 loops', fontsize=7); ax[2].set_title('permanent stalls', fontsize=8)
    fig.tight_layout()
    for k, a_ in enumerate(ax):
        a_.text(-0.25 if k < 2 else -0.55, 1.06, 'abc'[k], transform=a_.transAxes, fontweight='bold', fontsize=10)
    fig.savefig(FIG / 'fig26_loop40_polycrystal.png', dpi=400)
    plt.close(fig)
