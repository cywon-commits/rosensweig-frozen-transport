"""Dipolar tolerance of the 40-deg loop on a KZ polycrystal, and its reproducibility.

Pinning argument (5.7): in a grain rotated by theta the loop of radius rho passes its nearest lens at
delta(theta) = min_k | rho - |theta + 60 k| |, and the local linear threshold is about delta / 1.05 (rad).  So the
fragile grains are |theta| ~ 20 deg for the 40-deg loop and |theta| ~ 30 deg for the 30-deg loop.
Runs (gridded integrator, f = 0.75, mu = 1e-3, g2 = 1):
  sweep : Lambda = 0.15, 0.2, 0.25, 0.3 (40 deg) and 0.2, 0.25, 0.3 (30 deg), KZ seed 0, 20 loops
  seeds : 40 deg, KZ seeds 1 and 2, no interactions, soft core and Lambda = 0.1, 30 loops
Stalls are split by the orientation of the grain in which the colloid sits at the start of the loop.
Usage: python 31_loop40_dipolar.py run | (no argument: analyse)
"""
from _common import *
import numpy as np, csv, struct, subprocess, sys, importlib.util
from pathlib import Path
from scipy.spatial import cKDTree
from frt import sh
from frt.transport import small_loop
from frt.model import coeffs

spec = importlib.util.spec_from_file_location('s22', Path(__file__).with_name('22_kz_operating_point.py'))
s22 = importlib.util.module_from_spec(spec); spec.loader.exec_module(s22)
EXE = CACHE / 'gridclog_fast'
subprocess.run(['gcc', '-Ofast', '-march=native', '-mprefer-vector-width=512', '-w', '-o', str(EXE),
                str(Path(__file__).resolve().parents[1] / 'src/c/gridclog_fast.c'), '-lm'], check=True)
a, N, DX, INNER = s22.a, s22.N, s22.DX, s22.INNER
T, F = 300, 0.75
SWEEP = [(rho, lam, 0, 20) for lam, rho in ((.2, 40), (.3, 40), (.2, 30), (.3, 30), (.25, 40), (.15, 40), (.25, 30))]
SEEDS = [(40, lam, s, 30) for s in (1, 2) for lam in ('none', 0.0, 0.1)]
field = lambda s: np.load(CACHE / f'sh_g1.0_mu0.001_s{s}.npz')['u']


def fname(job):
    rho, lam, s, nl = job
    return CACHE / f'dip40_r{rho}_L{lam}_s{s}.bin'


def run(job):
    rho, lam, s, nl = job
    if fname(job).exists():
        return
    Gr, Bmax = s22.s18.basis_gradients(field(s)); amp = max(Bmax) / 3.0
    L = np.asarray(small_loop(np.pi / 2, 0.0, np.radians(rho), T=T, sense=-1)); SC = np.abs(coeffs(L, 1.0)).max(1) + 1e-12
    s22.L = L
    P = s22.traps(Gr, amp); P = P[np.random.default_rng(7).random(len(P)) < F]
    k, l_ = (0.0, 0.0) if lam == 'none' else (4.0, lam)
    fo = fname(job); fin = fo.with_suffix('.in'); tmp = fo.with_suffix('.tmp')
    with open(fin, 'wb') as fh:
        fh.write(struct.pack('<5i', N, T, INNER, nl, len(P)))
        fh.write(struct.pack('<9d', DX, 0.2, k, 0.6 * a if k > 0 else 0.0, 0.05 * a, l_, 1.0, 3 * a, a))
        for gx, gy in Gr:
            fh.write((gx / amp).astype('<f4').tobytes()); fh.write((gy / amp).astype('<f4').tobytes())
        fh.write(np.column_stack([L, SC]).astype('<f8').tobytes()); fh.write(np.asarray(P, '<f8').tobytes())
    np.save(fo.with_suffix('.p0.npy'), P)
    subprocess.run([str(EXE), str(fin), str(tmp)], check=True); tmp.rename(fo); fin.unlink()


def grain_theta(U, pts):
    Lb = N * DX; Pk = np.mod(np.array(sh.peaks(U, DX)), Lb); ps = sh.psi6(Pk, Lb); tree = cKDTree(Pk, boxsize=Lb)
    z = np.array([ps[i].mean() if len(i) else 0 for i in tree.query_ball_point(np.mod(pts, Lb), 1.5 * a)])
    return ((np.degrees(np.angle(z)) - 180) / 6 + 30) % 60 - 30, np.abs(z)


if __name__ == '__main__' and sys.argv[1:] == ['run']:
    for j in SWEEP[:4] + SEEDS + SWEEP[4:]:
        run(j); print(j, flush=True)


def load(job):
    raw = np.fromfile(fname(job), '<f8'); nl = job[3]; n = raw.size // (4 * nl); raw = raw.reshape(nl, 2, n, 2)
    P0 = np.load(fname(job).with_suffix('.p0.npy')); W = np.concatenate([P0[None], raw[:, 0]]); D = np.concatenate([np.zeros((1, n, 2)), raw[:, 1]])
    return W, D


def stats(job):
    W, D = load(job); st = np.hypot(*np.moveaxis(np.diff(D, axis=0), -1, 0)) / a; s = st < 0.5; nl = job[3]
    net = D[-1] / (nl * a); late = D[-1] - D[nl // 2]
    th, _ = grain_theta(field(job[2]), W[nl // 2:-1].reshape(-1, 2)); sl = s[nl // 2:].ravel()
    by = [float(sl[(np.abs(th) >= lo) & (np.abs(th) < hi)].mean()) for lo, hi in zip(BINS[:-1], BINS[1:])]
    return float(s[-5:].mean()), float(s[-10:].all(0).mean()), float(np.hypot(*net.mean(0))), \
        float(np.hypot(*late.mean(0)) / a / (nl - nl // 2)), by


BINS = (0, 5, 10, 15, 20, 25, 30.01)
if __name__ == '__main__' and sys.argv[1:] != ['run']:
    rows = []
    for job in sorted(SWEEP) + SEEDS:
        if fname(job).exists():
            r = stats(job); rows.append(list(job) + [round(v, 4) for v in r[:4]] + [round(v, 3) for v in r[4]]); print(rows[-1], flush=True)
    with open(DATA / 'loop40_dipolar.csv', 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['loop_radius_deg', 'Lambda', 'kz_seed', 'n_loops', 'stalled_last5', 'stalled_all_last10', 'mean_drift_over_a_per_loop',
                    'late_drift_over_a_per_loop'] + [f'stalled_theta_{lo}_{int(hi)}' for lo, hi in zip(BINS[:-1], BINS[1:])])
        w.writerows(rows)
    prev = {(r['interactions']): r for r in csv.DictReader(open(DATA / 'loop40_polycrystal.csv')) if r['loop_radius_deg'] == '40' and r['f'] == '0.75'}
    rob = {r[2]: r for r in csv.reader(open(DATA / 'operating_point_robust.csv')) if r[0] == '0.001' and r[1] == '0' and r[3] == '0.75'}
    lin = list(csv.DictReader(open(DATA / 'loop_threshold_vs_grain.csv')))
    fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.4))
    for rho, col, mk in ((30, '#6B6B6B', 's'), (40, '#00a087', 'o')):
        base = [(0.0, float(prev['core'][k])) if rho == 40 else (0.0, float(rob['core'][6])) for k in ('mean_net_displacement_over_a_per_loop',)] + \
               [(0.1, float(prev['L0.1']['mean_net_displacement_over_a_per_loop'])) if rho == 40 else (0.1, float(rob['L0.1'][6]))]
        q = np.array(sorted(base + [(r[1], r[6]) for r in rows if r[0] == rho and r[2] == 0]))
        print(rho, q.tolist())
        ax[0].plot(*q.T, '-', marker=mk, ms=3.8, lw=1, color=col, label=f'{rho}° loop')
        l = np.array([(float(r['grain_theta_deg']), float(r['Lambda_c_min_along_loop'])) for r in lin if int(r['loop_radius_deg']) == rho])
        ax[1].plot(*l.T, '-', marker=mk, ms=3, lw=1, color=col)
        for r in rows:
            if r[0] == rho and r[2] == 0 and r[1] == 0.3:
                ax[2].plot([2.5, 7.5, 12.5, 17.5, 22.5, 27.5], r[8:14], '-', marker=mk, ms=3.8, lw=1, color=col)
    ax[0].set_xlabel(r'dipolar strength $\Lambda$'); ax[0].set_ylabel('drift per loop / a'); ax[0].set_ylim(0, 1.35); ax[0].legend(fontsize=6.5, frameon=False, loc='lower left')
    ax[1].set_xlabel(r'grain rotation $|\theta|$ (deg)'); ax[1].set_ylabel(r'linear threshold $\Lambda_c$'); ax[1].set_ylim(0, .33); ax[1].set_title('single grain, linear', fontsize=8)
    ax[2].set_xlabel(r'grain rotation $|\theta|$ (deg)'); ax[2].set_ylabel('stalled per loop'); ax[2].set_ylim(0, .4); ax[2].set_title(r'polycrystal, $\Lambda=0.3$', fontsize=8)
    ax[0].set_title('polycrystal', fontsize=8); fig.tight_layout()
    for k, a_ in enumerate(ax):
        a_.text(-0.25, 1.06, 'abc'[k], transform=a_.transAxes, fontweight='bold', fontsize=10)
    fig.savefig(FIG / 'fig29_loop40_dipolar.png', dpi=400); plt.close(fig)
