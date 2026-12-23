"""Grain boundaries in control space: which loops a symmetric tilt boundary lets through.

Bicrystals.  Grain A is the lattice rotated by +phi, grain B by -phi (its mirror image), boundaries along y at
x = L/4 and 3L/4.  Both grains are periodic in y when sin(phi) = q, sin(120 deg + phi) = m q, i.e.
cot(phi) = (2 m + 1) / sqrt3, with box side L = n 2 pi / q.  The Burgers content of one period is (4 pi, 0) = a1 + (a1 - a2):
two dislocations, both sinks or both sources of a loop that carries D = +-a2.  Swift-Hohenberg relaxation
(eps = 0.3, g2 = 1), then non-interacting colloids in every trap, driven by loops around the lens of the mean
lattice at azimuth 0 (D = -+a2, along the boundary) or 60 deg (D crosses the boundary), both senses.

Usage: python 35_boundary_control_space.py [relax|run|all]   (no argument: analysis and figure)
"""
from _common import *
import numpy as np, csv, sys, struct, subprocess, importlib.util
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from scipy import ndimage
from scipy.spatial import cKDTree
from frt import sh
from frt.model import A_LAT, G, coeffs
from frt.transport import small_loop

a = A_LAT
MS = {3: 7, 4: 6, 5: 5, 6: 4, 8: 3, 11: 2, 16: 2}          # m -> periods n in the box
RHOS = (15, 20, 25, 30, 35, 40, 45)
CONF = [(0, -1), (0, 1), (60, -1), (60, 1)]               # lens azimuth of the mean lattice, loop sense
NLOOP = 10


def _mod(name, file):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(file))
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


def geometry(m):
    phi = np.arctan(np.sqrt(3) / (2 * m + 1)); n = MS[m]; L = n * 2 * np.pi / np.sin(phi)
    N = 2 * int(round(L / (np.pi / 4) / 2))
    return phi, n, L, N, L / N


def bicrystal(m, seed, amp=0.35):
    phi, n, L, N, dx = geometry(m)
    rng = np.random.default_rng(seed)
    xs = np.arange(N) * dx; X, Y = np.meshgrid(xs, xs, indexing='ij')
    inA = (X > L / 4) & (X < 3 * L / 4)
    u = np.zeros((N, N))
    for s, sel in ((1, inA), (-1, ~inA)):
        c, sn = np.cos(s * phi), np.sin(s * phi); Gr = G @ np.array([[c, sn], [-sn, c]])
        t = rng.uniform(0, a, 2)                                   # rigid translation of each grain
        u += sel * amp * sum(np.cos(g[0] * (X - t[0]) + g[1] * (Y - t[1])) for g in Gr)
    return (u + 0.01 * rng.standard_normal(u.shape)).astype(np.float32)


def relax_job(job):
    m, seed = job
    f = CACHE / f'bicrystal_m{m}_s{seed}.npz'
    if not f.exists():
        s29 = _mod('s29', '29_core_equilibrium.py')
        phi, n, L, N, dx = geometry(m)
        u, _ = s29.relax(bicrystal(m, seed), eps=0.3, tmax=3000, dx=dx)
        np.savez_compressed(f, u=u, dx=dx)
    return job


def dislocations(u, dx):
    """5-7 pairs: midpoints, and all defect cones"""
    L = u.shape[0] * dx
    P = np.mod(sh.peaks(u, dx), L); z = sh.coordination(P, L)
    d5, d7 = P[z == 5], P[z == 7]; mids = []
    if len(d5) and len(d7):
        t7 = cKDTree(d7, boxsize=L)
        for p in d5:
            r, k = t7.query(p)
            if r < 1.5 * a:
                e = (d7[k] - p + L / 2) % L - L / 2; mids.append((p + e / 2) % L)
    return np.array(mids).reshape(-1, 2), P, z


def run_job(job):
    """returns per-loop displacement of every colloid; saved to cache"""
    m, seed, g0, sense, rho = job[:5]; inner = job[5] if len(job) > 5 else 25     # inner: relaxation steps per field step (drive speed ~ 1 / inner)
    f = CACHE / (f'bic_m{m}_s{seed}_g{g0}_{sense}_r{rho}' + ('' if inner == 25 else f'_i{inner}') + '.npz')
    if f.exists():
        return job
    s18 = _mod('s18', '18_transport_on_kz.py')
    d = np.load(CACHE / f'bicrystal_m{m}_s{seed}.npz'); u = d['u']; dx = float(d['dx']); N = u.shape[0]; L = N * dx
    s18.N, s18.DX, s18.Lbox = N, dx, L
    Gr, Bmax = s18.basis_gradients(u); amp = max(Bmax) / 3.0
    Lp = small_loop(np.pi / 2, np.radians(g0), np.radians(rho), T=600, sense=sense)
    SC = np.array([np.abs(coeffs(H, 1.0)).max() for H in Lp]) + 1e-12
    c = s18.coef(Lp[0]); gx = sum(ci * g[0] for ci, g in zip(c, Gr)); gy = sum(ci * g[1] for ci, g in zip(c, Gr))
    P = np.random.default_rng(1).random((12000, 2)) * L
    for _ in range(600):
        idx = (P / dx).T
        P = (P - 0.3 / amp / SC[0] * np.stack([ndimage.map_coordinates(q, idx, order=1, mode='grid-wrap') for q in (gx, gy)], 1)) % L
    keep = []; tr = cKDTree(P, boxsize=L); seen = np.zeros(len(P), bool)
    for i in range(len(P)):
        if not seen[i]:
            keep.append(i); seen[tr.query_ball_point(P[i], 0.3 * a)] = True
    P = P[keep]
    fin = CACHE / (f.stem + '.in'); fout = fin.with_suffix('.bin')
    with open(fin, 'wb') as fh:
        fh.write(struct.pack('<5i', N, len(Lp), inner, NLOOP, len(P)))
        fh.write(struct.pack('<9d', dx, 0.3, 0.0, 0.0, 0.05 * a, 0.0, 1.0, 3 * a, a))
        for gx, gy in Gr:
            fh.write((gx / amp).astype('<f4').tobytes()); fh.write((gy / amp).astype('<f4').tobytes())
        fh.write(np.column_stack([np.asarray(Lp), SC]).astype('<f8').tobytes()); fh.write(np.asarray(P, '<f8').tobytes())
    subprocess.run([str(CACHE / 'gridclog_fast'), str(fin), str(fout)], check=True)
    W = np.fromfile(fout, '<f8').reshape(NLOOP, 2, len(P), 2); fin.unlink(); fout.unlink()
    np.savez_compressed(f, P0=P.astype(np.float32), pos=W[:, 0].astype(np.float32), D=W[:, 1].astype(np.float32))
    return job


def stall_sites(f, L):
    """distinct sites of permanently stalled colloids (step < a/2 in each of the last four loops): x, y, colloids on the site;
    and the fraction of colloids captured by the end of loop 6 (not moving in loops 7-10)"""
    d = np.load(f); D = d['D'].astype(float); pos = d['pos'].astype(float)
    step = np.diff(np.concatenate([np.zeros((1,) + D.shape[1:]), D]), axis=0); mv = np.hypot(step[..., 0], step[..., 1]) / a
    st = (mv[-4:] < 0.5).all(0); S = pos[-1][st]; sites = []
    if len(S):
        tr = cKDTree(S, boxsize=L); seen = np.zeros(len(S), bool)
        for i in range(len(S)):
            if not seen[i]:
                nb = tr.query_ball_point(S[i], 0.3 * a); seen[nb] = True; sites.append((S[i][0], S[i][1], len(nb)))
    return np.array(sites).reshape(-1, 3), float((mv[6:] < 0.5).all(0).mean())


def analyse(seeds=(0, 1)):
    """per run and boundary: accumulating sinks (sites with >= 3 colloids after 10 loops) and single immobile colloids"""
    rows = []
    for m in MS:
        phi, n, L, N, dx = geometry(m)
        for sd in seeds:
            for g0, sense in CONF:
                for rho in RHOS:
                    S, cap = stall_sites(CACHE / f'bic_m{m}_s{sd}_g{g0}_{sense}_r{rho}.npz', L)
                    for b, xb in enumerate((L / 4, 3 * L / 4)):
                        q = S[np.abs(S[:, 0] - xb) < L / 8]
                        rows.append([m, round(2 * np.degrees(phi), 2), sd, g0, sense, rho, b + 1, 2 * n, int(np.sum(q[:, 2] >= 3)), int(np.sum(q[:, 2] < 3)),
                                     int(q[q[:, 2] >= 3, 2].sum()), int(q[:, 2].max()) if len(q) else 0, round(cap, 4)])
    with open(DATA / 'boundary_sinks.csv', 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['m', 'tilt_deg', 'seed', 'lens_azimuth_deg', 'sense', 'loop_radius_deg', 'boundary', 'dislocations', 'accumulating_sites', 'single_colloid_sites',
                    'colloids_in_piles', 'largest_pile', 'captured_fraction_after_6_loops_whole_box'])
        w.writerows(rows)
    return np.array(rows, float)


def figure():
    R = analyse()
    fig = plt.figure(figsize=(7.4, 5.6)); gs = fig.add_gridspec(2, 4, height_ratios=[1.25, 1], hspace=0.42, wspace=0.75)
    # a, b: one tilt angle, two boundary structures
    for k, sd in enumerate((0, 1)):
        ax = fig.add_subplot(gs[0, 2 * k:2 * k + 2]); m = 4; phi, n, L, N, dx = geometry(m)
        u = np.load(CACHE / f'bicrystal_m{m}_s{sd}.npz')['u']; P = np.mod(sh.peaks(u, dx), L); z = sh.coordination(P, L)
        ax.imshow(u.T, origin='lower', extent=[0, L / a, 0, L / a], cmap='gray', interpolation='bilinear')
        ax.plot(*(P[z == 5] / a).T, 'o', ms=5, mfc='none', mec='#00b894', mew=1.2, label='5-fold cone')
        ax.plot(*(P[z == 7] / a).T, 's', ms=5, mfc='none', mec='#f4a030', mew=1.2, label='7-fold cone')
        S, _ = stall_sites(CACHE / f'bic_m{m}_s{sd}_g60_-1_r35.npz', L)
        if len(S):
            ax.scatter(S[:, 0] / a, S[:, 1] / a, s=9 * S[:, 2], c='#e02525', label='pile of stalled colloids', zorder=5)
        ax.set_xlim(L / 4 / a - 5.5, L / 4 / a + 5.5); ax.set_ylim(4, 13); ax.set_aspect('equal')
        ax.set_xlabel('x / a'); ax.set_ylabel('y / a')
        ax.set_title(f'tilt 21.8°, structure {"AB"[k]}: ' + ('sinks at every radius' if len(S) else 'open'), fontsize=8, loc='left')
        if k == 0:
            ax.legend(fontsize=6, loc='upper left', frameon=True, framealpha=0.85, borderpad=0.3)
        ax.text(-0.16, 1.07, 'ab'[k], transform=ax.transAxes, fontweight='bold', fontsize=10)
    # c: fraction of boundaries with an accumulating sink
    ax = fig.add_subplot(gs[1, 0:2])
    for g0, col, lab in ((0, '#1f5fa8', 'transport along the boundary'), (60, '#E08A1E', 'transport across the boundary')):
        fr = [np.mean(R[(R[:, 3] == g0) & (R[:, 5] == rho), 8] > 0) for rho in RHOS]
        ax.plot(RHOS, fr, 'o-' if g0 == 0 else 's--', color=col, ms=4, lw=1.2, label=lab)
    if (DATA / 'core_classes.csv').exists():                       # isolated model core, all climb phases (both sink lenses give the same numbers)
        C = np.array([[float(v) for v in r] for r in list(csv.reader(open(DATA / 'core_classes.csv')))[1:]])
        q = C[(C[:, 0] == 0) & (C[:, 1] == -1)]; rh = sorted(set(q[:, 2]))
        ax.plot(rh, [np.mean(q[q[:, 2] == r, 5] >= 6) for r in rh], '^:', color='#777777', ms=3.5, lw=1, label='isolated core, all climb phases')
    ax.set_xlabel('loop radius (deg)'); ax.set_ylabel('fraction holding a sink'); ax.set_ylim(-0.03, 1.03); ax.legend(fontsize=6.5, frameon=False)
    ax.text(-0.2, 1.05, 'c', transform=ax.transAxes, fontweight='bold', fontsize=10)
    # d: smallest radius from which a boundary holds no sink (either sense), against tilt
    ax = fig.add_subplot(gs[1, 2:4]); top = 50
    for g0, col, mk, off in ((0, '#1f5fa8', 'o', -0.35), (60, '#E08A1E', 's', 0.35)):
        for m in MS:
            for sd in (0, 1):
                for b in (1, 2):
                    q = R[(R[:, 0] == m) & (R[:, 2] == sd) & (R[:, 3] == g0) & (R[:, 6] == b)]
                    bad = q[q[:, 8] > 0, 5]; last = bad.max() if len(bad) else 10
                    op = top if last >= RHOS[-1] else RHOS[RHOS.index(int(last)) + 1] if last >= RHOS[0] else RHOS[0]
                    ax.plot(q[0, 1] + off + 0.25 * (2 * sd - 1) + 0.12 * (2 * b - 3), op, mk, ms=3.5, mfc='none' if op < top else col, mec=col, mew=0.9)
    ax.axhline(47.5, color='#bbbbbb', lw=0.6, ls=':'); ax.set_yticks([15, 20, 25, 30, 35, 40, 45, 50]); ax.set_yticklabels(['15', '20', '25', '30', '35', '40', '45', '>45'])
    ax.set_xlabel('tilt angle (deg)'); ax.set_ylabel('sink-free from radius (deg)')
    ax.text(-0.2, 1.05, 'd', transform=ax.transAxes, fontweight='bold', fontsize=10)
    for ax in fig.axes:
        ax.xaxis.label.set_size(8); ax.yaxis.label.set_size(8); ax.tick_params(labelsize=7)
    fig.savefig(FIG / 'fig33_boundary_sinks.png', dpi=400); plt.close(fig)


if __name__ == '__main__':
    what = sys.argv[1] if len(sys.argv) > 1 else ''
    seeds = (0, 1)
    if what in ('relax', 'all'):
        with ProcessPoolExecutor(2) as ex:
            list(ex.map(relax_job, [(m, s) for m in MS for s in seeds]))
    if what in ('run', 'all'):
        jobs = [(m, s, g0, sense, rho) for m in MS for s in seeds for g0, sense in CONF for rho in RHOS]
        with ProcessPoolExecutor(2) as ex:
            for k, j in enumerate(ex.map(run_job, jobs)):
                if k % 40 == 0:
                    print(k, len(jobs), j, flush=True)
    if what == 'slow':                                             # the boundaries that hold sinks at 45 deg, driven 4 and 16 times more slowly
        jobs = [(m, s, 60, sense, rho, inner) for inner in (100, 400) for (m, s) in ((4, 0), (6, 1), (3, 1)) for sense in (-1, 1) for rho in ((35, 40, 45) if inner == 100 else (40, 45))]
        with ProcessPoolExecutor(2) as ex:
            for j in ex.map(run_job, jobs):
                print(j, flush=True)
    if what == '':
        figure()
