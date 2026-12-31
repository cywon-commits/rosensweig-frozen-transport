"""Where the 28 relaxed tilt boundaries sit on the map of the two-array model (script 49): the parameters of the model wall read
from each relaxed pattern, the model run at these parameters, and its sinks against those of the relaxed boundary.

Reading (grain A on the right; wall 2 of the box is turned by 180 deg):
 1. Far field.  a_i, b_i = phases of the three waves in the interior of grains A and B (projection of the pattern on the rotated
    lattice waves, more than 3a from the walls).  In the model a_i = c_i - S_i, b_i = c_i + S_i with
    S_i = sum_k n_i^(k) (pi y_k / Ly + pi / 2): the far field fixes the phases c_i of the lattice and the positions y_1, y_2 of the
    two arrays along the wall, for a given position x_w of the wall plane.  Moving the plane by d at fixed far field moves the
    arrays by -+ sqrt3 d: this one family is not seen from the grains.
 2. Near field.  Least-squares fit of the model pattern, amplitude times sum_i A_i cos(theta_i), to the relaxed pattern within W
    of the wall, in x_w, y_1, y_2, the offsets x_1, x_2 of the arrays from the plane, the core width xi and the phases, started
    from the far-field values on a grid of x_w, x_1, x_2.  Reported: correlation of the fit, the change of the parameters between
    W = 3a and W = 4.5a, and the distance of the fitted cores from the zeros of the demodulated waves 3 and 2 (an independent
    reading: winding of the phase of the low-passed amplitude).
Core coordinates: climb = smooth phase of the non-winding wave at the core, glide = (theta_1 + climb / 2) / 2 pi, as in script 49.

  python 50_boundary_core_coordinates.py validate   the reading applied to model patterns with noise (errors of all parameters)
  python 50_boundary_core_coordinates.py            the 28 boundaries  -> data/boundary_core_coordinates.csv   (~4 min)
  python 50_boundary_core_coordinates.py mirror     array 1 of the pattern reflected in the wall plane: the core that takes the row under the
                                                    loop at 120 deg, in the coordinates of the loop at 60 deg -> data/boundary_core_coordinates_mirror.csv
  python 50_boundary_core_coordinates.py relate     coordinates of the core that takes the row against the largest radius with a sink
                                                    -> data/boundary_row_core_vs_opening.csv   (after predict)
  python 50_boundary_core_coordinates.py predict    the model at the read parameters, loops around the lenses at 60 and 120 deg,
                                                    radii 20-45 deg, against the relaxed boundaries (scripts 35, 48)
                                                    -> data/boundary_core_model_prediction.csv   (~25 min on two cores)
"""
from _common import *
import numpy as np, csv, sys, importlib.util, collections
from pathlib import Path
from scipy.optimize import least_squares
from concurrent.futures import ProcessPoolExecutor


def _mod(name, f):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(f)); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


s35 = _mod('s35', '35_boundary_control_space.py'); s49 = _mod('s49', '49_two_array_boundary_model.py')
a = s35.a; G = s49.G; NK = s49.NK; PAR = ['xw', 'y1', 'y2', 'x1', 'x2', 'xi', 'c1', 'c2']; XIMIN = 1.0      # core width used in the transport runs: not below the grid spacing of the patterns (0.78)


def set_tilt(m, xi=2.5):
    s49.M = m; s49.PHI = np.arctan(np.sqrt(3) / (2 * m + 1)); s49.LY = 2 * np.pi / np.sin(s49.PHI); s49.XI = xi


def wall_of(p):
    """model wall from the parameters (positions relative to the wall plane)"""
    W = s49.Wall(0.0, 0.0, 0.0); W.zk = np.array([p[3] + 1j * p[1], p[4] + 1j * p[2]]); W.c0 = np.array([p[6], p[7], -p[6] - p[7]])
    return W


def pattern(p, P):
    s49.XI = p[5]; th, A, _, _ = wall_of(p).fields(P - [p[0], 0.0])
    return (A * np.cos(th)).sum(0)


def turned(u):
    N = u.shape[0]; ib = 3 * N // 4; i = (2 * ib - np.arange(N)) % N; j = (-np.arange(N)) % N
    return u[np.ix_(i, j)]


def frame(u, m, wall, mirror=False):
    """pattern and coordinates relative to the nominal wall plane, grain A on the right"""
    phi, n, L, N, dx = s35.geometry(m); u = np.asarray(u, float)
    if wall == 2:
        u = turned(u)
    xb = L / 4 if wall == 1 else (3 * N // 4) * dx
    if mirror:                                                             # reflection in the wall plane: exchanges the lenses at 60 and 120 deg and the two arrays
        u = u[(int(round(2 * xb / dx)) - np.arange(N)) % N]
    xs = np.arange(N) * dx; X, Y = np.meshgrid(xs, xs, indexing='ij'); Xw = (X - xb + L / 2) % L - L / 2
    return u - u.mean(), Xw, Y, L, dx


def far_field(u, Xw, Y, L):
    """phases a_i (grain A) and b_i (grain B) of the three waves, referred to the nominal wall plane; amplitude of a wave"""
    out = []; amp = []
    for s in (1, -1):
        c, sn = np.cos(s * s49.PHI), np.sin(s * s49.PHI); Gr = G @ np.array([[c, sn], [-sn, c]]); sel = (s * Xw > 3 * a) & (s * Xw < L / 2 - 3 * a)
        z = np.array([(u[sel] * np.exp(-1j * (g[0] * Xw[sel] + g[1] * Y[sel]))).mean() for g in Gr]); out.append(np.angle(z)); amp.append(2 * np.abs(z))
    return out[0], out[1], float(np.mean(amp))


def start(ab, xw, x1, x2):
    """model parameters with the measured far field, for a wall plane at xw"""
    a_, b_ = ab; kA = np.cos(s49.PHI) * G[:, 0] - np.sin(s49.PHI) * G[:, 1]; kB = np.cos(s49.PHI) * G[:, 0] + np.sin(s49.PHI) * G[:, 1]
    aa = a_ + kA * xw; bb = b_ + kB * xw; S = (bb - aa) / 2                                    # S_3 = -(pi y1/Ly + pi/2), S_2 = -(pi y2/Ly + pi/2)  (mod pi)
    y1 = ((-S[2] - np.pi / 2) / np.pi % 1) * s49.LY; y2 = ((-S[1] - np.pi / 2) / np.pi % 1) * s49.LY
    c = aa + NK[0] * (np.pi * y1 / s49.LY + np.pi / 2) + NK[1] * (np.pi * y2 / s49.LY + np.pi / 2)
    return np.array([xw, y1, y2, x1, x2, 2.5, c[0], c[1]]), float((c.sum() + np.pi) % (2 * np.pi) - np.pi)


def fit(u, Xw, Y, L, Wd, starts=None):
    ab = far_field(u, Xw, Y, L); sel = np.abs(Xw) < Wd; P = np.column_stack([Xw[sel], Y[sel]]); v = u[sel]

    def res(p):
        q = p.copy(); q[5] = abs(q[5]) + 0.3; f = pattern(q, P); A0 = (f @ v) / (f @ f)
        return A0 * f - v
    if starts is None:
        starts = [start(ab[:2], xw, x1, x2)[0] for xw in np.array([-0.5, -0.25, 0, 0.25, 0.5]) * a for x1, x2 in ((0, 0), (0.3 * a, -0.3 * a), (-0.3 * a, 0.3 * a))]
    best = None
    for p0 in starts:
        p0 = p0.copy(); p0[5] -= 0.3; r = least_squares(res, p0, method='lm', max_nfev=400)
        if best is None or r.cost < best.cost:
            best = r
    p = best.x.copy(); p[5] = abs(p[5]) + 0.3; f = pattern(p, P)
    for k in (0, 1):                                                       # positions folded into one period: a shift by Ly is a shift of the phases by pi n
        j = np.floor(p[1 + k] / s49.LY); p[1 + k] -= j * s49.LY; p[6] -= np.pi * NK[k, 0] * j; p[7] -= np.pi * NK[k, 1] * j
    p[6] = (p[6] + np.pi) % (2 * np.pi) - np.pi; p[7] = (p[7] + np.pi) % (2 * np.pi) - np.pi
    return p, float(f @ v / np.sqrt((f @ f) * (v @ v))), start(ab[:2], 0.0, 0, 0)[1]


def zeros(u, Xw, Y, L, dx, half=2.5 * a, sig=0.35):
    """zeros (x, y, winding) of the low-passed amplitudes of the three waves of the mean lattice, near the wall"""
    N = u.shape[0]; q = 2 * np.pi * np.fft.fftfreq(N, dx); QX, QY = np.meshgrid(q, q, indexing='ij'); flt = np.exp(-(QX ** 2 + QY ** 2) / 2 / sig ** 2); out = []
    xs = np.arange(N) * dx; X0, Y0 = np.meshgrid(xs, xs, indexing='ij'); w = lambda d: (d + np.pi) % (2 * np.pi) - np.pi
    for k in 2 * np.pi * np.round(np.cos(s49.PHI) * G * L / 2 / np.pi) / L:
        P = np.angle(np.fft.ifft2(np.fft.fft2(u * np.exp(-1j * (k[0] * X0 + k[1] * Y0))) * flt)); Px = np.roll(P, -1, 0); Py = np.roll(P, -1, 1); Pxy = np.roll(Px, -1, 1)
        Wn = np.round((w(Px - P) + w(Pxy - Px) + w(Py - Pxy) + w(P - Py)) / 2 / np.pi).astype(int); ii, jj = np.nonzero(Wn)
        x = Xw[ii, jj] + dx / 2; y = Y[ii, jj] + dx / 2; s = np.abs(x) < half; out.append(np.column_stack([x[s], y[s], Wn[ii, jj][s]]))
    return out


def model_coords(p):
    """glide and climb (units of 2 pi) of the two cores of the model wall.  The glide coordinate is defined modulo 1/2: the wall with
    an array moved by one period is the same pattern, and the smooth phase of wave 1 at its cores differs by pi."""
    W = wall_of(p); out = []
    for k, ic in ((0, 1), (1, 2)):
        zk = W.zk[k]; th = W.c0 + np.cos(s49.PHI) * (G @ np.array([zk.real, zk.imag])) - np.sin(s49.PHI) * G[:, 1] * np.sqrt(zk.real ** 2 + p[5] ** 2)
        th = th + NK[1 - k] * (np.angle(np.sinh(np.pi * (zk - W.zk[1 - k]) / s49.LY)) - np.pi / 2) + NK[k] * (-np.pi / 2)
        out += [float(((th[0] + th[ic] / 2) / (2 * np.pi)) % 0.5), float((th[ic] / (2 * np.pi)) % 1)]
    return out


def d1(u, v, per=1.0):
    return float(abs((u - v + per / 2) % per - per / 2))


def zero_distance(p, Z, n):
    """mean distance (units of a) of the fitted cores from the nearest zero of wave 3 (array 1) and of wave 2 (array 2), y modulo the period"""
    out = []
    for k, iw in ((0, 2), (1, 1)):
        z = Z[iw]; z = z[z[:, 2] == -1]
        if len(z) != n:
            out.append(np.nan); continue
        dy = (z[:, 1] - p[1 + k] + s49.LY / 2) % s49.LY - s49.LY / 2; out.append(float(np.mean(np.hypot(z[:, 0] - p[0] - p[3 + k], dy))) / a)
    return out


def read_mirror(job):
    m, sd, wall = job; set_tilt(m); u, Xw, Y, L, dx = frame(np.load(CACHE / f'bicrystal_m{m}_s{sd}.npz')['u'], m, wall, mirror=True)
    p, cor, _ = fit(u, Xw, Y, L, 3 * a); p2, _, _ = fit(u, Xw, Y, L, 4.5 * a, starts=[p]); co = model_coords(p); co2 = model_coords(p2)
    return [m, sd, wall, round(cor, 4), round(co[0], 3), round(co[1], 3), round(d1(co[0], co2[0], 0.5), 3), round(d1(co[1], co2[1]), 3)]


def read(job):
    m, sd, wall = job; set_tilt(m); phi, n, L, N, dx = s35.geometry(m)
    u, Xw, Y, L, dx = frame(np.load(CACHE / f'bicrystal_m{m}_s{sd}.npz')['u'], m, wall)
    p, cor, triple = fit(u, Xw, Y, L, 3 * a); p2, cor2, _ = fit(u, Xw, Y, L, 4.5 * a, starts=[p]); Z = zeros(u, Xw, Y, L, dx)
    co = model_coords(p); co2 = model_coords(p2); zd = zero_distance(p, Z, n)
    return [m, sd, wall, n] + [len(z) for z in Z] + [round(cor, 4), round(cor2, 4), round(triple, 3), round(p[0] / a, 3), round(p[1] / s49.LY, 3), round(p[2] / s49.LY, 3), round(((p[2] - p[1]) / s49.LY) % 1, 3),
            round(p[3] / a, 3), round(p[4] / a, 3), round(p[5], 3), round(p[6], 4), round(p[7], 4)] + [round(v, 3) for v in co] + [round(max(d1(co[i], co2[i], 0.5) for i in (0, 2)), 3),
            round(max(d1(co[i], co2[i]) for i in (1, 3)), 3), round(d1(p[1] / s49.LY, p2[1] / s49.LY) + d1(p[2] / s49.LY, p2[2] / s49.LY), 3), round(zd[0], 3), round(zd[1], 3)]


HEAD = ['m', 'seed', 'boundary', 'periods', 'zeros_wave1', 'zeros_wave2', 'zeros_wave3', 'fit_correlation_3a', 'fit_correlation_4.5a', 'triple_phase_far_field', 'xw_over_a', 'y1_over_Ly', 'y2_over_Ly',
        'separation_over_Ly', 'x1_over_a', 'x2_over_a', 'xi', 'c1', 'c2', 'glide1', 'climb1', 'glide2', 'climb2', 'glide_change_with_window', 'climb_change_with_window', 'y_change_with_window',
        'core1_to_zero_over_a', 'core2_to_zero_over_a']


def predict_job(job):
    m, sd, wall, g0, s, rho, p = job; p = p.copy(); p[5] = max(p[5], XIMIN); set_tilt(m, p[5]); orig = s49.Wall.__init__; Wm = wall_of(p)

    def init(self, al_, be_, y2_):
        self.c0 = Wm.c0.copy(); self.zk = Wm.zk.copy()
    s49.Wall.__init__ = init
    try:
        r = s49.run((0.0, 0.0, 0.0, g0, s, rho))
    finally:
        s49.Wall.__init__ = orig
    return (m, sd, wall, g0, rho, r[9], r[10], r[8], r[11])                     # gain per period and loop, sinks, colloids, colloids in sinks


if __name__ == '__main__':
    if sys.argv[1:] == ['validate']:
        rng = np.random.default_rng(3); err = []
        for m in (4, 8, 3, 16):
            for _ in range(3):
                set_tilt(m); phi, n, L, N, dx = s35.geometry(m); xs = np.arange(N) * dx; X, Y = np.meshgrid(xs, xs, indexing='ij'); Xw = (X - L / 4 + L / 2) % L - L / 2
                pt = np.array([rng.uniform(-0.4, 0.4) * a, rng.random() * s49.LY, rng.random() * s49.LY, rng.uniform(-0.3, 0.3) * a, rng.uniform(-0.3, 0.3) * a, rng.uniform(2, 3.5), rng.uniform(-3, 3), rng.uniform(-3, 3)])
                u = 0.5 * pattern(pt, np.column_stack([Xw.ravel(), Y.ravel()])).reshape(N, N) * (np.abs(Xw) < L / 4 + 1) ; u = u + 0.5 * pattern(pt, np.column_stack([-Xw.ravel() + L / 2 * np.sign(Xw.ravel()), -Y.ravel()])).reshape(N, N) * (np.abs(Xw) >= L / 4 + 1) * 0
                sel = np.abs(Xw) < L / 4; u = np.where(sel, u, 0.0) + 0.15 * rng.standard_normal(u.shape); u -= u.mean()
                s49.XI = 2.5; p, cor, triple = fit(u, Xw, Y, L, 3 * a); ct = model_coords(pt); cf = model_coords(p)
                e = [abs(p[0] - pt[0]) / a, d1(p[1] / s49.LY, pt[1] / s49.LY), d1(p[2] / s49.LY, pt[2] / s49.LY), abs(p[3] - pt[3]) / a, abs(p[4] - pt[4]) / a, abs(p[5] - pt[5]), max(d1(cf[i], ct[i], 0.5) for i in (0, 2)), max(d1(cf[i], ct[i]) for i in (1, 3))]
                err.append(e); print(m, 'correlation', round(cor, 3), 'errors xw/a y1/Ly y2/Ly x1/a x2/a xi glide climb:', np.round(e, 3), flush=True)
        print('largest errors:', np.round(np.max(err, 0), 3))
    elif sys.argv[1:] == ['relate']:
        C = {(r['m'], r['seed'], r['boundary']): r for r in csv.DictReader(open(DATA / 'boundary_core_coordinates.csv'))}
        Mi = {(r['m'], r['seed'], r['boundary']): r for r in csv.DictReader(open(DATA / 'boundary_core_coordinates_mirror.csv'))}; rows = []
        for r in csv.DictReader(open(DATA / 'boundary_core_model_prediction.csv')):
            k = (r['m'], r['seed'], r['boundary']); src, gk, ck = (C[k], 'glide1', 'climb1') if r['lens_azimuth_deg'] == '60' else (Mi[k], 'glide1_mirror', 'climb1_mirror')
            rows.append([int(r['m']), int(r['seed']), int(r['boundary']), int(r['lens_azimuth_deg']), float(src[gk]), float(src[ck]), float(src['glide_change_with_window']), float(src['climb_change_with_window']),
                         int(r['relaxed_largest_radius_with_sink']), int(r['model_largest_radius_with_sink'])])
        with open(DATA / 'boundary_row_core_vs_opening.csv', 'w', newline='') as fh:
            w = csv.writer(fh); w.writerow(['m', 'seed', 'boundary', 'lens_azimuth_deg', 'glide', 'climb', 'glide_change_with_window', 'climb_change_with_window', 'relaxed_largest_radius_with_sink', 'model_largest_radius_with_sink']); w.writerows(rows)
        A = np.array(rows, float); late = A[:, 8] >= 40; g = (A[:, 4] + 0.25) % 0.5 - 0.25; c = A[:, 5]; box = (np.abs(g) <= 0.09) & (c >= 0.08) & (c <= 0.27)
        print(f'cases {len(A)}, late (sink at 40 or 45 deg) {late.sum()}; region |glide| <= 0.09, climb 0.08-0.27: late inside {np.sum(box & late)}, early inside {np.sum(box & ~late)}')
        print('model at the read parameters, largest radius with a sink in the late cases:', sorted(A[late, 9].astype(int)))
        Dm = np.hypot(2 * np.abs((g[:, None] - g[None] + 0.25) % 0.5 - 0.25), np.abs((c[:, None] - c[None] + 0.5) % 1 - 0.5)); grp = A[:, 0] * 10 + A[:, 1]
        nn = np.argmin(np.where(grp[:, None] != grp[None], Dm, np.inf), axis=1)
        bal = lambda lab: 0.5 * ((lab[nn] & lab).sum() / lab.sum() + (~lab[nn] & ~lab).sum() / (~lab).sum()); obs = bal(late)
        print(f'nearest neighbour in another bicrystal: late recovered {np.sum(late[nn] & late)} of {late.sum()}, early {np.sum(~late[nn] & ~late)} of {np.sum(~late)}, balanced accuracy {obs:.3f}')
        rng = np.random.default_rng(0); gs = np.unique(grp); order = {q: np.lexsort((A[grp == q, 2], A[grp == q, 3])) for q in gs}; idx = {q: np.where(grp == q)[0][order[q]] for q in gs}; null = []
        for _ in range(5000):
            l2 = late.copy()
            for q, h in zip(gs, rng.permutation(gs)):
                l2[idx[q]] = late[idx[h]]
            null.append(bal(l2))
        print(f'outcomes permuted among the 14 bicrystals (5000): mean balanced accuracy {np.mean(null):.3f}, share reaching the observed value {np.mean(np.array(null) >= obs - 1e-12):.4f}')
    elif sys.argv[1:] == ['mirror']:
        jobs = [(m, sd, wall) for m in s35.MS for sd in (0, 1) for wall in (1, 2)]
        with ProcessPoolExecutor(2) as ex, open(DATA / 'boundary_core_coordinates_mirror.csv', 'w', newline='') as fh:
            w = csv.writer(fh); w.writerow(['m', 'seed', 'boundary', 'fit_correlation_3a', 'glide1_mirror', 'climb1_mirror', 'glide_change_with_window', 'climb_change_with_window'])
            for row in ex.map(read_mirror, jobs):
                w.writerow(row); print(*row, flush=True)
    elif sys.argv[1:2] == ['predict']:
        rows_in = list(csv.DictReader(open(DATA / 'boundary_core_coordinates.csv'))); jobs = []
        for r in rows_in:
            m = int(r['m']); set_tilt(m); p = np.array([float(r['xw_over_a']) * a, float(r['y1_over_Ly']) * s49.LY, float(r['y2_over_Ly']) * s49.LY, float(r['x1_over_a']) * a, float(r['x2_over_a']) * a, float(r['xi']), float(r['c1']), float(r['c2'])])
            jobs += [(m, int(r['seed']), int(r['boundary']), g0, s, rho, p) for g0, s in s49.CONF for rho in s49.RHOS]
        res = collections.defaultdict(dict); gains = collections.defaultdict(list)
        with ProcessPoolExecutor(2) as ex, open(DATA / 'boundary_core_model_runs.csv', 'w', newline='') as fh:
            wr = csv.writer(fh); wr.writerow(['m', 'seed', 'boundary', 'lens_azimuth_deg', 'loop_radius_deg', 'gain_per_loop', 'sinks', 'colloids', 'colloids_in_sinks'])
            for i, (m, sd, wall, g0, rho, gain, sinks, ncol, inpile) in enumerate(ex.map(predict_job, jobs, chunksize=2)):
                wr.writerow([m, sd, wall, g0, rho, gain, sinks, ncol, inpile]); fh.flush()
                res[(m, sd, wall, g0)][rho] = sinks; gains[(m, sd, wall, g0)].append(gain)
                if i % 56 == 55:
                    print(i + 1, 'of', len(jobs), flush=True)
        s48 = _mod('s48', '48_boundary_second_lens_loop.py'); sh = collections.defaultdict(lambda: collections.defaultdict(int))
        for r in csv.DictReader(open(DATA / 'boundary_sinks.csv')):
            if r['lens_azimuth_deg'] == '60':
                k = (int(r['m']), int(r['seed']), int(r['boundary']), 60); sh[k][int(r['loop_radius_deg'])] = max(sh[k][int(r['loop_radius_deg'])], int(r['accumulating_sites']))
        for m in s35.MS:
            for sd in (0, 1):
                for sense in (-1, 1):
                    for rho in s49.RHOS:
                        for b, vv in enumerate(s48.sinks(m, sd, 120, sense, rho)):
                            sh[(m, sd, b + 1, 120)][rho] = max(sh[(m, sd, b + 1, 120)][rho], vv)
        rows = []
        for k in sorted(res):
            pat = ''.join(str(min(9, res[k][rho])) for rho in s49.RHOS); srow = [sh[k][rho] for rho in s49.RHOS]; n = s35.MS[k[0]]
            last = lambda v: max([rho for rho, x in zip(s49.RHOS, v) if x > 0], default=0)
            rows.append(list(k) + [round(float(np.mean(gains[k])), 3), ''.join(str(min(9, x)) for x in srow), pat, last(srow), last([int(c) for c in pat]), sum((x > 0) == (c != '0') for x, c in zip(srow, pat))]); print(*rows[-1])
        with open(DATA / 'boundary_core_model_prediction.csv', 'w', newline='') as fh:
            w = csv.writer(fh); w.writerow(['m', 'seed', 'boundary', 'lens_azimuth_deg', 'model_gain_per_period_per_loop', 'relaxed_sinks_at_20_45', 'model_sinks_at_20_45', 'relaxed_largest_radius_with_sink', 'model_largest_radius_with_sink', 'radii_in_agreement_of_6']); w.writerows(rows)
        print('agreement:', sum(r[-1] for r in rows), 'of', 6 * len(rows))
    else:
        jobs = [(m, sd, wall) for m in s35.MS for sd in (0, 1) for wall in (1, 2)]
        with ProcessPoolExecutor(2) as ex, open(DATA / 'boundary_core_coordinates.csv', 'w', newline='') as fh:
            w = csv.writer(fh); w.writerow(HEAD)
            for row in ex.map(read, jobs):
                w.writerow(row); print(*row, flush=True)
