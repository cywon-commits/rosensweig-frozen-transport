"""Model tilt boundary as two arrays of dislocations in the three-wave energy: which arrangements keep a sink?

A symmetric tilt boundary at x = 0 between grain A (x > 0, lattice rotated by +phi) and grain B (x < 0, -phi), with
cot(phi) = (2m+1)/sqrt3 and period Ly = 2 pi / sin(phi) along y.  A period holds two dislocations, b = a1 with windings
n = (1, 0, -1) and b = a1 - a2 with n = (1, -1, 0).  Phases of the three waves (G = 1):
    theta_i = G_i . t + cos(phi) G_i . r - sin(phi) G_iy sqrt(x^2 + w^2) + sum_k n_i^(k) [arg sinh(pi (z - z_k) / Ly) - pi/2],
z = x + i y, which is R(+-phi) G_i . r far from the wall and winds by 2 pi n_i^(k) around every core of array k.
Amplitude of a wave with n_i^(k) != 0: tanh(rho_k / xi), rho_k = (Ly / pi) |sinh(pi (z - z_k) / Ly)|.
Colloid energy (induced pattern): U = - sum_i A_i Re[c_i(H) exp(-i theta_i)], as for a single core (frt.model.Pattern).
Parameters: translation t = alpha a1 + beta a2 of the lattice relative to the wall, position y2 of the second array
(the first at y = 0), both arrays on x = 0.  Climb phase of a core = smooth phase of its non-winding wave at the core.
Loops around the lenses of the mean lattice at 60 and 120 deg (transport across the wall), in the sense in which the wall gains, colloids in every
trap of a strip, 6 loops.  A sink: three or more colloids on one site within 2.5a of the wall that do not move in the last two loops.
Modes:  test  checks of the model;  run  the map (960 runs, ~50 min on two cores) -> data/two_array_boundary_model_runs.csv;
        (no argument)  table of the map with the glide and climb coordinates of the cores -> data/two_array_boundary_model.csv;
        fit   the four relaxed boundaries of 21.8 deg (script 35) fitted by the model (positions of the two arrays, wall position,
              phases of the three waves), the model run at the fitted parameters and compared with the sinks of the relaxed
              boundaries -> data/two_array_fit_m4.csv  (~6 min)
"""
from _common import *
import numpy as np, csv, sys, time
from concurrent.futures import ProcessPoolExecutor
from scipy.spatial import cKDTree
from frt.model import A1, A2, A_LAT, G, coeffs
from frt.transport import small_loop

a = A_LAT; XI = 2.5; NK = np.array([[1, 0, -1], [1, -1, 0]])           # windings of the two arrays
M = 4; PHI = np.arctan(np.sqrt(3) / (2 * M + 1)); LY = 2 * np.pi / np.sin(PHI); XS = 9 * a
RHOS = (20, 25, 30, 35, 40, 45); CONF = [(60, -1), (120, 1)]        # the sense in which the wall gains one colloid per period and loop
Y2S = (0.2, 0.35, 0.5, 0.65, 0.8); TS = [(al, be) for al in (0.0, 0.25, 0.5, 0.75) for be in (0.0, 0.25, 0.5, 0.75)]


class Wall:
    def __init__(self, alpha, beta, y2):
        self.c0 = G @ (alpha * A1 + beta * A2); self.zk = np.array([0.0, 1j * y2 * LY])

    def fields(self, P):
        """phases (3, n), amplitudes (3, n) and their gradients (3, n, 2)"""
        x, y = P[:, 0], P[:, 1]; z = x + 1j * y; w = np.sqrt(x * x + XI * XI)
        th = self.c0[:, None] + np.cos(PHI) * (G @ P.T) - np.sin(PHI) * G[:, 1:2] * w[None]
        dth = np.cos(PHI) * np.repeat(G[:, None, :], len(P), 1); dth[:, :, 0] -= np.sin(PHI) * G[:, 1:2] * (x / w)[None]
        A = np.ones((3, len(P))); dlnA = np.zeros((3, len(P), 2))
        for k in range(2):
            u = np.pi * (z - self.zk[k]) / LY; ur = ((u.imag + np.pi / 2) % np.pi) - np.pi / 2; u = u.real + 1j * ur      # one period (sinh changes sign by i pi)
            flip = np.round((np.pi * (y - self.zk[k].imag) / LY - ur) / np.pi)                                             # number of periods removed
            s = np.sinh(u); Fp = (np.pi / LY) * np.cosh(u) / s
            arg = np.angle(s) + np.pi * flip - np.pi / 2
            rho = (LY / np.pi) * np.abs(s); T = np.tanh(rho / XI); dT = (1 - T * T) / XI * rho / np.maximum(T, 1e-12)      # d ln T = dT * d ln rho
            for i in range(3):
                if NK[k, i]:
                    th[i] += NK[k, i] * arg; dth[i, :, 0] += NK[k, i] * Fp.imag; dth[i, :, 1] += NK[k, i] * Fp.real
                    A[i] *= T; dlnA[i, :, 0] += dT * Fp.real; dlnA[i, :, 1] += -dT * Fp.imag
        return th, A, dth, dlnA

    def grad(self, P, c):
        th, A, dth, dlnA = self.fields(P); q = c[:, None] * np.exp(-1j * th)
        return -np.einsum('in,inj->nj', A * q.real, dlnA) - np.einsum('in,inj->nj', A * q.imag, dth)

    def energy(self, P, c):
        th, A, _, _ = self.fields(P)
        return -(A * (c[:, None] * np.exp(-1j * th)).real).sum(0)

    def climb(self):
        """climb phases of the two cores: smooth phase of the non-winding wave (2 for array 1, 3 for array 2) at the core, in units of 2 pi"""
        out = []
        for k, i in ((0, 1), (1, 2)):
            p = np.array([[self.zk[k].real + 1e-6, self.zk[k].imag]]); th = self.fields(p)[0][i, 0]
            out.append(float((th / (2 * np.pi)) % 1))
        return out


def wrap(P):
    P = P.copy(); P[:, 1] %= LY
    return P


def drive(W, L, P, inner=20, eta=0.3):
    for H in L:
        c = coeffs(H, 1.0); sc = eta / np.abs(c).max()
        for _ in range(inner):
            P = P - sc * W.grad(P, c)
    return P


def populate(W, c):
    rng = np.random.default_rng(0); P = np.column_stack([rng.uniform(-XS, XS, 2500), rng.uniform(0, LY, 2500)])
    for _ in range(300):
        P = P - 0.3 / np.abs(c).max() * W.grad(P, c)
    P = P[np.abs(P[:, 0]) < XS]; Q = wrap(P)
    big = np.concatenate([Q, Q + [0, LY], Q - [0, LY]]); tr = cKDTree(big); keep = []; seen = np.zeros(len(Q), bool)
    for i in range(len(Q)):
        if not seen[i]:
            nb = np.array(tr.query_ball_point(Q[i], 0.3 * a)) % len(Q); seen[nb] = True; keep.append(i)
    return P[keep]


def run(job):
    """returns [alpha, beta, y2, climb1, climb2, g0, sense, rho, colloids, gain per loop (first two loops, |x| < 4a), sinks, colloids in sinks]"""
    al, be, y2, g0, sense, rho = job
    W = Wall(al, be, y2); L = small_loop(np.pi / 2, np.radians(g0), np.radians(rho), T=300, sense=sense)
    P = populate(W, coeffs(L[0], 1.0)); n0 = np.sum(np.abs(P[:, 0]) < 4 * a); S = [P.copy()]
    for _ in range(6):
        P = drive(W, L, P); S.append(P.copy())
    S = np.array(S); gain = (np.sum(np.abs(S[2][:, 0]) < 4 * a) - n0) / 2
    still = (np.hypot(*(S[-1] - S[-3]).T) < a / 2) & (np.abs(S[-1][:, 0]) < 2.5 * a); Q = wrap(S[-1][still]); sinks = inpile = 0
    if len(Q):
        big = np.concatenate([Q, Q + [0, LY], Q - [0, LY]]); tr = cKDTree(big); seen = np.zeros(len(Q), bool)
        for i in range(len(Q)):
            if not seen[i]:
                nb = np.unique(np.array(tr.query_ball_point(Q[i], 0.3 * a)) % len(Q)); seen[nb] = True
                if len(nb) >= 3:
                    sinks += 1; inpile += len(nb)
    c1, c2 = W.climb()
    return [al, be, y2, round(c1, 3), round(c2, 3), g0, sense, rho, len(P), float(gain), sinks, inpile]


def core_coords(al, be, y2):
    """glide x and climb psi (in units of 2 pi) of the two cores: smooth phases (total minus the core's own winding) at the core;
    wave 1 winds at both, the climb wave is 2 for array 1 and 3 for array 2; x = (theta_1 + psi / 2) / 2 pi as in script 33"""
    W = Wall(al, be, y2); out = []
    for k, ic in ((0, 1), (1, 2)):
        zk = W.zk[k]; th = W.c0 + np.cos(PHI) * (G @ np.array([zk.real, zk.imag])) - np.sin(PHI) * G[:, 1] * np.sqrt(zk.real ** 2 + XI ** 2)
        th = th + NK[1 - k] * (np.angle(np.sinh(np.pi * (zk - W.zk[1 - k]) / LY)) - np.pi / 2) + NK[k] * (-np.pi / 2)
        out += [float(((th[0] + th[ic] / 2) / (2 * np.pi)) % 1), float((th[ic] / (2 * np.pi)) % 1)]
    return out


def table():
    import collections
    T = collections.defaultdict(dict)
    for r in csv.DictReader(open(DATA / 'two_array_boundary_model_runs.csv')):
        T[(float(r['alpha']), float(r['beta']), float(r['y2_over_Ly']), int(r['lens_azimuth_deg']))][int(r['loop_radius_deg'])] = int(r['sinks'])
    rows = []
    for (al, be, y2, g0), d in sorted(T.items()):
        s = [d[r] > 0 for r in sorted(d)]; re = any((not s[i]) and any(s[i + 1:]) and any(s[:i]) for i in range(len(s)))
        rows.append([al, be, y2, g0] + [round(v, 3) for v in core_coords(al, be, y2)] + [max([r for r, v in d.items() if v > 0], default=0), int(re), ''.join(str(min(9, d[r])) for r in sorted(d))])
    with open(DATA / 'two_array_boundary_model.csv', 'w', newline='') as fh:
        w = csv.writer(fh); w.writerow(['alpha', 'beta', 'y2_over_Ly', 'lens_azimuth_deg', 'glide_1', 'climb_1', 'glide_2', 'climb_2', 'largest_radius_with_sink', 'reentrant', 'sinks_at_20_25_30_35_40_45']); w.writerows(rows)
    A = np.array([r[:10] for r in rows], float)
    for g0 in (60, 120):
        v = A[A[:, 3] == g0, 8]
        print(f'lens {g0}: {len(v)} arrangements; no sink from 20 deg: {np.sum(v == 0)}, largest radius with a sink 20-25: {np.sum((v > 0) & (v <= 25))}, 30-35: {np.sum((v >= 30) & (v <= 35))}, 40-45: {np.sum(v >= 40)}; re-entrant: {int(A[A[:, 3] == g0, 9].sum())}')
    same = close = 0
    for al, be in TS:
        v = [r[8] for r in rows if r[0] == al and r[1] == be and r[3] == 60]; same += len(set(v)) == 1; close += max(v) - min(v) <= 5
    print(f'lens 60, 16 arrangements of the core that takes the row: same largest radius for all five positions of the other array: {same}; within 5 deg: {close}')


def fit():
    """fit of the relaxed 21.8 deg boundaries; wall 2 of the box is turned by 180 deg, which puts grain A on the right"""
    import importlib.util, collections
    from pathlib import Path
    from scipy.optimize import minimize

    def mod(name, f):
        spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(f)); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
        return m
    s35 = mod('s35', '35_boundary_control_space.py'); s48 = mod('s48', '48_boundary_second_lens_loop.py')
    phi, n, L, N, dx = s35.geometry(M)

    def make(y2, x1, x2):
        W = Wall(0.0, 0.0, y2); W.zk = np.array([x1 + 0j, x2 + 1j * y2 * LY])
        return W

    def score(par, Xw, Yw, v, full=False):
        dxo, dy, y2, x1, x2 = par; sel = np.abs(Xw - dxo) < 1.5 * a
        th, A, _, _ = make(y2, x1, x2).fields(np.column_stack([Xw[sel] - dxo, Yw[sel] - dy])); vs = v[sel]
        p = (A * np.cos(th)) @ vs; q = (A * np.sin(th)) @ vs; sc = np.hypot(p, q).sum() / np.sqrt((vs ** 2).sum() * (A ** 2).sum() / 2)
        return (sc, np.arctan2(-q, p)) if full else -sc
    sh = collections.defaultdict(lambda: collections.defaultdict(int))
    for r in csv.DictReader(open(DATA / 'boundary_sinks.csv')):
        if r['m'] == str(M) and r['lens_azimuth_deg'] == '60':
            sh[(int(r['seed']), int(r['boundary']), 60)][int(r['loop_radius_deg'])] = max(sh[(int(r['seed']), int(r['boundary']), 60)][int(r['loop_radius_deg'])], int(r['accumulating_sites']))
    for sd in (0, 1):
        for sense in (-1, 1):
            for rho in RHOS:
                for b, vv in enumerate(s48.sinks(M, sd, 120, sense, rho)):
                    sh[(sd, b + 1, 120)][rho] = max(sh[(sd, b + 1, 120)][rho], vv)
    rows = []; orig = Wall.__init__
    for sd in (0, 1):
        u = np.load(CACHE / f'bicrystal_m{M}_s{sd}.npz')['u']; xs = np.arange(N) * dx; X, Y = np.meshgrid(xs, xs, indexing='ij')
        for wall, xb in ((1, L / 4), (2, 3 * L / 4)):
            Xw, Yw = (X - xb, Y) if wall == 1 else (-(X - xb), -Y); m = np.abs(Xw) < 3 * a; Xw, Yw, v = Xw[m], Yw[m], u[m].astype(float); v = v - v.mean(); best = None
            for y2s in (0.2, 0.4, 0.55, 0.8):
                for dys in np.arange(8) * LY / 8:
                    for x12 in ((0, 0), (0.3 * a, -0.3 * a), (-0.3 * a, 0.3 * a)):
                        r = minimize(score, [0.3 * a, dys, y2s, x12[0], x12[1]], args=(Xw, Yw, v), method='Nelder-Mead', options=dict(xatol=0.02, fatol=1e-5, maxiter=400))
                        if best is None or r.fun < best.fun:
                            best = r
            sc, c = score(best.x, Xw, Yw, v, full=True); dxo, dy, y2, x1, x2 = best.x; y2 = y2 % 1; al, be = (c[0] / 2 / np.pi) % 1, (c[1] / 2 / np.pi) % 1

            def init(self, al_, be_, y2_, x1=x1, x2=x2):
                orig(self, al_, be_, y2_); self.zk = np.array([x1 + 0j, x2 + 1j * y2_ * LY])
            Wall.__init__ = init
            for g0, s in CONF:
                pat = ''.join(str(min(9, run((al, be, y2, g0, s, rho))[10])) for rho in RHOS); srow = [sh[(sd, wall, g0)][rho] for rho in RHOS]
                rows.append([sd, wall, round(float(sc), 4), round(float(y2), 3), round(float(x1 / a), 3), round(float(x2 / a), 3), round(float(al), 3), round(float(be), 3),
                             round(float((c.sum() + np.pi) % (2 * np.pi) - np.pi), 3), g0, ''.join(str(min(9, x)) for x in srow), pat, sum((x > 0) == (ch != '0') for x, ch in zip(srow, pat))])
                print(*rows[-1], flush=True)
            Wall.__init__ = orig
    with open(DATA / 'two_array_fit_m4.csv', 'w', newline='') as fh:
        w = csv.writer(fh); w.writerow(['seed', 'boundary', 'fit_correlation', 'y2_over_Ly', 'x1_over_a', 'x2_over_a', 'alpha', 'beta', 'triple_phase', 'lens_azimuth_deg',
                                        'relaxed_sinks_at_20_45', 'model_sinks_at_20_45', 'radii_in_agreement_of_6']); w.writerows(rows)


if __name__ == '__main__':
    if sys.argv[1:] == ['test']:
        W = Wall(0.0, 0.0, 0.5); rng = np.random.default_rng(1); P = np.column_stack([rng.uniform(-30, 30, 200), rng.uniform(0, LY, 200)]); c = coeffs(np.array([0.3, 0.5, 0.81]) / np.linalg.norm([0.3, 0.5, 0.81]), 1.0)
        g = W.grad(P, c); h = 1e-5; gn = np.column_stack([(W.energy(P + [h, 0], c) - W.energy(P - [h, 0], c)) / 2 / h, (W.energy(P + [0, h], c) - W.energy(P - [0, h], c)) / 2 / h])
        print('gradient check, largest error', np.abs(g - gn).max())
        print('periodicity in y, largest energy difference', np.abs(W.energy(P, c) - W.energy(P + [0, LY], c)).max())
        for side, R in ((+1, PHI), (-1, -PHI)):
            Q = np.column_stack([side * rng.uniform(25, 40, 50), rng.uniform(0, LY, 50)]); th = W.fields(Q)[0]
            Gr = G @ np.array([[np.cos(R), np.sin(R)], [-np.sin(R), np.cos(R)]]); d = th - Gr @ Q.T; d = (d - d[:, :1] + np.pi) % (2 * np.pi) - np.pi
            print('far field of grain', 'A' if side > 0 else 'B', ': phase minus rotated lattice, spread', np.abs(d).max(), ' sum of the three phases mod 2 pi', np.abs((th.sum(0) + np.pi) % (2 * np.pi) - np.pi).max())
        for job in ((0.0, 0.0, 0.5, 60, 1, 30), (0.0, 0.0, 0.5, 60, -1, 30), (0.0, 0.0, 0.2, 120, 1, 45)):
            t0 = time.time(); print(run(job), round(time.time() - t0, 1), 's', flush=True)
    elif sys.argv[1:] == ['run']:
        JOBS = [(al, be, y2, g0, s, rho) for y2 in Y2S for al, be in TS for g0, s in CONF for rho in RHOS]
        with ProcessPoolExecutor(2) as ex, open(DATA / 'two_array_boundary_model_runs.csv', 'w', newline='') as fh:
            w = csv.writer(fh); w.writerow(['alpha', 'beta', 'y2_over_Ly', 'climb_phase_1', 'climb_phase_2', 'lens_azimuth_deg', 'sense', 'loop_radius_deg', 'colloids', 'gain_per_loop', 'sinks', 'colloids_in_sinks'])
            for i, row in enumerate(ex.map(run, JOBS, chunksize=4)):
                w.writerow(row); fh.flush()
                if i % 240 == 239:
                    print(i + 1, 'of', len(JOBS), flush=True)
    elif sys.argv[1:] == ['fit']:
        fit()
    else:
        table()
