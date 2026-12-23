"""Where a dislocation core sits in a relaxed hexagonal pattern, and what the sink then does.

Core phases.  Write the pattern around a core at rc (R = r - rc) as u = sum |A_i| cos(G_i.R + n_i phi + D_i),
D_1 + D_2 + D_3 = 0.  For b = a1 (n = +1, 0, -1) two phases are left:
    x   = (D_pos - D_neg) / 4 pi   glide coordinate  (rc = x b gives this x)
    psi = D_surviving              climb coordinate  (phase of the wave that survives at the core)
with (x, psi) ~ (x + 1, psi) ~ (x + 1/2, psi + 2 pi).  Rotation by -60 deg and the mirror X -> -X combine to
E(x, psi) = E(1/3 - x, psi): the mirror line is x = 1/6 (= 2/3 after psi -> psi + 2 pi), one line on the torus.
psi is not fixed by symmetry.  All other b are brought to b = a1 by rotations (and C2 = complex conjugation).

(A) check of the phase reader on synthetic cores; (B) Swift-Hohenberg relaxation (eps = 0.3, g2 = 1) of dislocation
quadrupoles started at many (x, psi); (C) (x, psi) of isolated dislocations in the ramped patterns of scripts 17, 20, 23;
(D) arrival modes on the relaxed SH patterns themselves.   Usage: python 29_core_equilibrium.py [relax|kz|modes|all] (no argument: redraw)
"""
from _common import *
import numpy as np, csv, sys, struct, subprocess, importlib.util
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import scipy.fft as sfft
from scipy.ndimage import map_coordinates
from scipy.spatial import cKDTree
from frt import sh
from frt.model import A_LAT, A1, G, coeffs
from frt.transport import small_loop

a = A_LAT
NB, P_, Q_ = 240, 15, 26                    # box 15 x 4 pi  by  26 x 4 pi / sqrt3: square to 0.07 %
DXB = 4 * np.pi * P_ / NB


# ------------------------------------------------------------------ reading the core phases
def core_phases(u, dx, r0, theta=0.0, s=3.0, ring=1.0, search=0.9, iters=1, full=False):
    """(x, psi, rc, sign) of the dislocation nearest r0 in a periodic field; theta = lattice rotation (rad).
    Envelopes give starting values; a least-squares fit of the model core gives the values returned:
    x, psi, position, core width xi, rms residual / std.   Returns None unless the ring winding numbers are a permutation of (1, 0, -1)."""
    N = u.shape[0]; Lb = N * dx
    # local patch centred at r0
    m = int(np.ceil((ring * a + search * a + 4 * s) / dx))
    i0 = np.round(np.array(r0) / dx).astype(int)
    ii = np.arange(-m, m + 1)
    W = u[np.ix_((i0[0] + ii) % N, (i0[1] + ii) % N)].astype(float)
    X, Y = np.meshgrid(ii * dx, ii * dx, indexing='ij')          # coordinates relative to grid point i0
    c, sn = np.cos(theta), np.sin(theta)
    Gr = G @ np.array([[c, sn], [-sn, c]])
    from scipy.ndimage import gaussian_filter
    W = W - W.mean()
    # envelopes of the first shell, with second shell and mean as nuisance fields; iterating on the residual removes
    # the cross-talk between waves (all neighbours in k are at distance 1) and part of the smoothing
    ks = np.concatenate([Gr, [Gr[0] - Gr[1], Gr[1] - Gr[2], Gr[2] - Gr[0]], [[0, 0]]])
    car = [np.exp(1j * (g[0] * X + g[1] * Y)) for g in ks]
    amp = np.zeros((7,) + W.shape, complex)
    for it in range(iters):
        res = W - sum(np.real(amp[k] * car[k]) for k in range(7))
        for k in range(7):
            z = res * np.conj(car[k])
            f = 1.0 if k == 6 else 2.0
            amp[k] += 0.8 * f * (gaussian_filter(z.real, s / dx) + 1j * gaussian_filter(z.imag, s / dx))
    def at(k, p):
        co = (np.asarray(p) / dx + m).T
        return map_coordinates(amp[k].real, co, order=3) + 1j * map_coordinates(amp[k].imag, co, order=3)
    ang = np.linspace(0, 2 * np.pi, 73)[:-1]
    circ = np.stack([np.cos(ang), np.sin(ang)], 1)
    rc = np.zeros(2)
    for it in range(4):
        vals = [at(k, rc + ring * a * circ) for k in range(3)]
        n = np.array([int(np.round(np.sum(np.angle(np.roll(v, -1) / v)) / (2 * np.pi))) for v in vals])
        if sorted(n) != [-1, 0, 1]:
            return None
        zs = []
        for k in np.nonzero(n)[0]:                                # zero of each vanishing wave: grid minimum + Newton
            gr = np.linspace(-search * a, search * a, 41)
            pts = np.stack(np.meshgrid(gr, gr, indexing='ij'), -1).reshape(-1, 2) + rc
            p = pts[np.argmin(np.abs(at(k, pts)))]
            for _ in range(8):
                h = 0.05
                f = at(k, p[None])[0]
                fx = (at(k, p[None] + [h, 0])[0] - at(k, p[None] - [h, 0])[0]) / (2 * h)
                fy = (at(k, p[None] + [0, h])[0] - at(k, p[None] - [0, h])[0]) / (2 * h)
                J = np.array([[fx.real, fy.real], [fx.imag, fy.imag]])
                if abs(np.linalg.det(J)) < 1e-12:
                    break
                p = p - np.clip(np.linalg.solve(J, [f.real, f.imag]), -0.5, 0.5)
            zs.append(p)
        rc = np.mean(zs, 0)
        if np.hypot(*rc) > search * a:
            return None
    phi = ang
    D = np.array([np.angle(np.mean(np.exp(1j * (np.angle(at(k, rc + ring * a * circ)) + 0 * phi - n[k] * phi))))
                  for k in range(3)]) + Gr @ rc
    # b-frame: phi measured from G_pos; class B (surviving = pos - 120 deg) -> C2 (conjugate, R -> -R)
    pos, neg, sv = int(np.argmax(n)), int(np.argmin(n)), int(np.nonzero(n == 0)[0][0])
    flipped = sv != (pos + 1) % 3
    n_raw = n.copy()                                              # winding numbers of the three waves as measured
    if flipped:
        D = n * -1 * np.pi - D                                    # D'_j = n'_j pi - D_j with n' = -n
        n = -n
        pos, neg = neg, pos
    ref = 2 * np.pi * pos / 3 + theta                             # direction of G_pos
    D = D + n * ref                                               # phi = phi' + ref
    Dp, Dn, psi = D[pos], D[neg], np.angle(np.exp(1j * D[sv]))
    Dn = Dn - 2 * np.pi * np.round((Dp + Dn + psi) / (2 * np.pi)) # sum = 0 (up-hexagons)
    x = ((Dp - Dn) / (4 * np.pi)) % 1.0
    # body frame (G_pos along +X, surviving wave at +120 deg; after C2 the axis is ref + pi)
    axis = ref + (np.pi if flipped else 0.0)
    fit = fit_core(W, X, Y, rc, axis, x, psi)
    if fit is None:
        return None
    x, psi, rc, xi, rms = fit
    return (x, psi, i0 * dx + rc, xi, rms) + ((n_raw, flipped) if full else ())


def fit_core(W, X, Y, rc, axis, x, psi, R=1.6):
    """least-squares fit of u = sum_i A_i(r) cos(G_i.(1 + e)R + n_i phi + D_i) + second shell + mean on a disk |R| < R a;
    A_i = Av tanh(r / xi) for the two vanishing waves, As for the surviving one, e a 2 x 2 distortion"""
    from scipy.optimize import least_squares
    c, s_ = np.cos(axis), np.sin(axis)
    sel = np.hypot(X - rc[0], Y - rc[1]) < R * a
    xx, yy, w = X[sel], Y[sel], W[sel]
    A0 = np.sqrt(np.mean(w ** 2) * 2 / 3)
    n = np.array([1, 0, -1])
    def model(p):
        dx_, dy_ = xx - p[0], yy - p[1]
        U_, V_ = c * dx_ + s_ * dy_, -s_ * dx_ + c * dy_
        rr = np.hypot(U_, V_) + 1e-9; ph = np.arctan2(V_, U_)
        U2, V2 = U_ + p[8] * U_ + p[9] * V_, V_ + p[10] * U_ + p[11] * V_
        D = np.array([2 * np.pi * p[2] - p[3] / 2, p[3], -2 * np.pi * p[2] - p[3] / 2])
        th = G[:, :1] * U2 + G[:, 1:] * V2 + n[:, None] * ph + D[:, None]
        t = np.tanh(rr / abs(p[4]))
        A = np.array([p[5] * t, p[6] * np.ones_like(t), p[5] * t])
        first = np.sum(A * np.cos(th), 0)
        sec = p[7] * (A[0] * A[1] * np.cos(th[0] - th[1]) + A[1] * A[2] * np.cos(th[1] - th[2]) + A[2] * A[0] * np.cos(th[2] - th[0]))
        return first + sec + p[12]
    best = None
    for xi0 in (1.5, 4.0):
        p0 = np.array([rc[0], rc[1], x, psi, xi0, A0, A0, 0.1, 0, 0, 0, 0, 0.0])
        r = least_squares(lambda p: model(p) - w, p0, x_scale=[.5, .5, .1, .5, 1, .1, .1, .3, .03, .03, .03, .03, .05], max_nfev=60)
        if best is None or r.cost < best.cost:
            best = r
    p = best.x
    if p[5] < 0 or p[6] < 0 or np.hypot(p[0] - rc[0], p[1] - rc[1]) > 0.6 * a:
        return None
    psi, x = p[3], p[2]
    k = np.round(psi / (2 * np.pi)); psi, x = psi - 2 * np.pi * k, x + 0.5 * k      # (x, psi) ~ (x + 1/2, psi + 2 pi)
    return float(x % 1), float(psi), p[:2], float(abs(p[4])), float(np.sqrt(np.mean(best.fun ** 2) / np.var(w)))


def mirror_phase(x, psi):
    """climb phase in (-2 pi, 2 pi] on the cell where the mirror line is x = 1/6: returns (x - 1/6 in (-1/4, 1/4], psi4)"""
    x, psi = np.asarray(x, float), np.asarray(psi, float)
    d = (x - 1 / 6 + 0.5) % 1 - 0.5
    far = np.abs(d) > 0.25
    psi4 = np.where(far, psi + 2 * np.pi, psi)
    d = np.where(far, d - 0.5 * np.sign(d), d)
    return d, (psi4 + 2 * np.pi) % (4 * np.pi) - 2 * np.pi


# ------------------------------------------------------------------ quadrupole of dislocations b = +-a1
def quad_field(offs, xi=3.0, amp=0.35, N=NB, dx=DXB):
    """+b, -b, +b, -b on a checkerboard; offs (4, 2) shifts of the cores from the symmetric sites"""
    Lb = N * dx
    xs = np.arange(N) * dx
    X, Y = np.meshgrid(xs, xs, indexing='ij'); Z = X + 1j * Y
    sites = Lb * np.array([[.25, .25], [.75, .25], [.75, .75], [.25, .75]]) + offs
    sg = np.array([1, -1, 1, -1])
    ph = np.ones((N, N), complex); mod = np.ones((N, N))
    for (cx, cy), q in zip(sites, sg):
        z0 = cx + 1j * cy
        for m in range(-3, 4):                                   # rows of periodic images: sin(pi (z - z0)/L)
            w = np.sin(np.pi * (Z - z0 - 1j * m * Lb) / Lb)
            w = w / (np.abs(w) + 1e-30)
            ph = ph * (w if q > 0 else np.conj(w))
        ddx = (X - cx + Lb / 2) % Lb - Lb / 2; ddy = (Y - cy + Lb / 2) % Lb - Lb / 2
        mod = mod * np.tanh(np.hypot(ddx, ddy) / xi)
    # residual linear twist from the dipole moment of the offsets is left to relax
    gy = 2 * np.pi * Q_ / Lb * 0.5 * 2                            # exact box wavevectors
    G1 = np.array([2 * np.pi * 2 * P_ / Lb, 0]); G2 = np.array([-2 * np.pi * P_ / Lb, 2 * np.pi * Q_ / Lb])
    G3 = -G1 - G2
    u = 0
    for g, n in zip((G1, G2, G3), (1, 0, -1)):
        e = np.exp(1j * (g[0] * X + g[1] * Y))
        u = u + amp * np.real(e * (ph if n == 1 else np.conj(ph) if n == -1 else 1) * (mod if n else 1))
    return u.astype(np.float32), sites, sg


def relax(u, eps=0.3, g2=1.0, tmax=4000, dt=0.5, dx=DXB, every=None, sites=None):
    N = u.shape[0]
    KX, KY = sh.wavenumbers(N, dx)
    K2 = (KX ** 2 + KY ** 2).astype(np.float32); Lk = -(1 - K2) ** 2
    E = np.exp(Lk * dt).astype(np.float32)
    Phi = np.where(np.abs(Lk) > 1e-8, (np.exp(Lk * dt) - 1) / np.where(np.abs(Lk) > 1e-8, Lk, 1), dt).astype(np.float32)
    uk = sfft.rfft2(u); tr = []
    pts = None if sites is None else [np.array(s) for s in sites]
    for n in range(int(tmax / dt) + 1):
        if every and n % int(every / dt) == 0 and n * dt >= 20:
            row = [n * dt]
            for j, p in enumerate(pts):
                q = core_phases(u, dx, p)
                if q is None:
                    row += [np.nan] * 4
                else:
                    pts[j] = q[2]; row += [q[0], q[1], q[2][0], q[2][1]]
            tr.append(row)
        uk = E * uk + Phi * sfft.rfft2(eps * u + g2 * u * u - u ** 3)
        u = sfft.irfft2(uk, s=(N, N)).astype(np.float32)
    return u, np.array(tr)


def relax_job(job):
    seed, eps = job
    f = CACHE / f'core_relax_eps{eps:g}_s{seed}.npz'
    if not f.exists():
        rng = np.random.default_rng(100 + seed)
        u0, sites, sg = quad_field(rng.uniform(-0.5, 0.5, (4, 2)) * a)
        u, tr = relax(u0, eps=eps, every=100, sites=sites)
        np.savez_compressed(f, u0=u0, u=u, tr=tr, sg=sg)
    return job


def selftest():
    """synthetic cores of all six b at random (x, psi), and mirror images: read back"""
    rng = np.random.default_rng(0); worst = 0
    N = 240; dx = DXB; xs = (np.arange(N) - N // 2) * dx
    X, Y = np.meshgrid(xs, xs, indexing='ij')
    for k in range(24):
        x0, psi0 = rng.random(), rng.uniform(-np.pi, np.pi)
        rot = k % 6 * np.pi / 3 + (0 if k < 12 else rng.uniform(-.4, .4)); mir = -1 if k % 2 else 1
        R0 = rng.uniform(-3, 3, 2)
        Xr, Yr = X - R0[0], Y - R0[1]
        c, s_ = np.cos(rot), np.sin(rot)
        U_, V_ = c * Xr + s_ * Yr, -s_ * Xr + c * Yr               # body frame
        U_ = mir * U_
        phi = np.arctan2(V_, U_); rr = np.hypot(U_, V_)
        Dl = [2 * np.pi * x0 - psi0 / 2, psi0, -2 * np.pi * x0 - psi0 / 2]
        u = sum((np.tanh(rr / 1.5) if n else 1) * np.cos(g[0] * U_ + g[1] * V_ + n * phi + d) for g, n, d in zip(G, (1, 0, -1), Dl))
        th = (rot + np.pi / 6) % (np.pi / 3) - np.pi / 6
        q = core_phases(u, dx, R0 + np.array([N // 2 * dx] * 2) + rng.uniform(-1.5, 1.5, 2), theta=th)
        want = (x0, psi0) if mir > 0 else ((1 / 3 - x0) % 1, psi0)
        d1, p1 = mirror_phase(q[0], q[1]); d2, p2 = mirror_phase(*want)
        # compare on the torus
        e = min(np.hypot(((q[0] - want[0] + h + .5) % 1 - .5) * 2 * np.pi, (q[1] - want[1] + 4 * np.pi * h + 2 * np.pi) % (4 * np.pi) - 2 * np.pi) for h in (0, .5))
        worst = max(worst, e)
        print(k, 'mirror' if mir < 0 else 'proper', np.round(want, 3), np.round(q[:2], 3), round(e, 3))
    print('worst error (rad)', worst)


# ------------------------------------------------------------------ isolated dislocations of the ramped patterns
def isolated_cores(u, dx):
    """(x, psi, xi, rms, theta, distance to the next defect / a) of 5-7 pairs with no other defect within 2.5 a"""
    from scipy.spatial import Delaunay
    N = u.shape[0]; Lb = N * dx
    P = np.mod(sh.peaks(u, dx), Lb)
    z = sh.coordination(P, Lb); ps = sh.psi6(P, Lb)
    d5, d7, dd = np.nonzero(z == 5)[0], np.nonzero(z == 7)[0], np.nonzero(z != 6)[0]
    tree = cKDTree(P, boxsize=Lb); out = []
    def sep(p, q):
        e = q - p; return e - Lb * np.round(e / Lb)
    for i in d5:
        if len(d7) == 0:
            break
        e = sep(P[i], P[d7]); r = np.hypot(e[:, 0], e[:, 1]); k = int(np.argmin(r))
        if r[k] > 1.5 * a:
            continue
        mid = (P[i] + 0.5 * e[k]) % Lb
        oth = np.array([q for q in dd if q != i and q != d7[k]], int)
        iso = np.min(np.hypot(*sep(mid, P[oth]).T)) / a if len(oth) else np.inf
        if iso < 2.5:
            continue
        nb = [j for j in tree.query_ball_point(mid, 3 * a) if np.hypot(*sep(mid, P[j])) > 1.3 * a]
        th = np.angle(np.mean(ps[nb])) / 6 + np.pi / 6
        th = (th + np.pi / 6) % (np.pi / 3) - np.pi / 6
        q = core_phases(u, dx, mid, theta=th)
        if q is not None:
            out.append((q[0], q[1], q[3], q[4], np.degrees(th), iso))
    return out


def kz_scan():
    rows = []
    for f in sorted(CACHE.glob('sh_g*_s*.npz')) + sorted(CACHE.glob('front_*_s*.npz')):
        nm = f.stem
        if 'mu0.003' in nm:                                        # stripes mixed in (5.16)
            continue
        fam = 'uniform ' + nm.split('_')[1] if nm.startswith('sh_') else ('seeded front' if 'seeded' in nm else 'front')
        for q in isolated_cores(np.load(f)['u'], np.pi / 4):
            rows.append([fam, nm] + [round(float(v), 4) for v in q])
    with open(DATA / 'core_phase_kz.csv', 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['family', 'run', 'x_glide', 'psi_climb_rad', 'xi_fit', 'rms_over_std', 'grain_theta_deg', 'distance_next_defect_over_a'])
        w.writerows(rows)
    return rows


def relax_table(seeds, epss):
    rows = []
    for eps in epss:
        for s in seeds[eps]:
            d = np.load(CACHE / f'core_relax_eps{eps:g}_s{s}.npz'); tr = d['tr']
            for j in range(4):
                q = core_phases(d['u'], DXB, tr[-1, 3 + 4 * j:5 + 4 * j]) if np.isfinite(tr[-1, 1 + 4 * j]) else None
                rows.append([eps, s, j, int(d['sg'][j])] + [round(float(v), 4) for v in tr[0, 1 + 4 * j:3 + 4 * j]]
                            + ([round(float(v), 4) for v in (q[0], q[1], q[3], q[4])] if q else [''] * 4))
    with open(DATA / 'core_phase_relaxed.csv', 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['eps', 'seed', 'core', 'burgers_sign', 'x_at_t20', 'psi_at_t20', 'x_relaxed', 'psi_relaxed', 'xi_fit', 'rms_over_std'])
        w.writerows(rows)
    return rows


# ------------------------------------------------------------------ arrivals on the relaxed Swift-Hohenberg patterns
def _s18():
    spec = importlib.util.spec_from_file_location('s18b', Path(__file__).with_name('18_transport_on_kz.py'))
    s18 = importlib.util.module_from_spec(spec); spec.loader.exec_module(s18)
    s18.N, s18.DX, s18.Lbox = NB, DXB, NB * DXB
    return s18


def sh_modes(job):
    """no interactions, every trap filled, 5 loops: pairs near each core that is a sink of this loop sense"""
    seed, rho, sense, eps = job
    from scipy import ndimage
    s18 = _s18(); T = 600; Lb = NB * DXB
    d = np.load(CACHE / f'core_relax_eps{eps:g}_s{seed}.npz')
    Gr, Bmax = s18.basis_gradients(d['u']); amp = max(Bmax) / 3.0
    L = small_loop(np.pi / 2, 0.0, np.radians(rho), T=T, sense=sense)
    SC = np.array([np.abs(coeffs(H, 1.0)).max() for H in L]) + 1e-12
    c = s18.coef(L[0]); gx = sum(ci * g[0] for ci, g in zip(c, Gr)); gy = sum(ci * g[1] for ci, g in zip(c, Gr))
    P = np.random.default_rng(1).random((8000, 2)) * Lb
    for _ in range(600):
        idx = (P / DXB).T
        P = (P - 0.3 / amp * np.stack([ndimage.map_coordinates(q, idx, order=1, mode='grid-wrap') for q in (gx, gy)], 1)) % Lb
    keep = []; tr = cKDTree(P, boxsize=Lb); seen = np.zeros(len(P), bool)
    for i in range(len(P)):
        if not seen[i]:
            keep.append(i); seen[tr.query_ball_point(P[i], 0.3 * a)] = True
    P = P[keep]
    fin = CACHE / f'shmode_{eps:g}_{seed}_{rho}_{sense}.in'; fout = fin.with_suffix('.bin')
    with open(fin, 'wb') as fh:
        fh.write(struct.pack('<5i', NB, len(L), 25, 5, len(P)))
        fh.write(struct.pack('<9d', DXB, 0.3, 0.0, 0.0, 0.05 * a, 0.0, 1.0, 3 * a, a))
        for gx, gy in Gr:
            fh.write((gx / amp).astype('<f4').tobytes()); fh.write((gy / amp).astype('<f4').tobytes())
        fh.write(np.column_stack([np.asarray(L), SC]).astype('<f8').tobytes()); fh.write(np.asarray(P, '<f8').tobytes())
    subprocess.run([str(CACHE / 'gridclog'), str(fin), str(fout)], check=True)
    W = np.fromfile(fout, '<f8').reshape(5, 2, len(P), 2)[:, 0]; fin.unlink()
    out = []
    for j in range(4):
        if d['sg'][j] != -sense:                                  # sense -1 carries D = +a2: sinks are b = +a1
            continue
        rc = d['tr'][-1, 3 + 4 * j:5 + 4 * j]; pairs, near = [], []
        for w in W:
            e = (w - rc + Lb / 2) % Lb - Lb / 2; w5 = e[np.hypot(*e.T) < 5.5 * a]
            pr = cKDTree(w5).query_pairs(0.1 * a, output_type='ndarray')
            pairs.append(len(pr)); near.append(int(np.sum(np.hypot(*w5[pr[:, 0]].T) < 1.2 * a)) if len(pr) else 0)
        mode = 'stacked' if near[-1] >= 10 else 'merged' if pairs[-1] > 0 else 'none'
        out.append([eps, seed, j, rho, mode, len(P)] + pairs + near)
    return out


EPS_SEEDS = {.03: 3, .05: 3, .1: 6, .15: 3, .2: 3, .25: 3, .3: 12}


def read(name):
    return list(csv.DictReader(open(DATA / name)))


def figure():
    R = [r for r in read('core_phase_relaxed.csv') if r['x_relaxed']]
    K = read('core_phase_kz.csv'); M = read('core_modes_sh.csv')
    fig, ax = plt.subplots(1, 4, figsize=(7.4, 2.35), gridspec_kw=dict(width_ratios=[1.15, 1, 1, 1]))
    d, p = mirror_phase([float(k['x_glide']) for k in K], [float(k['psi_climb_rad']) for k in K])
    p = np.mod(p + 1, 4 * np.pi) - 1
    fam = np.array([k['family'] for k in K]); fr = np.array(['front' in f for f in fam])
    ax[0].plot(d[~fr], p[~fr], 'o', ms=1.3, color='#1f5fa8', alpha=0.35, mew=0, label='uniform ramp')
    ax[0].plot(d[fr], p[fr], '^', ms=1.5, color='#E08A1E', alpha=0.35, mew=0, label='front ramp')
    ax[0].axvline(0, color='#333333', lw=0.7, ls='--'); ax[0].set_xlim(-.25, .25); ax[0].set_ylim(-1, 4 * np.pi - 1 + 2.6)
    ax[0].set_xlabel(r'glide position $x-\frac{1}{6}$'); ax[0].set_ylabel(r'climb phase $\psi$ (rad)')
    ax[0].legend(fontsize=5.5, frameon=False, loc='upper center', markerscale=2.5, ncol=1, borderpad=0)
    ax[1].hist(d, bins=np.linspace(-.25, .25, 41), density=True, color='#8fa9c4')
    ax[1].axhline(2, color='#C0392B', lw=0.9, ls='--'); ax[1].text(.25, 2.25, 'no preference', fontsize=5.5, color='#C0392B', ha='right')
    ax[1].set_xlabel(r'glide position $x-\frac{1}{6}$'); ax[1].set_ylabel('density'); ax[1].set_title(f'{len(d)} cores, ramped', fontsize=8)
    ep = np.array([float(r['eps']) for r in R]); dr, pr = mirror_phase([float(r['x_relaxed']) for r in R], [float(r['psi_relaxed']) for r in R])
    pr = np.mod(pr + 1, 4 * np.pi) - 1; keep = np.abs(dr) < .1
    ax[2].plot(ep, pr, 'o', ms=2.6, mfc='none', color='#333333', mew=0.6)
    ax[2].set_xlabel(r'reduced field $\varepsilon$'); ax[2].set_ylabel(r'relaxed $\psi$ (rad)'); ax[2].set_ylim(-1, 8)
    ax[2].set_title('relaxed cores', fontsize=8)
    for e, col, mk in ((.1, '#1f5fa8', 'o'), (.3, '#E08A1E', '^')):
        rh = sorted({int(m['loop_radius_deg']) for m in M})
        y = [np.mean([m['arrival_mode'] == 'merged' for m in M if float(m['eps']) == e and int(m['loop_radius_deg']) == r]) for r in rh]
        ax[3].plot(rh, y, '-', marker=mk, ms=3.5, lw=0.9, color=col, label=rf'$\varepsilon={e}$')
    ax[3].set_xlabel('loop radius (deg)'); ax[3].set_ylabel('fraction of open sinks'); ax[3].set_ylim(-.05, 1.08)
    ax[3].legend(fontsize=6, frameon=False, loc='lower right'); ax[3].set_title('relaxed patterns', fontsize=8)
    for a_ in ax:
        a_.xaxis.label.set_size(7.5); a_.yaxis.label.set_size(7.5); a_.tick_params(labelsize=7)
    fig.tight_layout(w_pad=0.6)
    for k, a_ in enumerate(ax):
        a_.text(-0.32, 1.06, 'abcd'[k], transform=a_.transAxes, fontweight='bold', fontsize=10)
    fig.savefig(FIG / 'fig27_core_equilibrium.png', dpi=400); plt.close(fig)


if __name__ == '__main__':
    what = sys.argv[1] if len(sys.argv) > 1 else 'plot'
    if what in ('relax', 'all'):
        with ProcessPoolExecutor(2) as ex:
            list(ex.map(relax_job, [(s, e) for e, n in EPS_SEEDS.items() for s in range(n)]))
        relax_table({e: range(n) for e, n in EPS_SEEDS.items()}, sorted(EPS_SEEDS))
    if what in ('kz', 'all'):
        kz_scan()
    if what in ('modes', 'all'):
        rows = []
        for e in (.1, .3):
            for rho in (12, 16, 20, 25, 30, 35, 40):
                for s in (0, 1, 2):
                    for sn in (-1, 1):
                        rows += sh_modes((s, rho, sn, e))
        with open(DATA / 'core_modes_sh.csv', 'w', newline='') as fh:
            w = csv.writer(fh)
            w.writerow(['eps', 'seed', 'core', 'loop_radius_deg', 'arrival_mode', 'n_colloids'] + [f'pairs_loop{k}' for k in range(1, 6)]
                       + [f'pairs_near_core_loop{k}' for k in range(1, 6)]); w.writerows(rows)
    figure()
