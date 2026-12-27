"""Is the threshold radius the Fresnel distance of the source, R_half = C k rho_s^2 ?  (notes 5.44)

Purely linear evolution of the spot of scripts 43 / 44 in the static disc eps0 (1 - r / R) up to max|u| = 0.2, at R = the half
radius measured for that preparation.  Two measures of the source radius:
  rho_m : rms angular harmonic about the disc centre, sqrt(<m^2>) / k.  m is conserved by the linear problem (the disc is round);
          a wave of harmonic m passes the centre at the distance m / k.
  rho_s : fit <cos 2 alpha>(r) = exp(-2 rho_s^2 / r^2) about the strongest point (as in 5.40).
Usage: python 46_source_radius.py run | (no argument: table)
"""
from _common import *
import numpy as np, csv, sys, importlib.util
from pathlib import Path
import scipy.fft as sfft
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.optimize import curve_fit
from concurrent.futures import ProcessPoolExecutor


def _load(name, f):
    sp = importlib.util.spec_from_file_location(name, Path(__file__).with_name(f)); m = importlib.util.module_from_spec(sp); sp.loader.exec_module(m); return m


s43, s44 = _load('s43', '43_spot_in_disc.py'), _load('s44', '44_spot_map.py')
DX, A_LAT = np.pi / 4, 4 * np.pi / np.sqrt(3)
SEEDS = range(16)
# (eps0, rho0, a0): preparations with a measured half radius at g2 = 1
PREP = [(0.1, 3.0, 1e-6), (0.15, 3.0, 1e-6), (0.2, 3.0, 1e-6), (0.3, 3.0, 1e-6), (0.2, 6.0, 1e-6), (0.2, 3.0, 1e-10),
        (0.2, 3.0, 0.03), (0.2, 6.0, 0.03), (0.3, 3.0, 0.03), (0.3, 6.0, 0.03)]


def verdicts(p):
    """(R list, verdict arrays) of the runs already made for this preparation."""
    e0, rho0, a0 = p
    if a0 == 0.03:
        return list(s43.RS), [s43.load((e0, R, rho0, np.inf))[:, 5] > 0.95 for R in s43.RS]
    if (rho0, a0) == (3.0, 1e-6):
        Rs = [R for R in s44.RS if R * A_LAT * (1 + 0.07 / e0) < 95]; V = [s44.summary((e0, R, 1.0, 256))[:, 0] > 0.95 for R in Rs]
        for c in s44.BIG:
            if c[0] == e0 and c[2] == 1.0:
                Rs.append(c[1]); V.append(s44.summary(c)[:, 0] > 0.95)
        return Rs, V
    return list(s43.RS), [np.load(s43.wname((e0, R, rho0, a0, 1.0)))[:, 5] > 0.95 for R in s43.RS]


def half_ci(p, nb=200):
    Rs, V = verdicts(p); k = [i for i, R in enumerate(Rs) if R >= 2]; Rs = [Rs[i] for i in k]; V = [V[i] for i in k]; rng = np.random.default_rng(1); n = len(V[0]); m = min(len(v) for v in V)
    bs = [s44.half(Rs, [v[i] for v in V]) for i in (rng.integers(0, m, m) for _ in range(nb))]
    return s44.half(Rs, V), np.nanpercentile(bs, 2.5), np.nanpercentile(bs, 97.5)


def linear(e0, R, rho0, a0, seed, N, stop=0.2, dt=0.5):
    g = s44.grids(N); rng = np.random.default_rng(9000 + seed); Rr = R * A_LAT
    Lk = -(1 - g['K'] ** 2) ** 2; E = np.exp(Lk * dt); Phi = np.where(np.abs(Lk) > 1e-8, (np.exp(Lk * dt) - 1) / np.where(np.abs(Lk) > 1e-8, Lk, 1), dt)
    eps = np.clip(e0 * (1 - g['R'] / Rr), -0.2, None); w = rng.standard_normal((256, 256)); w = np.pad(w, (N - 256) // 2) if N > 256 else w
    iso = np.fft.fftshift(sfft.ifft2(sfft.fft2(np.fft.ifftshift(w)) * (np.abs(g['K'] - 1) < 0.15)).real); iso /= iso.std() * (N / 256)
    u = a0 * np.exp(-g['R'] ** 2 / (2 * rho0 ** 2)) * iso; uk = sfft.fft2(u); n = 0
    while np.abs(u).max() < stop and n < 4000:
        uk = E * uk + Phi * sfft.fft2(eps * u); u = sfft.ifft2(uk).real; n += 1
    return u, n * dt


def measure(u, N, rmax):
    c = N // 2; rr = np.arange(0.25, rmax, 0.5); th = np.arange(256) * 2 * np.pi / 256
    U = map_coordinates(u, [c + np.outer(rr, np.cos(th)) / DX, c + np.outer(rr, np.sin(th)) / DX], order=3)
    P = (np.abs(np.fft.rfft(U, axis=1)) ** 2 * rr[:, None]).sum(0); P[1:-1] *= 2; m = np.arange(len(P)); rho_m = np.sqrt((P * m ** 2).sum() / P.sum())
    i0 = np.unravel_index(np.argmax(np.abs(u)), u.shape); x = np.arange(N); X, Y = np.meshgrid((x - i0[0]) * DX, (x - i0[1]) * DX, indexing='ij'); r = np.hypot(X, Y); ph = np.arctan2(Y, X)
    ux, uy = np.gradient(u, DX); sm = lambda a: gaussian_filter(a, 0.75 * A_LAT / DX); z = sm(ux * ux - uy * uy) + 2j * sm(ux * uy); p = sm(ux * ux + uy * uy)
    al = np.cos(np.angle(z) - 2 * ph); w = np.abs(z) / p; rb = np.arange(1.5, 5.01, 0.5) * A_LAT
    return rho_m, [np.average(al[(r >= a_) & (r < b_)], weights=w[(r >= a_) & (r < b_)]) for a_, b_ in zip(rb[:-1], rb[1:])], P[:41] / P.sum()


def job(p):
    f = CACHE / f'srcrad_e{p[0]:g}_rho{p[1]:g}_a{p[2]:g}.npz'
    if not f.exists():
        h = half_ci(p); N = 512 if p[0] == 0.1 else 256; out = []; C2 = []; PM = []
        for s in SEEDS:
            u, T = linear(p[0], h[0], p[1], p[2], s, N); rm, c2, P = measure(u, N, min(h[0] * 1.5 * A_LAT, 0.47 * N * DX)); out.append((rm, T)); C2.append(c2); PM.append(P)
        np.savez(f, half=h, out=np.array(out), c2=np.array(C2), pm=np.array(PM))
    return p


if __name__ == '__main__':
    if sys.argv[1:] == ['run']:
        with ProcessPoolExecutor(2) as ex:
            for p in ex.map(job, PREP):
                print(p, flush=True)
    if not sys.argv[1:]:
        rc = np.arange(1.75, 4.8, 0.5) * A_LAT; rows = []
        for p in PREP:
            Z = np.load(CACHE / f'srcrad_e{p[0]:g}_rho{p[1]:g}_a{p[2]:g}.npz'); h = Z['half'] * A_LAT; rm = np.sqrt((Z['out'][:, 0] ** 2).mean()); c2 = Z['c2'].mean(0)
            rs = abs(curve_fit(lambda r, q: np.exp(-2 * q ** 2 / r ** 2), rc, c2, p0=[4])[0][0]); xi = 2 / np.sqrt(p[0])
            rows.append([p[0], p[1], p[2]] + [round(float(x), 3) for x in (h[0] / A_LAT, h[1] / A_LAT, h[2] / A_LAT, xi, rm, rs, h[0] / xi ** 2, h[0] / rm ** 2, h[0] / rs ** 2, h[0] / rm, h[0] / rs)])
        head = ['eps0', 'rho0', 'a0', 'R_half/a', 'lo', 'hi', 'xi', 'rho_m', 'rho_s', 'R_half/k xi^2', 'R_half/k rho_m^2', 'R_half/k rho_s^2', 'R_half/rho_m', 'R_half/rho_s']
        with open(DATA / 'source_radius.csv', 'w', newline='') as fh:
            w = csv.writer(fh); w.writerow(head); w.writerows(rows)
        print(' | '.join(head))
        for r in rows:
            print(' | '.join(f'{x:g}' for x in r))
        A = np.array(rows, float); ls = lambda x: np.polyfit(np.log(x), np.log(A[:, 3]), 1)[0]
        print('scatter (std of ln) of R_half / k xi^2, / k rho_m^2, / k rho_s^2, / rho_m, / rho_s:', np.round([np.log(A[:, j]).std(ddof=1) for j in range(9, 14)], 2), '; of R_half itself', round(np.log(A[:, 3]).std(ddof=1), 2))
        for lab, k in (('eps0 varied, same spot', [0, 1, 2, 3]), ('eps0 = 0.2, five spots', [2, 4, 5, 6, 7])):
            B = A[k]; print(lab, ': slope d ln R_half / d ln rho_m =', round(np.polyfit(np.log(B[:, 7]), np.log(B[:, 3]), 1)[0], 2), ', rho_s:', round(np.polyfit(np.log(B[:, 8]), np.log(B[:, 3]), 1)[0], 2), '(Fresnel: 2)')
