"""Nuclei with a controlled asymmetry (notes 5.47).  Is the threshold radius the diffraction length k w^2 of the nucleus?

Static disc eps0 (1 - r / R), g2 = 1, no noise.  At t = 0 a nucleus with max|u| = 0.3 (the level at which nucleation is
declared) is planted: a Gaussian envelope of radius w times
  amp  x : hexagon with one wave of weight 1 and two of weight 1 - x      (x = 1: a stripe nucleus)
  rot  x : hexagon with one of the three waves turned by x degrees
  iso  x : hexagon + x * isotropic random field of the same rms            (x = inf: isotropic only)
The lattice orientation and the position of the centre in the unit cell are random.  Verdict as before: order > 0.95 at the end.
Usage: python 49_seeded_asymmetry.py run | width   (tables and figure: script 51)
"""
from _common import *
import numpy as np, csv, sys, importlib.util
from pathlib import Path
import scipy.fft as sfft
from concurrent.futures import ProcessPoolExecutor


def _load(name, f):
    sp = importlib.util.spec_from_file_location(name, Path(__file__).with_name(f)); m = importlib.util.module_from_spec(sp); sp.loader.exec_module(m); return m


s44 = _load('s44', '44_spot_map.py')
DX, A_LAT = np.pi / 4, 4 * np.pi / np.sqrt(3)
WS, RS = (2.0, 4.0, 8.0), (4.0, 6.5, 8.0)
FAM = dict(amp=(0.0, 0.25, 0.5, 0.75, 1.0), rot=(5.0, 10.0, 15.0, 20.0, 30.0), iso=(0.3, 1.0, 2.0, np.inf))
NS = dict(amp=12, rot=12, iso=24)
JOBS = [(k, x, w, R, 0.2) for k, xs in FAM.items() for x in xs for w in WS for R in RS]

# perfect hexagon nuclei (amp 0): threshold radius against the width w and eps0
RW = (3.0, 4.0, 5.0, 6.5, 8.0, 10.0, 13.0, 17.0)
WIDTH = [(w, e0) for w in (1.5, 2.0, 2.5, 3.0, 3.5) for e0 in (0.2, 0.3, 0.1)]


def nucleus(kind, x, w, seed, N):
    g = s44.grids(N); rng = np.random.default_rng(4000 + seed); th = rng.uniform(0, np.pi / 3); c = rng.uniform(-0.5, 0.5, 2) * A_LAT
    xs = np.arange(N) * DX - N * DX / 2; X, Y = np.meshgrid(xs, xs, indexing='ij'); ang = th + np.arange(3) * np.pi / 3 * 2; wt = np.ones(3); j = rng.integers(3)
    if kind == 'amp':
        wt[:] = 1 - x; wt[j] = 1
    if kind == 'rot':
        ang[j] += np.radians(x) * rng.choice([-1, 1])
    h = sum(a * np.cos(np.cos(t) * (X - c[0]) + np.sin(t) * (Y - c[1])) for a, t in zip(wt, ang)); h = h / np.sqrt((wt ** 2).sum() / 2)
    if kind == 'iso':
        f = rng.standard_normal((256, 256)); f = np.pad(f, (N - 256) // 2) if N > 256 else f
        iso = sfft.ifft2(sfft.fft2(f) * (np.abs(g['K'] - 1) < 0.15)).real; iso /= iso[np.hypot(X, Y) < 60].std(); h = iso if np.isinf(x) else h + x * iso
    u = np.exp(-g['R'] ** 2 / (2 * w ** 2)) * h; return 0.3 * u / np.abs(u).max()


def one(kind, x, w, R, e0, seed, N, dt=0.5):
    f4 = np.float32; g = s44.grids(N); Rr = R * A_LAT; Lk = -(1 - g['K'][:, :N // 2 + 1] ** 2) ** 2; E = np.exp(Lk * dt); Phi = np.where(np.abs(Lk) > 1e-8, (np.exp(Lk * dt) - 1) / np.where(np.abs(Lk) > 1e-8, Lk, 1), dt)
    eps = np.clip(e0 * (1 - g['R'] / Rr), -0.2, None); u = nucleus(kind, x, w, seed, N)
    E, Phi, eps, u = f4(E), f4(Phi), f4(eps), f4(u); uk = sfft.rfft2(u)
    for _ in range(int((30 / e0 + 3 * Rr) / dt)):
        uk = E * uk + Phi * sfft.rfft2(eps * u + u * u - u ** 3); u = sfft.irfft2(uk, s=(N, N))
    return s44.order(u.astype(float), g)


def name(j):
    return CACHE / ('seedasym_%s_%g_w%g_R%g_e%g.npy' % j)


def job(j):
    if not name(j).exists():
        N = 512 if j[3] * A_LAT * (1 + 0.07 / j[4]) > 95 else 256; np.save(name(j), np.array([one(*j, s, N) for s in range(NS[j[0]])]))
    return j


NAT = [(0.1, 10.4, 1.0), (0.15, 7.1, 1.0), (0.2, 4.84, 1.0), (0.3, 3.49, 1.0)]            # eps0, R_half of natural nuclei (notes 5.44)


def ruler(u, N, rmax=2.5 * A_LAT):
    """rms radius of u^2 inside 2.5 a about its own centroid; the same ruler for planted and natural nuclei."""
    g = s44.grids(N); xs = np.arange(N) * DX - N * DX / 2; X, Y = np.meshgrid(xs, xs, indexing='ij'); i = np.unravel_index(np.argmax(np.abs(u)), u.shape); c = np.array([xs[i[0]], xs[i[1]]])
    for _ in range(20):
        m = np.hypot(X - c[0], Y - c[1]) < rmax; W = (u * u)[m]; c = np.array([(X[m] * W).sum(), (Y[m] * W).sum()]) / W.sum()
    return float(np.sqrt((((X[m] - c[0]) ** 2 + (Y[m] - c[1]) ** 2) * W).sum() / W.sum()))


def natural(c):
    """Weak isotropic spot of script 44 grown to max|u| = 0.3 in the static disc; its width on the ruler, seeds 0-15."""
    f = CACHE / f'natwidth_e{c[0]:g}.npy'
    if not f.exists():
        N = 256; g = s44.grids(N); dt = 0.5; out = []; Lk = -(1 - g['K'] ** 2) ** 2; E = np.exp(Lk * dt); Phi = np.where(np.abs(Lk) > 1e-8, (np.exp(Lk * dt) - 1) / np.where(np.abs(Lk) > 1e-8, Lk, 1), dt); eps = np.clip(c[0] * (1 - g['R'] / (c[1] * A_LAT)), -0.2, None)
        for s in range(16):
            w = np.random.default_rng(9000 + s).standard_normal((N, N)); iso = np.fft.fftshift(sfft.ifft2(sfft.fft2(np.fft.ifftshift(w)) * (np.abs(g['K'] - 1) < 0.15)).real); u = 1e-6 * np.exp(-g['R'] ** 2 / 18) * iso / iso.std(); uk = sfft.fft2(u)
            while np.abs(u).max() < 0.3:
                uk = E * uk + Phi * sfft.fft2(eps * u + u * u - u ** 3); u = sfft.ifft2(uk).real
            out.append(ruler(u, N))
        np.save(f, np.array(out))
    return c


def ladder(c):
    """R increasing for one (w, eps0); stop once no run is single."""
    for R in RW:
        j = ('amp', 0.0, c[0], R, c[1]); job(j)
        if not (np.load(name(j))[:, 0] > 0.95).any():
            break
    return c


if __name__ == '__main__':
    if sys.argv[1:] in (['run'], ['width']):
        with ProcessPoolExecutor(2) as ex:
            for j in (ex.map(job, JOBS) if sys.argv[1] == 'run' else ex.map(ladder, WIDTH)):
                print(j, flush=True)
