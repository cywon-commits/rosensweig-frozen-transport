"""Does the wavenumber chosen by the spreading front set the threshold radius?  (notes 5.48)

With q = |k| - 1 the Swift-Hohenberg damping is (1 - k^2)^2 = 4 q^2 (1 + q + q^2 / 4).  The front of eps - 4 q^2 (1 + beta q)
selects q* = beta eps / 8 (Swift-Hohenberg: beta = 1), so that the phase against the unshifted lattice grows as beta eps R / 8.
Here beta is changed near the ring only.  The amplitude equations (4 q^2) and the paraxial term (rotation invariance) stay.
Planted nuclei as in script 49, max|u| = 0.3: hex (perfect hexagon, w = 2) and iso (isotropic, w = 4); eps0 = 0.2, g2 = 1.
Usage: python 50_wavenumber_selection.py run   (tables and figure: script 51)
"""
from _common import *
import numpy as np, csv, sys, importlib.util
from pathlib import Path
import scipy.fft as sfft
from scipy.optimize import fsolve
from concurrent.futures import ProcessPoolExecutor


def _load(name, f):
    sp = importlib.util.spec_from_file_location(name, Path(__file__).with_name(f)); m = importlib.util.module_from_spec(sp); sp.loader.exec_module(m); return m


s44, s49 = _load('s44', '44_spot_map.py'), _load('s49', '49_seeded_asymmetry.py')
DX, A_LAT, E0 = np.pi / 4, 4 * np.pi / np.sqrt(3), 0.2
BETAS, RS = (-1.0, 0.0, 0.5, 1.0, 2.0), (3.0, 4.0, 5.0, 6.5, 8.0, 10.0, 13.0, 16.0)
NS = dict(hex=12, iso=24)


def damping(K, beta):
    q = K - 1; return 4 * q ** 2 * (1 + q * (1 + (beta - 1) * np.exp(-(q / 0.45) ** 4)) + q ** 2 / 4)


def one(kind, beta, R, seed, dt=0.5):
    N = 512 if R * A_LAT * (1 + 0.07 / E0) > 95 else 256; f4 = np.float32; g = s44.grids(N); Rr = R * A_LAT; Lk = -damping(g['K'][:, :N // 2 + 1], beta)
    E = f4(np.exp(Lk * dt)); Phi = f4(np.where(np.abs(Lk) > 1e-8, (np.exp(Lk * dt) - 1) / np.where(np.abs(Lk) > 1e-8, Lk, 1), dt)); eps = f4(np.clip(E0 * (1 - g['R'] / Rr), -0.2, None))
    u = f4(s49.nucleus('amp', 0.0, 2.0, seed, N) if kind == 'hex' else s49.nucleus('iso', np.inf, 4.0, seed, N)); uk = sfft.rfft2(u)
    for _ in range(int((30 / E0 + 3 * Rr) / dt)):
        uk = E * uk + Phi * sfft.rfft2(eps * u + u * u - u ** 3); u = sfft.irfft2(uk, s=(N, N))
    return s44.order(u.astype(float), g)


name = lambda k, b, R: CACHE / f'wnsel_{k}_b{b:g}_R{R:g}.npy'


def ladder(c):
    for R in RS:
        f = name(*c, R)
        if not f.exists():
            np.save(f, np.array([one(*c, R, s) for s in range(NS[c[0]])]))
        if not (np.load(f)[:, 0] > 0.95).any():
            break
    return c


if __name__ == '__main__':
    if sys.argv[1:] == ['run']:
        with ProcessPoolExecutor(2) as ex:
            for c in ex.map(ladder, [(k, b) for b in (0.0, 1.0, -1.0, 2.0, 0.5) for k in ('hex', 'iso')]):
                print(c, flush=True)
