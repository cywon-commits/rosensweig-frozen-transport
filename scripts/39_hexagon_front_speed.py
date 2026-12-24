"""Speed of a planar hexagon front invading the flat state in Swift-Hohenberg at uniform eps, against the
amplitude-equation result, and the threshold speed of the unseeded ramp front that follows from it.

Amplitude equations (u = sum_j A_j exp(i k_j x) + c.c.):  dA_1/dt = eps A_1 + 4 (k_1 . grad)^2 A_1 + 2 g2 A_2* A_3* - 3 (|A_1|^2 + 2 |A_2|^2 + 2 |A_3|^2) A_1.
With equal amplitudes the diffusion constants average to 2 for every front direction (sum_j cos^2 = 3/2), so
    dA/dt = eps A + 2 A'' + 2 g2 A^2 - 15 A^3 ,
whose pushed front has the exact speed  v = ( -g2 + 3 sqrt(g2^2 + 15 eps) ) / sqrt(15)  for eps < 8 g2^2 / 15
(v = 0 at the Maxwell point eps = -8 g2^2 / 135, v = 2 g2 / sqrt(15) at eps = 0).

Numerics: the scheme of script 32 (ETD1, dt = 0.5, dx ~ pi/4) on a strip, a slab of hexagons with two fronts, no noise.
Orientation 'k': front normal along a wavevector; 'a': front normal along a lattice vector (perpendicular to a wavevector).
Usage: python 39_hexagon_front_speed.py run | (no argument: analysis and figure)
"""
from _common import *
import numpy as np, csv, sys
import scipy.fft as sfft
from scipy.ndimage import uniform_filter1d

A_LAT = 4 * np.pi / np.sqrt(3)
EPS = (-0.05, -0.04, -0.03, -0.02, -0.01, 0.0, 0.01, 0.02, 0.04, 0.06, 0.08, 0.1, 0.125, 0.15, 0.2, 0.3)
G2S = {1.0: EPS, 0.5: (-0.0075, 0.0, 0.0125, 0.025), 0.75: (-0.017, 0.0, 0.028, 0.056), 1.5: (-0.0675, 0.0, 0.1125, 0.225)}


def v_amplitude(eps, g2):
    return (-g2 + 3 * np.sqrt(np.maximum(g2 ** 2 + 15 * eps, 0))) / np.sqrt(15)


def front(eps, g2, orient, dt=0.5, tmax=600.0, half_width=60.0):
    """returns times, front positions (right front, relative to the slab centre)"""
    if orient == 'k':
        Lx, Ly = 72 * 4 * np.pi, 4 * A_LAT; G = np.array([[1, 0], [-0.5, np.sqrt(3) / 2], [-0.5, -np.sqrt(3) / 2]])
    else:
        Lx, Ly = 120 * A_LAT, 2 * 4 * np.pi; G = np.array([[0, 1], [np.sqrt(3) / 2, -0.5], [-np.sqrt(3) / 2, -0.5]])
    Nx = 2 * int(round(Lx / (np.pi / 4) / 2)); Ny = 2 * int(round(Ly / (np.pi / 4) / 2)); dx = Lx / Nx
    x = np.arange(Nx) * dx - Lx / 2; y = np.arange(Ny) * Ly / Ny; X, Y = np.meshgrid(x, y, indexing='ij')
    kx = 2 * np.pi * sfft.fftfreq(Nx, d=dx); ky = 2 * np.pi * sfft.rfftfreq(Ny, d=Ly / Ny); K2 = kx[:, None] ** 2 + ky[None] ** 2
    Lk = -(1 - K2) ** 2; E = np.exp(Lk * dt); Phi = np.where(np.abs(Lk) > 1e-8, (E - 1) / np.where(np.abs(Lk) > 1e-8, Lk, 1), dt)
    A = (g2 + np.sqrt(g2 ** 2 + 15 * max(eps, -g2 ** 2 / 16))) / 15
    u = 2 * A * sum(np.cos(g[0] * X + g[1] * Y) for g in G) * 0.5 * (1 - np.tanh((np.abs(X) - half_width) / 8)); uk = sfft.rfft2(u)
    tstop = min(tmax, 22.0 / eps) if eps > 0 else tmax                # before round-off noise has grown in the unstable flat state
    w = int(round(2 * A_LAT / dx)); T, P = [], []
    for n in range(int(tstop / dt) + 1):
        if n % 20 == 0:
            env = uniform_filter1d(np.sqrt((u ** 2).mean(1)), w, mode='wrap'); ref = env[np.abs(x) < 20].mean()
            if ref < 0.05:                                             # the slab has melted
                break
            i = np.where((x > 0) & (env > 0.5 * ref))[0]
            if len(i) == 0 or x[i.max()] > Lx / 2 - 40:
                break
            j = i.max(); xf = x[j] + dx * (env[j] - 0.5 * ref) / max(env[j] - env[j + 1], 1e-12)
            T.append(n * dt); P.append(xf)
        uk = E * uk + Phi * sfft.rfft2(eps * u + g2 * u * u - u ** 3); u = sfft.irfft2(uk, s=(Nx, Ny))
    return np.array(T), np.array(P)


def speed(T, P):
    if len(T) < 8:
        return np.nan
    h = len(T) // 2
    return float(np.polyfit(T[h:], P[h:], 1)[0])


if __name__ == '__main__':
    if sys.argv[1:] == ['run']:
        rows = []
        for g2, es in G2S.items():
            for orient in 'ka':
                for eps in es:
                    T, P = front(eps, g2, orient); v = speed(T, P)
                    rows.append([g2, orient, eps, round(v, 4), round(float(v_amplitude(eps, g2)), 4), round(float(T[-1]) if len(T) else 0, 1), round(float(P[-1] - P[0]) if len(T) else 0, 1)])
                    print(*rows[-1], flush=True)
        T, P = front(0.0, 1.0, 'k', dt=0.1); rows.append([1.0, 'k_dt0.1', 0.0, round(speed(T, P), 4), round(float(v_amplitude(0.0, 1.0)), 4), float(T[-1]), round(float(P[-1] - P[0]), 1)]); print(*rows[-1])
        with open(DATA / 'hexagon_front_speed.csv', 'w', newline='') as fh:
            w = csv.writer(fh); w.writerow(['g2', 'orientation', 'eps', 'front_speed', 'amplitude_equation', 'time_followed', 'distance_travelled']); w.writerows(rows)
