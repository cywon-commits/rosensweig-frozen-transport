"""Colloid transport on real Kibble-Zurek patterns (heights from script 17).

The frozen height field h(r) = u(r) of a ramped Swift-Hohenberg run is turned into the colloid potential of
the soft (induced) pattern with the same formula as frt.harmonics.HPat, but for every Fourier component:
    U(r; H) = - Re sum_k (h_k |k| / 2) e^{-|k| z} (H_z - i H.khat)^2 e^{i k.r},   z = 2 (units 1/k_c).
(H_z - i H.khat)^2 is quadratic in H, so U is a combination of six fixed fields; their gradients are built
once by FFT.  The 30-deg loop around (90 deg, 0) encloses a lens of every grain, whatever its orientation
(each grain has a lens within 30 deg of azimuth 0), so every grain should pump along its own nearest-neighbour
direction.  Non-interacting colloids start in every trap; after NLOOP loops we count how many moved by the
full lattice distance and how many stopped.  Control: a perfect hexagonal pattern of the same amplitude.
Result: every grain pumps (perfect control: 100 %); a few per cent stop at grain boundaries, and the stopped
fraction per grain-boundary crossing (path / xi6) is the same for all ramp rates, so throughput scales with
the domain size, not with the point-defect KZ law.  ~8 min (reuses cache/transport_on_kz.npz unless --rerun).
"""
from _common import *
import numpy as np
import csv
import scipy.fft as sfft
from scipy import ndimage
from frt.transport import small_loop
from frt.model import A_LAT

DX, N, Z = np.pi / 4, 512, 2.0
Lbox = N * DX
a = A_LAT
NLOOP, T, INNER = 12, 300, 30
MUS = (3e-5, 1e-4, 3e-4, 1e-3, 3e-3)


def basis_gradients(u):
    """gradients of the six basis potentials B_j, U = sum_j c_j(H) B_j with
    c = (Hz^2, Hz Hx, Hz Hy, Hx^2, Hx Hy, Hy^2) and (Hz - i H.k)^2 = Hz^2 - 2i Hz(Hx kx + Hy ky) - (Hx kx + Hy ky)^2."""
    hk = sfft.fft2(u) / N ** 2
    k1 = 2 * np.pi * sfft.fftfreq(N, d=DX)
    KX, KY = np.meshgrid(k1, k1, indexing='ij')
    K = np.hypot(KX, KY); Ks = np.where(K > 0, K, 1)
    kx, ky = KX / Ks, KY / Ks
    w = -(hk * K / 2 * np.exp(-K * Z))               # U = Re sum w * (...) e^{ikr}
    forms = [np.ones_like(K), -2j * kx, -2j * ky, -kx * kx, -2 * kx * ky, -ky * ky]
    G = []
    for fo in forms:
        Fk = w * fo * N ** 2
        gx = np.real(sfft.ifft2(1j * KX * Fk)); gy = np.real(sfft.ifft2(1j * KY * Fk))
        G.append((gx.astype(np.float32), gy.astype(np.float32)))
    Bmax = [np.max(np.abs(np.real(sfft.ifft2(w * fo * N ** 2)))) for fo in forms]
    return G, Bmax


def coef(H):
    hx, hy, hz = H
    return np.array([hz * hz, hz * hx, hz * hy, hx * hx, hx * hy, hy * hy])


def run(u, label):
    G, Bmax = basis_gradients(u)
    L = small_loop(np.pi / 2, 0.0, np.radians(30), T=T, sense=-1)
    amp = max(Bmax)
    # start: a dense random set relaxed into the traps, deduplicated
    rng = np.random.default_rng(1)
    P = rng.random((int(1.5 * Lbox ** 2 / (np.sqrt(3) / 2 * a * a)), 2)) * Lbox

    def grad_at(P, gx, gy):
        idx = (P / DX).T
        return np.stack([ndimage.map_coordinates(gx, idx, order=1, mode='grid-wrap'),
                         ndimage.map_coordinates(gy, idx, order=1, mode='grid-wrap')], 1)

    c = coef(L[0]); gx = sum(ci * g[0] for ci, g in zip(c, G)); gy = sum(ci * g[1] for ci, g in zip(c, G))
    for _ in range(400):
        P = (P - 0.3 * grad_at(P, gx, gy) / amp) % Lbox
    key = np.round(P / (0.3 * a)).astype(int)
    _, first = np.unique(key[:, 0] * 100000 + key[:, 1], return_index=True)
    P = P[np.sort(first)]
    P0 = P.copy(); disp = np.zeros_like(P)
    for lp in range(NLOOP):
        for H in L:
            c = coef(H); gx = sum(ci * g[0] for ci, g in zip(c, G)); gy = sum(ci * g[1] for ci, g in zip(c, G))
            for _ in range(INNER):
                s = 0.25 * grad_at(P, gx, gy) / amp
                s = np.clip(s, -0.05 * a, 0.05 * a)
                P = (P - s) % Lbox; disp -= s
    d = np.hypot(disp[:, 0], disp[:, 1]) / (NLOOP * a)
    full = float(np.mean(d > 0.8)); stuck = float(np.mean(d < 0.2))
    print(f'{label}: {len(P)} colloids, moved the full {NLOOP} steps: {full:.3f}, stopped (<0.2 of it): {stuck:.3f}', flush=True)
    return P0, disp, d, full, stuck


if __name__ == '__main__':
    import sys
    g2 = 1.0
    rows = []
    if (CACHE / 'transport_on_kz.npz').exists() and '--rerun' not in sys.argv:
        Z_ = np.load(CACHE / 'transport_on_kz.npz')
        out = {}
        for k in Z_.files:
            arr = Z_[k]; P0, disp = arr[:, :2], arr[:, 2:]
            d = np.hypot(disp[:, 0], disp[:, 1]) / (NLOOP * a)
            out[k if k == 'perfect' else float(k)] = (P0, disp, d, float(np.mean(d > 0.8)), float(np.mean(d < 0.2)))
    else:
        out = None
    # control: perfect hexagons with the amplitude of the slowest ramp's pattern
    ref = np.load(CACHE / f'sh_g{g2}_mu{MUS[0]:g}_s0.npz')['u']
    x = (np.arange(N) * DX)
    X, Y = np.meshgrid(x, x, indexing='ij')
    # lattice commensurate with the box: choose the integer wave numbers closest to |k| = 1
    m = round(Lbox / (2 * np.pi))
    Gs = [np.array([m, 0]) * 2 * np.pi / Lbox, np.array([-m / 2, m * np.sqrt(3) / 2]) * 2 * np.pi / Lbox]
    Gs[1] = np.round(Gs[1] * Lbox / (2 * np.pi)) * 2 * np.pi / Lbox
    Gs.append(-Gs[0] - Gs[1])
    hexu = sum(np.cos(g[0] * X + g[1] * Y) for g in Gs)
    hexu = hexu / np.abs(hexu).max() * np.abs(ref).max()
    if out is None:
        out = {}
        out['perfect'] = run(hexu.astype(np.float32), 'perfect hexagons')
        for mu in MUS:
            u = np.load(CACHE / f'sh_g{g2}_mu{mu:g}_s0.npz')['u']
            out[mu] = run(u, f'g2={g2} mu={mu:g}')
    rows.append(['perfect', '', out['perfect'][3], out['perfect'][4], '', '', ''])
    import csv as _csv
    xi = {}
    for r in _csv.DictReader(open(DATA / 'sh_kz_orientation_length.csv')):
        if float(r['g2']) == g2 and int(r['seed']) == 0:
            xi[float(r['mu'])] = float(r['xi6'])
    for mu in MUS:
        xs = xi.get(mu, np.nan)
        per = out[mu][4] / (NLOOP * a / xs) if xs == xs else np.nan
        rows.append([g2, mu, out[mu][3], out[mu][4], xs, NLOOP * a / xs if xs == xs else '', per])
        print(rows[-1], flush=True)
    with open(DATA / 'transport_on_kz.csv', 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['g2', 'mu', 'fraction_moved_full_distance', 'fraction_stopped', 'xi6_seed0', 'path_over_xi6',
                    'stopped_per_crossing'])
        w.writerows(rows)
    np.savez_compressed(CACHE / 'transport_on_kz.npz', **{f'{k}': np.concatenate([v[0], v[1]], 1) for k, v in out.items()})

    from frt import sh
    fig, ax = plt.subplots(1, 2, figsize=(6.4, 2.9), gridspec_kw=dict(width_ratios=[1, 1.05]))
    a_ = ax[0]
    mus_ok = [m_ for m_ in MUS if m_ <= 1e-3]
    a_.plot(mus_ok, [out[m_][4] for m_ in mus_ok], 'o-', ms=3.5, color='#C0392B', label='stopped (<0.2 of the path)')
    a_.plot(mus_ok, [1 - out[m_][3] for m_ in mus_ok], 's-', ms=3.5, color='#1f5fa8', label='not the full path')
    ref = out[mus_ok[0]][4] * xi[mus_ok[0]] / np.array([xi[m_] for m_ in mus_ok])
    a_.plot(mus_ok, ref, color='#6B6B6B', lw=0.8, ls='--', label=r'$\propto 1/\xi_6$')
    a_.set_xscale('log'); a_.set_yscale('log'); a_.set_ylim(0.02, 0.5)
    a_.set_xlabel(r'ramp rate $\mu$'); a_.set_ylabel(f'fraction after {NLOOP} loops')
    a_.set_title('30° loop on KZ patterns ($g_2=1$)', fontsize=8); a_.legend(fontsize=6, frameon=False, loc='upper left')
    a_ = ax[1]
    mu = 1e-4
    u = np.load(CACHE / f'sh_g{g2}_mu{mu:g}_s0.npz')['u']
    P0, disp, d = out[mu][0], out[mu][1], out[mu][2]
    n = 200; W = n * DX
    a_.imshow(u[:n, :n].T, cmap='gray', origin='lower', extent=[0, W, 0, W], alpha=0.55)
    m = (P0[:, 0] < W) & (P0[:, 1] < W)
    sc = a_.scatter(P0[m, 0], P0[m, 1], c=np.clip(d[m], 0, 1.05), s=5, cmap='plasma', vmin=0, vmax=1.05, lw=0)
    Pk = sh.peaks(u, DX); z = sh.coordination(Pk, Lbox)
    q = (Pk[:, 0] < W) & (Pk[:, 1] < W) & (z != 6)
    a_.plot(Pk[q, 0], Pk[q, 1], 'o', ms=3.4, mfc='none', mew=0.7, color='#00a087', label='5/7 cones')
    a_.set_xlim(0, W); a_.set_ylim(0, W); a_.set_aspect('equal'); a_.set_xlabel('x'); a_.set_ylabel('y')
    a_.set_title(r'start points by path fraction, $\mu=10^{-4}$', fontsize=8)
    a_.legend(fontsize=6, frameon=True, framealpha=0.85, loc='upper right')
    cb = fig.colorbar(sc, ax=a_, fraction=0.046, pad=0.03); cb.set_label('displacement / full path', fontsize=7); cb.ax.tick_params(labelsize=6.5)
    fig.tight_layout()
    for k, a_ in enumerate(ax):
        a_.text(-0.25, 1.06, 'ab'[k], transform=a_.transAxes, fontweight='bold', fontsize=10)
    fig.savefig(FIG / 'fig16_transport_on_kz.png', dpi=400)
    plt.close(fig)
