"""The proposed operating point on real Kibble-Zurek patterns: interacting colloids, 30-deg loop.

Potential: the KZ height fields of script 17 (g2 = 1, seed 0) through the six-basis construction of
script 18, scaled so the traps are O(1) like the model pattern.  Colloids fill 75 % of the traps; periodic box,
so the strip feeds itself.  Interactions as script 14 (soft core k = 4, sigma = 0.6a, induced dipoles within 3a,
U0dd = 1, inner 35, step 0.2).  Cases: non-interacting, soft core only (Lambda = 0), Lambda = 0.1, 0.15; patterns:
perfect hexagons, mu = 3e-5, mu = 1e-3.  Measure the fraction of colloids that moved less than a/2 in a loop
(stalled) over 30 loops.  Hot loop in C (src/c/gridclog.c).  ~45 min on two cores.
"""
from _common import *
import numpy as np
import csv, struct, subprocess, sys, importlib.util
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from frt.transport import small_loop
from frt.model import A_LAT, coeffs

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('s18', Path(__file__).with_name('18_transport_on_kz.py'))
s18 = importlib.util.module_from_spec(spec); spec.loader.exec_module(s18)
EXE = CACHE / 'gridclog'
subprocess.run(['gcc', '-O3', '-march=native', '-w', '-o', str(EXE), str(ROOT / 'src/c/gridclog.c'), '-lm'], check=True)

a = A_LAT
DX, N = s18.DX, s18.N
Lbox = N * DX
NLOOP, T, INNER, F = 30, 300, 35, 0.75
L = small_loop(np.pi / 2, 0.0, np.radians(30), T=T, sense=-1)
SC = np.array([np.abs(coeffs(H, 1.0)).max() for H in L]) + 1e-12   # clog.c's step scale
INTER = {'none': (0.0, 0.0), 'core': (4.0, 0.0), 'L0.1': (4.0, 0.1), 'L0.15': (4.0, 0.15)}
PATS = ['perfect', 3e-5, 1e-3]


def field(pat):
    if pat == 'perfect':
        x = np.arange(N) * DX
        X, Y = np.meshgrid(x, x, indexing='ij')
        m = round(Lbox / (2 * np.pi))
        G0 = np.array([m, 0]) * 2 * np.pi / Lbox
        G1 = np.round(np.array([-m / 2, m * np.sqrt(3) / 2])) * 2 * np.pi / Lbox
        Gs = [G0, G1, -G0 - G1]
        ref = np.load(CACHE / 'sh_g1.0_mu3e-05_s0.npz')['u']
        u = sum(np.cos(g[0] * X + g[1] * Y) for g in Gs)
        return (u / np.abs(u).max() * np.abs(ref).max()).astype(np.float32)
    return np.load(CACHE / f'sh_g1.0_mu{pat:g}_s0.npz')['u']


def traps(Gr, amp, seed=1):
    rng = np.random.default_rng(seed)
    P = rng.random((int(5 * Lbox ** 2 / (np.sqrt(3) / 2 * a * a)), 2)) * Lbox   # 5 per trap: 1 - e^-5 of the traps get one
    from scipy import ndimage
    c = s18.coef(L[0]); gx = sum(ci * g[0] for ci, g in zip(c, Gr)); gy = sum(ci * g[1] for ci, g in zip(c, Gr))
    for _ in range(400):
        idx = (P / DX).T
        g = np.stack([ndimage.map_coordinates(gx, idx, order=1, mode='grid-wrap'),
                      ndimage.map_coordinates(gy, idx, order=1, mode='grid-wrap')], 1)
        P = (P - 0.3 * g / amp) % Lbox
    key = np.round(P / (0.3 * a)).astype(int)
    _, first = np.unique(key[:, 0] * 100000 + key[:, 1], return_index=True)
    return P[np.sort(first)]


def fname(pat, inter):
    return CACHE / f'kzop_{pat}_{inter}.bin'


def run(job):
    pat, inter = job
    u = field(pat)
    Gr, Bmax = s18.basis_gradients(u)
    amp = max(Bmax) / 3.0          # B/max|B| carries 1/3 per harmonic; x3 matches the model's U = -sum Re c e^{-iGr}
    P = traps(Gr, amp)
    P = P[np.random.default_rng(7).random(len(P)) < F]
    k, lam = INTER[inter]
    fin = fname(pat, inter).with_suffix('.in')
    with open(fin, 'wb') as fh:
        fh.write(struct.pack('<5i', N, T, INNER, NLOOP, len(P)))
        fh.write(struct.pack('<9d', DX, 0.2, k, 0.6 * a if k > 0 else 0.0, 0.05 * a, lam, 1.0, 3 * a, a))
        for gx, gy in Gr:
            fh.write((gx / amp).astype('<f4').tobytes()); fh.write((gy / amp).astype('<f4').tobytes())
        fh.write(np.column_stack([np.asarray(L), SC]).astype('<f8').tobytes()); fh.write(np.asarray(P, '<f8').tobytes())
    subprocess.run([str(EXE), str(fin), str(fname(pat, inter))], check=True)
    return len(P)


def read(path, npart):
    raw = np.fromfile(path, '<f8').reshape(-1, 2, npart, 2)
    return raw[:, 0], raw[:, 1]


if __name__ == '__main__':
    jobs = [(p, i) for p in PATS for i in INTER]
    todo = [j for j in jobs if '--rerun' in sys.argv or not fname(*j).exists()]
    with ThreadPoolExecutor(max_workers=2) as ex:
        list(ex.map(run, todo))
    import csv as _csv
    xi6 = {float(r['mu']): float(r['xi6']) for r in _csv.DictReader(open(DATA / 'sh_kz_orientation_length.csv'))
           if float(r['g2']) == 1.0 and int(r['seed']) == 0}
    rows, curves, perm = [], {}, {}
    for pat, inter in jobs:
        raw = np.fromfile(fname(pat, inter), '<f8')
        npart = raw.size // (4 * NLOOP)
        Pw, Dd = read(fname(pat, inter), npart)
        step = np.diff(np.concatenate([np.zeros((1, npart, 2)), Dd]), axis=0)
        moved = np.hypot(step[..., 0], step[..., 1]) / a
        stl = moved < 0.5
        stalled = stl.mean(1)
        curves[(pat, inter)] = stalled
        net = np.hypot(Dd[-1, :, 0], Dd[-1, :, 1]) / (NLOOP * a)
        perm[(pat, inter)] = float(stl[-10:].all(0).mean())
        hz = ''
        if inter == 'none' and pat != 'perfect':
            # hazard per grain-boundary crossing: -d ln(1 - S)/d(loop) * xi6 / (step per loop)
            k = np.arange(5, NLOOP)
            slope = np.polyfit(k + 1, -np.log(1 - stalled[k]), 1)[0]
            hz = round(float(slope * xi6[pat] / a), 3)
        rows.append([pat, inter, npart, round(float(stalled[:5].mean()), 4), round(float(stalled[-5:].mean()), 4),
                     round(perm[(pat, inter)], 4), round(float(stl.any(0).mean()), 3), round(float(net.mean()), 3),
                     round(float((net > 0.8).mean()), 3), hz])
        print(rows[-1], flush=True)
    with open(DATA / 'kz_operating_point.csv', 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['pattern', 'interactions', 'n_colloids', 'stalled_fraction_loops_1_5', 'stalled_fraction_last5_loops',
                    'stalled_in_all_last10_loops', 'ever_stalled', 'mean_net_displacement_over_ideal',
                    'fraction_net_over_0.8_ideal', 'hazard_per_grain_boundary_crossing_noninteracting'])
        w.writerows(rows)

    fig, ax = plt.subplots(1, 4, figsize=(7.4, 2.4), gridspec_kw=dict(width_ratios=[1, 1, 1, 0.95]))
    cols = {'none': '#6B6B6B', 'core': '#1f5fa8', 'L0.1': '#00a087', 'L0.15': '#E08A1E'}
    labs = {'none': 'non-interacting', 'core': r'soft core, $\Lambda=0$', 'L0.1': r'$\Lambda=0.1$', 'L0.15': r'$\Lambda=0.15$'}
    ttl = {'perfect': 'perfect hexagons', 3e-5: r'KZ, $\mu=3\times10^{-5}$', 1e-3: r'KZ, $\mu=10^{-3}$'}
    for a_, pat in zip(ax[:3], PATS):
        for inter in INTER:
            a_.plot(np.arange(1, NLOOP + 1), curves[(pat, inter)], color=cols[inter], lw=1.0, label=labs[inter])
        a_.set_title(ttl[pat], fontsize=8); a_.set_xlabel('field loops'); a_.set_ylim(0, 0.5)
    for a_ in ax[1:3]:
        a_.set_yticklabels([])
    ax[0].set_ylabel('stalled this loop')
    ax[0].text(15, 0.03, 'all four cases: 0', ha='center', fontsize=6.5, color='#6B6B6B')
    ax[0].legend(fontsize=5.8, frameon=False, loc='upper left')
    xs = np.arange(2)
    for j, inter in enumerate(INTER):
        v = [perm[(p_, inter)] for p_ in PATS[1:]]
        ax[3].bar(xs + (j - 1.5) * 0.2, v, 0.19, color=cols[inter])
        for x_, vv in zip(xs + (j - 1.5) * 0.2, v):
            if vv < 0.005:
                ax[3].text(x_, 0.008, '0', ha='center', fontsize=6, color=cols[inter])
    ax[3].set_xticks(xs); ax[3].set_xticklabels([r'$3\times10^{-5}$', r'$10^{-3}$']); ax[3].set_xlabel(r'ramp rate $\mu$')
    ax[3].set_ylabel('stalled, all of last 10 loops'); ax[3].set_title('permanently stuck', fontsize=8); ax[3].set_ylim(0, 0.4)
    fig.tight_layout()
    for k, a_ in enumerate(ax):
        a_.text(-0.3 if k in (0, 3) else -0.08, 1.06, 'abcd'[k], transform=a_.transAxes, fontweight='bold', fontsize=10)
    fig.savefig(FIG / 'fig20_kz_operating_point.png', dpi=400)
    plt.close(fig)
