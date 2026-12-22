"""Why the sink opens between 30 and 35 deg (5.23): the zero of the one wave that survives at the core.

At a dislocation core the waves with n_i = G_i . b / 2 pi != 0 vanish; only G_k with G_k . b = 0 survives.  A single
wave has its own control-space singularity, the zero of c_k = (Hz + i H.G_k)^2, at H in-plane and perpendicular to
G_k, i.e. on the equator at gamma_k +- 90 deg = 30 deg + 60 k: midway between lenses.  Prediction: a loop around the
lens at gamma = 0 opens the sink of b when it encloses the zero of that b's surviving wave:
    b = a1      -> n = (1, 0, -1), G2 survives, zero at gamma = +30 deg
    b = a1 - a2 -> n = (1, -1, 0), G3 survives, zero at gamma = -30 deg
(both are sinks for the transported vector of this loop).

(A) the zeros and the winding of arg c_k along the loops (analytic check);
(B) arrivals without interactions (coincident pairs after 5 loops: stacked at the core vs merged into a row) for
    both b, core widths xi = 0.75, 1.5, 3 and loop radii 24-40 deg around gamma = 0;
(C) off-centre loops (centre gamma0 = +-10 deg, radius 25 deg): each encloses the lens and only one zero, so it
    should open one sink and leave the other.
(D) what the result turned out to depend on: the position of the core along its Burgers vector, rc = x b
    (x = 0 ... 7/8), for b = a1 and loop radii 6-40 deg, and the mirror check (b = a1 - a2 at x should equal b = a1
    at 1/2 - x: the mirror x -> -x maps the loop to itself and b = a1 to b = a1 - a2, with the core reflected).
Results of (B, C) are kept in data/sink_zero_arrivals.csv and of (D) in data/sink_core_position.csv; pass --rerun to
recompute.  ~25 min for (B, C) and ~30 min for (D) on two cores.
"""
from _common import *
import numpy as np
import csv, sys, warnings
from concurrent.futures import ProcessPoolExecutor
from scipy.spatial import cKDTree
from frt.model import A1, A2, A_LAT, G, GAM, coeffs, Pattern
from frt.transport import small_loop, populate

warnings.filterwarnings('ignore')
a = A_LAT
BS = {'a1': A1, 'a1-a2': A1 - A2}
XIS = (0.75, 1.5, 3.0)
RADII = (24, 26, 28, 30, 32, 34, 36, 40)
T = 600


def loop(rho, g0=0.0):
    return small_loop(np.pi / 2, np.radians(g0), np.radians(rho), T=T, sense=-1)


def winding(L, k):
    w = np.unwrap(np.angle(coeffs(L, 1.0)[:, k]))
    return (w[-1] - w[0] + np.angle(np.exp(1j * (np.angle(coeffs(L[:1], 1.0)[0, k]) - w[-1])))) / (2 * np.pi)


def loop_run(P, L, disl, inner=25, eta=0.3):
    for H in L:
        c = coeffs(H, 1.0); sc = np.abs(c).max()
        for _ in range(inner):
            P = P - eta * disl.grad(P, c) / sc
    return P


def arrivals(job):
    bname, xi, rho, g0 = job[:4]
    x = job[4] if len(job) > 4 else 0.0
    rc = x * BS[bname]
    disl = Pattern(b=BS[bname].copy(), rc=tuple(rc), xi=xi)
    L = loop(rho, g0)
    P = populate(disl, coeffs(L[0], 1.0), 8 * a, a / 5)
    pairs, core = [], []
    for _ in range(5):
        P = loop_run(P, L, disl)
        pr = cKDTree(P).query_pairs(0.1 * a, output_type='ndarray')
        mid = P[pr[:, 0]] if len(pr) else np.zeros((0, 2))
        pairs.append(len(pr)); core.append(int(np.sum(np.hypot(mid[:, 0] - rc[0], mid[:, 1] - rc[1]) < 1.2 * a)))
    if pairs[-1] == 0:
        mode = 'none'
    elif core[-1] >= 10:
        mode = 'stacked'
    elif pairs == [1, 2, 3, 4, 5]:
        mode = 'merged'
    else:
        mode = 'mixed'
    return job, pairs, core, mode


if __name__ == '__main__':
    # (A) zeros and winding
    print('wave directions (deg):', np.degrees(GAM))
    for g in (30, -30, 90):
        H = np.array([np.cos(np.radians(g)), np.sin(np.radians(g)), 0.0])
        print(f'|c_i| at equator gamma={g}:', np.round(np.abs(coeffs(H, 1.0)), 4))
    for name, b in BS.items():
        print(name, 'n =', np.round(G @ b / (2 * np.pi)).astype(int))
    rowsA = []
    for rho, g0 in [(r, 0) for r in RADII] + [(25, 10), (25, -10), (25, 0)]:
        L = loop(rho, g0)
        wk = [int(round(winding(L, k))) for k in range(3)]
        rowsA.append([rho, g0] + wk)
    with open(DATA / 'sink_zero_winding.csv', 'w', newline='') as fh:
        w = csv.writer(fh); w.writerow(['loop_radius_deg', 'centre_gamma_deg', 'winding_c1', 'winding_c2', 'winding_c3'])
        w.writerows(rowsA)
    for r in rowsA:
        print('winding', r, flush=True)

    fB = DATA / 'sink_zero_arrivals.csv'
    if fB.exists() and '--rerun' not in sys.argv:
        res = []
        for r in list(csv.reader(open(fB)))[1:]:
            res.append(((r[0], float(r[1]), int(r[2]), int(r[3])), [int(v) for v in r[5:10]], [int(v) for v in r[10:15]], r[4]))
    else:
        jobs = [(b, xi, rho, 0) for b in BS for xi in XIS for rho in RADII] + \
               [(b, 1.5, 25, g0) for b in BS for g0 in (10, -10, 0)]
        with ProcessPoolExecutor(max_workers=2) as ex:
            res = list(ex.map(arrivals, jobs))
        with open(fB, 'w', newline='') as fh:
            w = csv.writer(fh)
            w.writerow(['burgers', 'core_xi', 'loop_radius_deg', 'centre_gamma_deg', 'arrival_mode']
                       + [f'pairs_loop{k}' for k in range(1, 6)] + [f'pairs_near_core_loop{k}' for k in range(1, 6)])
            for (b, xi, rho, g0), pairs, core, mode in res:
                w.writerow([b, xi, rho, g0, mode] + pairs + core)
    for r_ in res:
        print('B/C', r_, flush=True)

    XS = tuple(np.arange(8) / 8)
    RD = (6, 12, 20, 25, 30, 35, 40)
    fD = DATA / 'sink_core_position.csv'
    if fD.exists() and '--rerun' not in sys.argv:
        resD = [((r[0], 1.5, int(r[2]), 0, float(r[1])), None, None, r[3]) for r in list(csv.reader(open(fD)))[1:]]
    else:
        jobsD = [('a1', 1.5, rho, 0, x) for rho in RD for x in XS] + [('a1-a2', 1.5, 30, 0, x) for x in XS]
        with ProcessPoolExecutor(max_workers=2) as ex:
            resD = list(ex.map(arrivals, jobsD))
        with open(fD, 'w', newline='') as fh:
            w = csv.writer(fh)
            w.writerow(['burgers', 'core_position_x_along_b', 'loop_radius_deg', 'arrival_mode', 'pairs_loop1_to_5'])
            for job, pairs, core, mode in resD:
                w.writerow([job[0], job[4], job[2], mode, pairs])
    modeD = {(j[0], j[2], round(j[4], 3)): m for j, _, _, m in resD}
    for rho in RD:
        print('D a1 rho', rho, ''.join('S' if modeD[('a1', rho, round(x, 3))] == 'stacked' else
                                    ('M' if modeD[('a1', rho, round(x, 3))] == 'merged' else '?') for x in XS), flush=True)
    print('mirror check a1-a2(x) vs a1(1/2 - x) at 30 deg:',
          [(x, modeD[('a1-a2', 30, round(x, 3))], modeD[('a1', 30, round((0.5 - x) % 1, 3))]) for x in XS], flush=True)

    # figure: (a) control sphere near the equator; (b) mode map: core position x radius (b = a1);
    # (c) mode map: core width x radius (x = 0, b = a1), off-centre loops noted
    fig, ax = plt.subplots(1, 3, figsize=(7.4, 2.7), gridspec_kw=dict(width_ratios=[1.2, 1.1, 1]))
    for g in (-60, 0, 60):
        ax[0].plot(g, 0, 'D', ms=5, color='#333333')
    ax[0].text(0, -7, 'lens', ha='center', fontsize=6)
    ax[0].plot(30, 0, 'o', ms=6, mfc='white', mec='#C0392B', mew=1.3); ax[0].text(30, -8, r'$c_2=0$', ha='center', fontsize=6, color='#C0392B')
    ax[0].plot(-30, 0, 'o', ms=6, mfc='white', mec='#1f5fa8', mew=1.3); ax[0].text(-30, -8, r'$c_3=0$', ha='center', fontsize=6, color='#1f5fa8')
    for rho, g0, ls, col in ((25, 0, ':', '#6B6B6B'), (35, 0, '-', '#333333'), (25, 10, '--', '#C0392B'), (25, -10, '--', '#1f5fa8')):
        L = loop(rho, g0)
        gam = np.degrees(np.arctan2(L[:, 1], L[:, 0])); lat = np.degrees(np.arcsin(np.clip(L[:, 2], -1, 1)))
        ax[0].plot(gam, lat, ls, color=col, lw=0.9, label=f'ρ={rho}°, centre {g0:+d}°')
    ax[0].set_xlim(-70, 70); ax[0].set_ylim(-45, 60); ax[0].set_aspect('equal')
    ax[0].set_xlabel('field azimuth γ (deg)'); ax[0].set_ylabel('field elevation (deg)')
    ax[0].legend(fontsize=5.3, frameon=False, loc='upper center', ncol=2, columnspacing=0.8, handlelength=1.6)
    colm = {'stacked': '#6B6B6B', 'mixed': '#E08A1E', 'merged': '#00a087', 'none': '#FFFFFF'}
    for rho in RD:
        for x in XS:
            ax[1].scatter(rho, x, s=34, marker='s', color=colm[modeD[('a1', rho, round(x, 3))]], edgecolor='#333333', lw=0.4)
    ax[1].set_xlabel('loop radius (deg)'); ax[1].set_ylabel(r'core position $x$ ($r_c=x\,\mathbf{b}$)')
    ax[1].set_yticks([0, 0.25, 0.5, 0.75]); ax[1].set_ylim(-0.08, 0.95)
    ax[1].set_title(r'$\mathbf{b}=\mathbf{a}_1$, $\xi=1.5$', fontsize=8)
    for (b, xi, rho, g0), pairs, core, mode in res:
        if b == 'a1' and g0 == 0 and rho in RADII:
            ax[2].scatter(rho, XIS.index(xi), s=34, marker='s', color=colm[mode], edgecolor='#333333', lw=0.4)
    ax[2].axvline(30, ymin=0.42, color='#C0392B', lw=0.7, ls='--')
    ax[2].set_yticks(range(3)); ax[2].set_yticklabels([f'ξ={x}' for x in XIS])
    ax[2].set_xlabel('loop radius (deg)'); ax[2].set_title(r'$\mathbf{b}=\mathbf{a}_1$, $x=0$: core width', fontsize=8)
    off = {g0: mode for (b, xi, rho, g0), pairs, core, mode in res if b == 'a1' and rho == 25 and xi == 1.5}
    ax[2].text(23.5, 2.45, f"ρ=25°, off-centre ±10°: {off[10]}, {off[-10]}", fontsize=5.5)
    for lab, c_ in (('stacked at the core', '#6B6B6B'), ('mixed', '#E08A1E'), ('merged into a row', '#00a087')):
        ax[2].scatter([], [], s=26, marker='s', color=c_, edgecolor='#333333', lw=0.4, label=lab)
    ax[2].legend(fontsize=5.5, frameon=False, loc='lower left', handletextpad=0.2)
    ax[2].set_ylim(-1.9, 2.9)
    fig.tight_layout()
    for k, a_ in enumerate(ax):
        a_.text(-0.22, 1.06, 'abc'[k], transform=a_.transAxes, fontweight='bold', fontsize=10)
    fig.savefig(FIG / 'fig24_sink_core_position.png', dpi=400)
    plt.close(fig)
