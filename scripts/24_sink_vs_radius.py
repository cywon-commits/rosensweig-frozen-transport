"""Loop radius as the knob of the sink's forward hold (5.20): release force, held-particle path, and the Lambda = 0 leak.

(a) Release force of the particle held at the dislocation (as script 21) for loop radii 6-40 deg, forward (+D)
    and backward (-D).
(b) Where an arriving particle goes, without interactions: coincident pairs (closer than 0.1a) after each loop.
    k particles stacked at the core give k(k+1)/2 pairs; one particle per loop pushed into a neighbouring row
    gives one new doubly occupied trap per loop, travelling downstream.
(c) Fed clog of script 14 (f = 0.75, Lambda = 0, seed 2, 80 loops) at 12, 20, 35 and 40 deg, next to the 6 and 30 deg
    runs of scripts 14/19: does the growth rate fall as the forward hold weakens?  ~40 min.
Usage: python 24_sink_vs_radius.py [--rerun]
"""
from _common import *
import numpy as np
import csv, sys, subprocess, warnings
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from frt.model import A1, A2, A_LAT, coeffs, Pattern
from frt.transport import small_loop, populate

warnings.filterwarnings('ignore')
src = open(Path(__file__).with_name('14_clog_dipolar.py')).read().split("if __name__ == '__main__':")[0]
src = src.replace("EXE = CACHE / 'clog'", "EXE = CACHE / 'clog_radius'")
S14 = {'__name__': 's14', '__file__': str(Path(__file__).with_name('14_clog_dipolar.py'))}
exec(compile(src, '14_clog_dipolar.py', 'exec'), S14)

a = A_LAT
disl = Pattern(b=A1.copy(), rc=(0.0, 0.0), xi=1.5)
Dh = A2 / np.linalg.norm(A2)
RADII = (6, 12, 20, 30, 35, 40)
TS = {6: 300, 12: 400, 20: 400, 30: 600, 35: 600, 40: 600}
CLOG_NEW = (12, 20, 35, 40)


def loop(rho):
    return small_loop(np.pi / 2, 0.0, np.radians(rho), T=TS[rho], sense=-1)


def loop_run(P, L, F=np.zeros(2), inner=25, eta=0.3, record=False):
    tr = []
    for H in L:
        c = coeffs(H, 1.0); sc = np.abs(c).max()
        for _ in range(inner):
            P = P - eta * (disl.grad(P, c) - F) / sc
        if record:
            tr.append(P[0].copy())
    return (P, np.array(tr)) if record else P


def held(L):
    P = populate(disl, coeffs(L[0], 1.0), 4 * a, a / 5)
    P = loop_run(loop_run(P, L), L)
    Q = loop_run(P.copy(), L)
    still = np.where(np.hypot(*(Q - P).T) < 0.3 * a)[0]
    if len(still) == 0:
        return None                     # nothing stays: the sink does not hold (see arrivals)
    k = still[np.argmin(np.hypot(P[still, 0], P[still, 1]))]
    return P[k:k + 1]


def arrivals(L, nloop=5):
    from scipy.spatial import cKDTree
    P = populate(disl, coeffs(L[0], 1.0), 8 * a, a / 5)
    out = []
    for _ in range(nloop):
        P = loop_run(P, L)
        pr = cKDTree(P).query_pairs(0.1 * a, output_type='ndarray')
        mid = P[pr[:, 0]] if len(pr) else np.zeros((0, 2))
        at_core = int(np.sum(np.hypot(mid[:, 0], mid[:, 1]) < 1.2 * a))
        out.append((len(pr), at_core))
    return out


def release(L, r, e):
    for F in np.round(np.arange(0.01, 0.41, 0.01), 2):
        q = loop_run(loop_run(r.copy(), L, F * e), L, F * e)
        if np.hypot(*(q - r)[0]) > 0.7 * a:
            return float(F)
    return None


def clog_file(rho):
    return S14['CACHE'] / f'clogrho_r{rho}_l0.0_f0.75_s2.bin'


def clog_run(rho):
    L = loop(rho)
    S, inflow = S14['sites_for'](L)
    P0 = S[np.random.default_rng(2).random(len(S)) < 0.75]
    fout = clog_file(rho)
    S14['write_input'](fout.with_suffix('.in'), L, P0, inflow, 0.0, S14['NLOOPS'], 2, S14['disl'], 0.75)
    subprocess.run([str(S14['EXE']), str(fout.with_suffix('.in')), str(fout)], check=True)


if __name__ == '__main__' and '--plot' in sys.argv:
    import ast
    rel = [[int(r[0]), r[1], float(r[2]), float(r[3]), r[4], ast.literal_eval(r[5])] for r in list(csv.reader(open(DATA / 'sink_release_vs_radius.csv')))[1:]]
    arr = {r[0]: [(x, 0) for x in r[5]] for r in rel}
    clog = [[int(r[0]), float(r[1])] for r in list(csv.reader(open(DATA / 'clog_vs_radius.csv')))[1:]]
    rh = 0.75 * (1 / 0.6) / (1 / 0.6 - 0.75)
elif __name__ == '__main__':
    todo = [r for r in CLOG_NEW if '--rerun' in sys.argv or not clog_file(r).exists()
            or len(S14['read_output'](clog_file(r))) < S14['NLOOPS']]
    ex = ThreadPoolExecutor(max_workers=2)
    futs = [ex.submit(clog_run, r) for r in todo]

    rel = []
    arr = {}
    for rho in RADII:
        L = loop(rho); r = held(L)
        arr[rho] = arrivals(L)
        pairs = [x[0] for x in arr[rho]]; core = [x[1] for x in arr[rho]]
        mode = 'stacked at core' if core[-1] == pairs[-1] and pairs[-1] > 5 else 'merged into a neighbouring row'
        if r is None:
            rel.append([rho, '', 0.0, 0.0, mode, pairs])
        else:
            rel.append([rho, round(float(np.hypot(*r[0]) / a), 2), release(L, r, Dh), release(L, r, -Dh), mode, pairs])
        print('release', rel[-1], flush=True)
    with open(DATA / 'sink_release_vs_radius.csv', 'w', newline='') as fh:
        w = csv.writer(fh); w.writerow(['loop_radius_deg', 'held_dist_from_core_over_a', 'F_release_plusD (0 = nothing held)',
                                        'F_release_minusD', 'arrivals_noninteracting', 'coincident_pairs_after_loops_1_to_5'])
        w.writerows(rel)

    for f_ in futs:
        f_.result()
    clog = []
    def rate(path):
        R = S14['stats'](S14['read_output'](path)); t = np.arange(1, len(R) + 1); sel = t > 30
        return float(np.polyfit(t[sel], R[sel, 0], 1)[0])
    known = {6: S14['fname']((6, 0.0)), 30: S14['fname']((30, 0.0))}
    for rho in RADII:
        path = known.get(rho, clog_file(rho))
        clog.append([rho, round(rate(path), 3)])
        print('clog', clog[-1], flush=True)
    rh = 0.75 * (1 / 0.6) / (1 / 0.6 - 0.75)
    with open(DATA / 'clog_vs_radius.csv', 'w', newline='') as fh:
        w = csv.writer(fh); w.writerow(['loop_radius_deg', 'growth_per_loop_after_30_Lambda0_f0.75', 'single_file_RH'])
        for r_ in clog:
            w.writerow(r_ + [round(rh, 3)])

if __name__ == '__main__':
    fig, ax = plt.subplots(1, 3, figsize=(7.4, 2.5))
    R_ = [r[0] for r in rel]
    ax[0].plot(R_, [r[2] for r in rel], 'o-', ms=3.5, color='#C0392B', label='forward (+D)')
    ax[0].plot(R_, [r[3] for r in rel], 's--', ms=3.5, color='#1f5fa8', label='backward (−D)')
    ax[0].axvspan(32.5, 42, color='#E8E8E8', zorder=0); ax[0].text(33.3, 0.36, 'nothing\nheld', fontsize=6, color='#6B6B6B')
    ax[0].set_xlabel('loop radius (deg)'); ax[0].set_ylabel('release force'); ax[0].set_ylim(0, 0.42); ax[0].set_xlim(3, 42)
    ax[0].legend(fontsize=6, frameon=False, loc='upper left'); ax[0].set_title('hold of the sink', fontsize=8)
    k_ = np.arange(1, 6)
    for rho, col, ls in ((30, '#C0392B', '-'), (35, '#1f5fa8', '--'), (40, '#00a087', ':')):
        ax[1].plot(k_, [x[0] for x in arr[rho]], 'o' + ls, ms=3, lw=1.0, color=col, label=f'{rho}° loop' + (' (= 35°)' if rho == 40 else ''))
    ax[1].plot(k_, k_ * (k_ + 1) / 2, color='#6B6B6B', lw=0.6, alpha=0.6)
    ax[1].text(1.1, 10.3, '30°: k(k+1)/2\n(stacked at the core)', fontsize=5.8, color='#6B6B6B')
    ax[1].text(3.85, 5.9, '35°, 40°: k\n(one merge per loop)', fontsize=5.8, color='#6B6B6B')
    ax[1].set_ylim(0, 21); ax[1].set_xlabel('loops k'); ax[1].set_ylabel('coincident pairs'); ax[1].set_title('where arrivals go (no interactions)', fontsize=8)
    ax[1].legend(fontsize=6, frameon=False, loc='upper left')
    ax[2].plot([c[0] for c in clog], [c[1] for c in clog], 'o-', ms=3.5, color='#333333')
    ax[2].axhline(rh, color='#6B6B6B', lw=0.7, ls='--'); ax[2].text(22, rh + 0.06, 'single file (RH)', fontsize=6, color='#6B6B6B')
    ax[2].set_xlabel('loop radius (deg)'); ax[2].set_ylabel('stalled growth per loop'); ax[2].set_ylim(0, 1.8)
    ax[2].set_title(r'fed clog, $\Lambda=0$, f = 0.75', fontsize=8)
    fig.tight_layout()
    for k, a_ in enumerate(ax):
        a_.text(-0.28, 1.06, 'abc'[k], transform=a_.transAxes, fontweight='bold', fontsize=10)
    fig.savefig(FIG / 'fig22_sink_vs_radius.png', dpi=400)
    plt.close(fig)
