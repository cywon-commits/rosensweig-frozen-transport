"""Fed clog with induced dipoles: does dipolar attraction open side merging, or capture neighbours?

Same fed strip as script 13 (16a x 76a, inflow f per row and loop, outflow past y = 6a), with the dynamics of
the dipolar runs of scripts 08/09 (soft core k = 4, sigma = 0.6a, inner 35, step 0.2, induced dipoles along
H(t) within 3a, fixed dipolar scale U0dd = 1).  Loops: 6-deg lens loop (T = 200) and 30-deg loop (T = 600),
both transporting +a2.  Occupancy f = 0.75.
Writes cache/clogdip_*.bin and data/clog_dipolar_summary.csv, data/clog_dipolar_rates.csv, fig13.
~30 min on two cores.  Usage: python 14_clog_dipolar.py [--rerun]
"""
from _common import *
import numpy as np
import struct, subprocess, sys, csv
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from frt.model import A1, A_LAT, coeffs, Pattern
from frt.transport import small_loop
from frt.interact import populate_rect

a = A_LAT
ROOT = Path(__file__).resolve().parents[1]
EXE = CACHE / 'clog'
subprocess.run(['gcc', '-O3', '-march=native', '-w', '-o', str(EXE), str(ROOT / 'src/c/clog.c'), '-lm'], check=True)

INNER, ETA, K, SIG, CLIP, XI = 35, 0.2, 4.0, 0.6 * a, 0.05 * a, 1.5
X0, X1, Y0, Y1, YCUT = -8 * a, 8 * a, -70 * a, 6 * a, 6 * a
F, NLOOPS = 0.75, 80
disl = Pattern(b=A1, rc=(0.0, 0.0), xi=XI)
LOOPS = {6: small_loop(np.pi / 2, 0.0, np.radians(6), T=200, sense=-1),
         30: small_loop(np.pi / 2, 0.0, np.radians(30), T=600, sense=-1)}
CASES = [(6, lam) for lam in (0.0, 0.03, 0.06, 0.08, 0.10, 0.12)] + [(30, lam) for lam in (0.0, 0.1, 0.2, 0.3)]
# controls without the dislocation (perfect lattice, same fed strip): is the jam nucleated by the clog?
CONTROLS = [(6, 0.06), (6, 0.10)]
# full occupancy (no vacancies to merge into) for the leaky-sink case of the 30-deg loop
FULL = [(30, 0.1)]
perf = Pattern(b=np.zeros(2), rc=(0.0, 0.0), xi=XI)


def sites_for(L, pat=disl):
    S = populate_rect(pat, coeffs(L[0], 1.0), X0, X1, Y0, Y1, a / 5)
    band = S[S[:, 1] < Y0 + 1.0 * a]
    rows = np.round(band[:, 0] / (a * np.sqrt(3) / 2)).astype(int)
    inflow = np.array([band[rows == r][np.argmin(band[rows == r][:, 1])] for r in np.unique(rows)])
    return S, inflow


SITES = {r: sites_for(L) for r, L in LOOPS.items()}
SITES_PERF = sites_for(LOOPS[6], perf)


def write_input(path, L, P0, inflow, lam, nloops, seed, pat=disl, f=F):
    with open(path, 'wb') as fh:
        fh.write(struct.pack('<6i', len(L), INNER, nloops, len(P0), len(inflow), seed))
        fh.write(struct.pack('<7d', ETA, K, SIG, CLIP, XI, YCUT, f))
        fh.write(struct.pack('<3d', lam, 1.0, 3 * a))
        fh.write(np.asarray(pat.n, '<f8').tobytes()); fh.write(np.asarray(pat.rc, '<f8').tobytes())
        fh.write(np.asarray(L, '<f8').tobytes()); fh.write(np.asarray(P0, '<f8').tobytes())
        fh.write(np.asarray(inflow, '<f8').tobytes())


def read_output(path):
    out = []
    with open(path, 'rb') as fh:
        while True:
            b = fh.read(4)
            if len(b) < 4:
                break
            n = struct.unpack('<i', b)[0]
            ids = np.frombuffer(fh.read(4 * n), '<i4')
            out.append((ids, np.frombuffer(fh.read(16 * n), '<f8').reshape(n, 2)))
    return out


def fname(case, perfect=False, f=F):
    return CACHE / (f'clogdip_r{case[0]}_l{case[1]}' + ('_perfect' if perfect else '') + ('_f1' if f == 1.0 else '') + '.bin')


def run(job, seed=2):
    case, perfect, f = job
    rho, lam = case
    S, inflow = SITES_PERF if perfect else SITES[rho]
    P0 = S[np.random.default_rng(seed).random(len(S)) < f]
    fout = fname(case, perfect, f); fin = fout.with_suffix('.in')
    write_input(fin, LOOPS[rho], P0, inflow, lam, NLOOPS, seed, perf if perfect else disl, f)
    subprocess.run([str(EXE), str(fin), str(fout)], check=True)
    return fout


def stats(snaps):
    """per loop: stalled particles (tracked by id, moved < a/2), stalled ones off the column |x| < a,
    queue tip (most upstream stalled in the column), width of the stalled region in rows"""
    res = []
    for t in range(1, len(snaps)):
        (ia, A), (ib, B) = snaps[t - 1], snaps[t]
        pos = dict(zip(ia.tolist(), range(len(ia))))
        d = np.array([np.linalg.norm(B[j] - A[pos[i]]) if i in pos else np.inf for j, i in enumerate(ib.tolist())])
        st = (d < 0.5 * a) & (B[:, 1] > Y0 + 2 * a) & (B[:, 1] < YCUT - 1.0 * a)
        col = st & (np.abs(B[:, 0]) < a)
        tip = B[col, 1].min() / a if col.any() else 0.0
        width = (np.ptp(B[st, 0]) / (a * np.sqrt(3) / 2) + 1) if st.sum() > 1 else float(st.sum())
        res.append((int(st.sum()), int((st & ~col).sum()), tip, width))
    return np.array(res)


if __name__ == '__main__':
    rerun = '--rerun' in sys.argv
    jobs = [(c, False, F) for c in CASES] + [(c, True, F) for c in CONTROLS] + [(c, False, 1.0) for c in FULL]
    todo = [j for j in jobs if rerun or not fname(*j).exists() or len(read_output(fname(*j))) < NLOOPS]
    print('to run:', todo, flush=True)
    with ThreadPoolExecutor(max_workers=2) as ex:
        list(ex.map(run, todo))
    rho_j = a / SIG
    RES, rows = {}, []
    with open(DATA / 'clog_dipolar_summary.csv', 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['loop_radius_deg', 'Lambda', 'lattice', 'f', 'loop', 'stalled_total', 'stalled_off_column', 'queue_tip_y_over_a', 'stalled_width_rows'])
        for j in jobs:
            R = stats(read_output(fname(*j)))
            RES[j] = R
            for k, r in enumerate(R):
                w.writerow([j[0][0], j[0][1], 'perfect' if j[1] else 'dislocation', j[2], k + 1, *r])
    for j in jobs:
        R = RES[j]
        t = np.arange(1, len(R) + 1)
        ok = (R[:, 2] > -62) & (R[:, 2] < 0) if not j[1] else np.ones(len(R), bool)
        tmax = t[ok].max() if ok.any() else len(R)
        sel = (t > 0.3 * tmax) & (t <= tmax) & (R[:, 0] > 0)
        if sel.sum() < 3:
            rows.append([j[0][0], j[0][1], 'perfect' if j[1] else 'dislocation', j[2], int(tmax), 0.0, '', int(R[:, 1].max()), round(float(R[:, 3].max()), 1)])
            print(rows[-1], flush=True); continue
        rate = np.polyfit(t[sel], R[sel, 0], 1)[0]
        alpha = np.polyfit(np.log(t[sel]), np.log(R[sel, 0]), 1)[0]
        rows.append([j[0][0], j[0][1], 'perfect' if j[1] else 'dislocation', j[2], int(tmax), round(rate, 3), round(alpha, 2), int(R[sel, 1].max()), round(float(R[sel, 3].max()), 1)])
        print(rows[-1], flush=True)
    with open(DATA / 'clog_dipolar_rates.csv', 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['loop_radius_deg', 'Lambda', 'lattice', 'f', 'fit_window_end_loop', 'growth_per_loop', 'growth_exponent_alpha',
                    'stalled_off_column_max', 'stalled_width_rows_max'])
        w.writerows(rows)
    print('single-file RH rate at f = 0.75:', round(F * rho_j / (rho_j - F), 3))

    # figure
    fig, ax = plt.subplots(1, 3, figsize=(7.4, 2.7), gridspec_kw=dict(width_ratios=[1.1, 1.1, 0.75]))
    cm = plt.get_cmap('viridis')
    lam6 = [c[1] for c in CASES if c[0] == 6]
    a_ = ax[0]
    for k, lam in enumerate(lam6):
        R = RES[((6, lam), False, F)]
        a_.plot(np.arange(1, len(R) + 1), R[:, 0], color=cm(k / (len(lam6) - 1) * 0.9), lw=1.1, label=fr'$\Lambda={lam:g}$')
    for lam, ls in [(0.06, '--'), (0.10, ':')]:
        j = ((6, lam), True, F)
        if j in RES:
            a_.plot(np.arange(1, len(RES[j]) + 1), RES[j][:, 0], color='#C0392B', lw=1.0, ls=ls, label=fr'perfect, $\Lambda={lam:g}$' + (' (none)' if lam == 0.06 else ''))
    a_.set_yscale('log'); a_.set_xscale('log'); a_.set_ylim(1, 3e5)
    a_.set_xlabel('field loops'); a_.set_ylabel('stalled particles')
    a_.set_title(r'6° loop, $f=0.75$', fontsize=8); a_.legend(fontsize=5.4, frameon=False, loc='upper left', ncol=2, columnspacing=0.8, handlelength=1.4)
    a_ = ax[1]
    lam30 = [c[1] for c in CASES if c[0] == 30]
    for k, lam in enumerate(lam30):
        R = RES[((30, lam), False, F)]
        a_.plot(np.arange(1, len(R) + 1), R[:, 0], color=cm(k / max(1, len(lam30) - 1) * 0.9), lw=1.1, label=fr'$\Lambda={lam:g}$')
    jf = ((30, 0.1), False, 1.0)
    if jf in RES:
        a_.plot(np.arange(1, len(RES[jf]) + 1), RES[jf][:, 0], color='#C0392B', lw=1.0, ls='--', label=r'$\Lambda=0.1$, $f=1$')
    a_.set_yscale('symlog', linthresh=10); a_.set_ylim(0, 3e4)
    a_.set_xlabel('field loops'); a_.set_ylabel('stalled particles')
    a_.set_title(r'30° loop, $f=0.75$', fontsize=8); a_.legend(fontsize=5.4, frameon=False, loc='upper left', ncol=2, columnspacing=0.8, handlelength=1.4)
    a_ = ax[2]
    sn = read_output(fname((6, 0.06)))
    t = 40
    (ia, A), (ib, B) = sn[t - 1], sn[t]
    pos = dict(zip(ia.tolist(), range(len(ia))))
    d = np.array([np.linalg.norm(B[j] - A[pos[i]]) if i in pos else np.inf for j, i in enumerate(ib.tolist())])
    stl = d < 0.5 * a
    m = B[:, 1] > -60 * a
    a_.scatter(B[m & ~stl, 0] / a, B[m & ~stl, 1] / a, s=2, color='#9DB8D9', lw=0, label='moving')
    a_.scatter(B[m & stl, 0] / a, B[m & stl, 1] / a, s=3, color='#E08A1E', lw=0, label='stalled')
    a_.plot(0, 0, marker='+', color='#C0392B', ms=7, mew=1.3)
    a_.set_xlim(-8.5, 8.5); a_.set_ylim(-60, 4); a_.set_xlabel('x / a'); a_.set_ylabel('y / a')
    a_.set_title(fr'$\Lambda=0.06$, loop {t + 1}', fontsize=8)
    a_.legend(fontsize=5.6, frameon=False, loc='lower left', markerscale=2.5, handletextpad=0.1)
    fig.tight_layout()
    for k, a_ in enumerate(ax):
        a_.text(-0.22 if k < 2 else -0.42, 1.06, 'abc'[k], transform=a_.transAxes, fontweight='bold', fontsize=10)
    fig.savefig(FIG / 'fig13_clog_dipolar.png', dpi=400)
    plt.close(fig)
