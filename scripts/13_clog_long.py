"""Long-time clog at a dislocation sink with a fed inflow: does side merging cap the queue below f_c = 2/3?

Same pattern, loop and exclusion as script 06 (b = a1, 6-deg lens loop with transport +a2, sigma = 0.6a),
but in a 16a x 76a strip fed at its upstream edge (each row's first site refilled with probability f after
every loop) and emptied past y = 6a. The hot loop is in C (src/c/clog.c, built here with gcc).
Result: the queue stays a single file and grows at the Rankine-Hugoniot rate without side merging,
dN/dloop = f rho_j / (rho_j - f), for every f from 0.4 to 1 (no saturation, no threshold at f = 2/3).
(The shortfall at f = 0.5 in script 06 came from its unfed domain running out of particles.)
Writes cache/clog_long_f*.bin, data/clog_long_summary.csv, data/clog_long_rates.csv, fig12.  ~8 min on two cores.
Usage: python 13_clog_long.py [--rerun] [f ...]   (default 0.4 0.5 0.6 0.67 0.75 0.9 1.0; existing runs are reused)
"""
from _common import *
import numpy as np
import struct, subprocess, sys, os, csv
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from frt.model import A1, A2, A_LAT, coeffs, G, Pattern
from frt.transport import small_loop
from frt.interact import populate_rect

a = A_LAT
ROOT = Path(__file__).resolve().parents[1]
EXE = CACHE / 'clog'
subprocess.run(['gcc', '-O3', '-march=native', '-w', '-o', str(EXE), str(ROOT / 'src/c/clog.c'), '-lm'], check=True)

T, INNER, ETA, K, SIG, CLIP, XI = 200, 25, 0.3, 2.0, 0.6 * a, 0.05 * a, 1.5
X0, X1, Y0, Y1, YCUT = -8 * a, 8 * a, -70 * a, 6 * a, 6 * a
disl = Pattern(b=A1, rc=(0.0, 0.0), xi=XI)
L = small_loop(np.pi / 2, 0.0, np.radians(6), T=T, sense=-1)
c0 = coeffs(L[0], 1.0)
SITES = populate_rect(disl, c0, X0, X1, Y0, Y1, a / 5)
# inflow sites: the most upstream site of every row
band = SITES[SITES[:, 1] < Y0 + 1.0 * a]
rows = np.round(band[:, 0] / (a * np.sqrt(3) / 2)).astype(int)
INFLOW = np.array([band[rows == r][np.argmin(band[rows == r][:, 1])] for r in np.unique(rows)])


def write_input(path, f, nloops, seed, P0):
    with open(path, 'wb') as fh:
        fh.write(struct.pack('<6i', T, INNER, nloops, len(P0), len(INFLOW), seed))
        fh.write(struct.pack('<7d', ETA, K, SIG, CLIP, XI, YCUT, f))
        fh.write(struct.pack('<3d', 0.0, 1.0, 3 * a))       # no induced dipoles here (script 14 adds them)
        fh.write(np.asarray(disl.n, '<f8').tobytes()); fh.write(np.asarray(disl.rc, '<f8').tobytes())
        fh.write(np.asarray(L, '<f8').tobytes()); fh.write(np.asarray(P0, '<f8').tobytes())
        fh.write(np.asarray(INFLOW, '<f8').tobytes())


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


def run(f, nloops=140, seed=2):
    P0 = SITES[np.random.default_rng(seed).random(len(SITES)) < f]
    fin, fout = CACHE / f'clog_long_f{f}.in', CACHE / f'clog_long_f{f}.bin'
    write_input(fin, f, nloops, seed, P0)
    subprocess.run([str(EXE), str(fin), str(fout)], check=True)
    return fout


def stalled_counts(snaps):
    """per loop: particles (tracked by id) that moved < half a site, away from the boundaries; core = within a of it"""
    res = []
    for t in range(1, len(snaps)):
        (ia, A), (ib, B) = snaps[t - 1], snaps[t]
        pos = dict(zip(ia.tolist(), range(len(ia))))
        d = np.array([np.linalg.norm(B[j] - A[pos[i]]) if i in pos else np.inf for j, i in enumerate(ib.tolist())])
        st = (d < 0.5 * a) & (B[:, 1] > Y0 + 2 * a) & (B[:, 1] < YCUT - 1.0 * a)
        core = np.hypot(B[:, 0], B[:, 1]) < a
        col = st & (np.abs(B[:, 0]) < 1.0 * a)
        tip = B[col, 1].min() / a if col.any() else 0.0
        res.append((int(st.sum()), int(core.sum()), int(col.sum()), tip, int(((B[:, 1] > 2 * a) & (B[:, 1] < 3 * a)).sum())))
    return np.array(res)


if __name__ == '__main__':
    rerun = '--rerun' in sys.argv
    fs = [float(x) for x in sys.argv[1:] if x != '--rerun'] or [0.4, 0.5, 0.6, 0.67, 0.75, 0.9, 1.0]
    todo = [f for f in fs if rerun or not (CACHE / f'clog_long_f{f}.bin').exists() or len(read_output(CACHE / f'clog_long_f{f}.bin')) < 140]
    with ThreadPoolExecutor(max_workers=2) as ex:
        list(ex.map(run, todo))
    outs = [CACHE / f'clog_long_f{f}.bin' for f in fs]
    with open(DATA / 'clog_long_summary.csv', 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['f', 'loop', 'stalled_total', 'core', 'stalled_in_column', 'queue_tip_y_over_a', 'particles_in_band_y_2a_3a'])
        for f, fo in zip(fs, outs):
            R = stalled_counts(read_output(fo))
            for k, r in enumerate(R):
                w.writerow([f, k + 1, *r])
            print(f, 'stalled every 10 loops:', R[::10, 0].tolist(), 'tip:', np.round(R[::10, 3], 1).tolist(), flush=True)

    # late-time rates: fit the second half of the time before the queue tip reaches the inflow band
    rho_j = a / SIG
    RES, rate_rows = {}, []
    for f, fo in zip(fs, outs):
        R = stalled_counts(read_output(fo))
        t = np.arange(1, len(R) + 1)
        ok = R[:, 3] > -62
        tmax = t[ok].max()
        sel = (t > 0.4 * tmax) & (t <= tmax)
        rate = np.polyfit(t[sel], R[sel, 0], 1)[0]
        rh = f * rho_j / (rho_j - f)
        fe = max(0.0, 3 * f - 2)
        rate_rows.append([f, int(tmax), round(rate, 3), round(rh, 3), round(fe * rho_j / (rho_j - fe), 3), int((R[sel, 0] - R[sel, 2]).max())])
        RES[f] = (t, R, tmax)
    with open(DATA / 'clog_long_rates.csv', 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['f', 'fit_window_end_loop', 'growth_per_loop', 'rankine_hugoniot_no_merging', 'perfect_side_merging', 'stalled_outside_column_max'])
        w.writerows(rate_rows)
    print(rate_rows, flush=True)

    fig, ax = plt.subplots(1, 3, figsize=(7.4, 2.7), gridspec_kw=dict(width_ratios=[1.1, 1, 0.75]))
    cm = plt.get_cmap('viridis')
    a_ = ax[0]
    for k, f in enumerate(fs):
        t, R, tmax = RES[f]
        c_ = cm(k / (len(fs) - 1) * 0.9)
        m = t <= tmax
        a_.plot(t[m], R[m, 0], color=c_, lw=1.1)
        rh = f * rho_j / (rho_j - f)
        i0 = int(np.argmax(R[:, 0] > 3))
        a_.plot(t[m][i0:], R[i0, 0] + rh * (t[m][i0:] - t[i0]), color=c_, lw=0.7, ls=':')
        if f >= 0.75:
            a_.text(t[m][-1], R[m, 0][-1] + 3, f'{f:g}', fontsize=6.5, color=c_, ha='center', va='bottom')
        else:
            a_.text(t[m][-1] + 1.5, R[m, 0][-1], f'{f:g}', fontsize=6.5, color=c_, va='center')
    a_.set_xlabel('field loops'); a_.set_ylabel('stalled particles')
    a_.set_title('fed clog, f labelled; dotted: RH', fontsize=8); a_.set_xlim(0, 152); a_.set_ylim(-3, 122)
    a_ = ax[1]
    ff = np.linspace(0.35, 1.0, 100)
    a_.plot(ff, ff * rho_j / (rho_j - ff), color='#333333', lw=1, label='single file (RH)')
    fe = np.clip(3 * ff - 2, 0, None)
    a_.plot(ff, fe * rho_j / (rho_j - fe), color='#C0392B', lw=1, ls='--', label='perfect side merging')
    a_.plot([r[0] for r in rate_rows], [r[2] for r in rate_rows], 'o', ms=4, color='#1f5fa8', label='simulation (late time)')
    old = list(csv.reader(open(DATA / 'exclusion_clog.csv')))[1:]
    old = [(float(r[0]), float(r[2])) for r in old if r[1] == '0.6']
    a_.plot([o[0] for o in old], [o[1] for o in old], 'x', ms=4.5, color='#6B6B6B', label='unfed, 30 loops (fig5)')
    a_.axvline(2 / 3, color='#6B6B6B', lw=0.6, ls=':')
    a_.set_xlabel('occupancy f'); a_.set_ylabel('growth (particles / loop)')
    a_.set_title(r'no side merging ($\sigma=0.6a$)', fontsize=8); a_.legend(fontsize=6.2, frameon=False, loc='upper left')
    a_ = ax[2]
    f = 0.5
    ids, X = read_output(CACHE / f'clog_long_f{f}.bin')[-1]
    ids0, X0 = read_output(CACHE / f'clog_long_f{f}.bin')[-2]
    pos = dict(zip(ids0.tolist(), range(len(ids0))))
    d = np.array([np.linalg.norm(X[j] - X0[pos[i]]) if i in pos else np.inf for j, i in enumerate(ids.tolist())])
    stl = d < 0.5 * a
    m = (np.abs(X[:, 0]) < 4 * a) & (X[:, 1] > -60 * a)
    a_.scatter(X[m & ~stl, 0] / a, X[m & ~stl, 1] / a, s=2.5, color='#9DB8D9', lw=0, label='moving')
    a_.scatter(X[m & stl, 0] / a, X[m & stl, 1] / a, s=4, color='#E08A1E', lw=0, label='stalled')
    a_.plot(0, 0, marker='+', color='#C0392B', ms=7, mew=1.3)
    a_.set_xlim(-4, 4); a_.set_ylim(-60, 4); a_.set_xlabel('x / a'); a_.set_ylabel('y / a')
    a_.set_title(f'f = {f}, loop {len(read_output(CACHE / f"clog_long_f{f}.bin"))}', fontsize=8)
    a_.legend(fontsize=6.2, frameon=False, loc='lower left', markerscale=2.5, handletextpad=0.1)
    fig.tight_layout()
    for k, a_ in enumerate(ax):
        a_.text(-0.22 if k < 2 else -0.4, 1.06, 'abc'[k], transform=a_.transAxes, fontweight='bold', fontsize=10)
    fig.savefig(FIG / 'fig12_fed_clog.png', dpi=400)
    plt.close(fig)
