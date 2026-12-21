"""The leaky sink of the 30-deg loop (5.13): how it depends on occupancy, seed and dipolar strength.

Reuses the fed strip and C integrator of script 14 (its definitions are executed from that file).
Runs: Lambda = 0.1 at f = 0.5, 0.6, 0.9 and two more seeds at f = 0.75; Lambda = 0.15 at f = 0.75 and 0.9;
plus Lambda = 0 at f = 0.5 and 0.9 for the single-file reference.  Writes data/leaky_sink.csv.
~1 h on two cores.  Usage: python 19_leaky_sink.py [--rerun]
"""
from _common import *
import numpy as np
import csv, sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

src = open(Path(__file__).with_name('14_clog_dipolar.py')).read().split("if __name__ == '__main__':")[0]
src = src.replace("EXE = CACHE / 'clog'", "EXE = CACHE / 'clog_leak'")
S14 = {'__name__': 's14', '__file__': str(Path(__file__).with_name('14_clog_dipolar.py'))}
exec(compile(src, '14_clog_dipolar.py', 'exec'), S14)

JOBS = [(0.1, 0.5, 2), (0.1, 0.6, 2), (0.1, 0.9, 2), (0.1, 0.75, 3), (0.1, 0.75, 4),
        (0.15, 0.75, 2), (0.15, 0.9, 2), (0.0, 0.5, 2), (0.0, 0.9, 2)]


def fname(lam, f, seed):
    return S14['CACHE'] / f'leak_r30_l{lam}_f{f}_s{seed}.bin'


def run(job):
    lam, f, seed = job
    S, inflow = S14['SITES'][30]
    P0 = S[np.random.default_rng(seed).random(len(S)) < f]
    fout = fname(*job)
    S14['write_input'](fout.with_suffix('.in'), S14['LOOPS'][30], P0, inflow, lam, S14['NLOOPS'], seed, S14['disl'], f)
    import subprocess
    subprocess.run([str(S14['EXE']), str(fout.with_suffix('.in')), str(fout)], check=True)
    return fout


if __name__ == '__main__':
    todo = [j for j in JOBS if '--rerun' in sys.argv or not fname(*j).exists() or len(S14['read_output'](fname(*j))) < S14['NLOOPS']]
    print('to run:', todo, flush=True)
    with ThreadPoolExecutor(max_workers=2) as ex:
        list(ex.map(run, todo))
    rows = []
    # the f = 0.75 runs of script 14 (seed 2) join the table
    extra = [((0.0, 0.75, 2), S14['fname']((30, 0.0))), ((0.1, 0.75, 2), S14['fname']((30, 0.1))),
             ((0.2, 0.75, 2), S14['fname']((30, 0.2))), ((0.1, 1.0, 2), S14['fname']((30, 0.1), False, 1.0))]
    for job, path in [(j, fname(*j)) for j in JOBS] + extra:
        R = S14['stats'](S14['read_output'](path))
        t = np.arange(1, len(R) + 1)
        sel = t > 30
        rate = np.polyfit(t[sel], R[sel, 0], 1)[0]
        rows.append([*job, round(float(rate), 3), int(R[sel, 0].max()), int(R[sel, 1].max())])
        print(rows[-1], flush=True)
    rows.sort()
    with open(DATA / 'leaky_sink.csv', 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['Lambda', 'f', 'seed', 'growth_per_loop_after_loop_30', 'stalled_max', 'stalled_off_column_max'])
        w.writerows(rows)

    fig, ax = plt.subplots(figsize=(3.5, 2.7))
    rho_j = 1 / 0.6
    ff = np.linspace(0.45, 1.0, 100)
    ax.plot(ff, ff * rho_j / (rho_j - ff), color='#333333', lw=1, label='single file (RH)')
    for lam, c_, m_ in [(0.0, '#6B6B6B', 'o'), (0.1, '#1f5fa8', 's'), (0.15, '#00a087', 'D'), (0.2, '#E08A1E', '^')]:
        pts = sorted((r[1], r[3]) for r in rows if r[0] == lam)
        if pts:
            fs = sorted(set(p[0] for p in pts))
            ax.plot(fs, [np.mean([p[1] for p in pts if p[0] == f_]) for f_ in fs], m_ + '-', ms=3.8, lw=0.9, color=c_,
                    label=fr'$\Lambda={lam:g}$')
    ax.axhline(0, color='#999999', lw=0.5)
    ax.set_xlabel('occupancy f'); ax.set_ylabel('clog growth (particles / loop)')
    ax.set_title('30° loop, after loop 30', fontsize=8); ax.legend(fontsize=6.2, frameon=False, loc='upper left')
    fig.tight_layout()
    fig.savefig(FIG / 'fig17_leaky_sink.png', dpi=400)
    plt.close(fig)
