"""Is the operating point of 5.21 robust?  Other KZ seeds, other trap filling, and how long a stall lasts.

Same gridded integrator and settings as script 22 (30-deg loop, soft core k = 4, sigma = 0.6a, dipoles within 3a),
on the mu = 1e-3 pattern: Lambda = 0.1 on seeds 1 and 2 at f = 0.75, Lambda = 0.1 at f = 0.5 and 0.9 on seed 0,
soft core only at f = 0.9, and the non-interacting reference on seed 1.  Then, from these runs and script 22's,
the length of each stall episode (consecutive loops with a step under a/2) and the share of colloids that move
again.  ~50 min on two cores (needs script 17's fields and script 22's set-up).
"""
from _common import *
import numpy as np
import csv, struct, subprocess, sys, importlib.util
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

spec = importlib.util.spec_from_file_location('s22', Path(__file__).with_name('22_kz_operating_point.py'))
s22 = importlib.util.module_from_spec(spec); spec.loader.exec_module(s22)
a, N, DX, T, INNER, NLOOP = s22.a, s22.N, s22.DX, s22.T, s22.INNER, s22.NLOOP
JOBS = [(1e-3, 1, 'L0.1', 0.75), (1e-3, 2, 'L0.1', 0.75), (1e-3, 0, 'L0.1', 0.5), (1e-3, 0, 'L0.1', 0.9),
        (1e-3, 0, 'core', 0.9), (1e-3, 1, 'none', 0.75)]


def fname(mu, seed, inter, f):
    return CACHE / f'kzrob_{mu:g}_s{seed}_{inter}_f{f}.bin'


def run(job):
    mu, seed, inter, f = job
    u = np.load(CACHE / f'sh_g1.0_mu{mu:g}_s{seed}.npz')['u']
    Gr, Bmax = s22.s18.basis_gradients(u)
    amp = max(Bmax) / 3.0
    P = s22.traps(Gr, amp)
    P = P[np.random.default_rng(7).random(len(P)) < f]
    k, lam = s22.INTER[inter]
    fout = fname(*job); fin = fout.with_suffix('.in')
    with open(fin, 'wb') as fh:
        fh.write(struct.pack('<5i', N, T, INNER, NLOOP, len(P)))
        fh.write(struct.pack('<9d', DX, 0.2, k, 0.6 * a if k > 0 else 0.0, 0.05 * a, lam, 1.0, 3 * a, a))
        for gx, gy in Gr:
            fh.write((gx / amp).astype('<f4').tobytes()); fh.write((gy / amp).astype('<f4').tobytes())
        fh.write(np.column_stack([np.asarray(s22.L), s22.SC]).astype('<f8').tobytes()); fh.write(np.asarray(P, '<f8').tobytes())
    subprocess.run([str(s22.EXE), str(fin), str(fout)], check=True)


def steps(path):
    raw = np.fromfile(path, '<f8'); n = raw.size // (4 * NLOOP)
    D = raw.reshape(NLOOP, 2, n, 2)[:, 1]
    st = np.diff(np.concatenate([np.zeros((1, n, 2)), D]), axis=0)
    return np.hypot(st[..., 0], st[..., 1]) / a, np.hypot(D[-1, :, 0], D[-1, :, 1]) / (NLOOP * a)


def episodes(stl):
    """lengths of completed stall episodes (stall that ended before the last loop) and of the open ones"""
    done, open_ = [], []
    for j in range(stl.shape[1]):
        s = stl[:, j]; L = 0
        for t, x in enumerate(s):
            if x:
                L += 1
            elif L:
                done.append(L); L = 0
        if L:
            open_.append(L)
    return np.array(done), np.array(open_)


if __name__ == '__main__':
    todo = [j for j in JOBS if '--rerun' in sys.argv or not fname(*j).exists()]
    with ThreadPoolExecutor(max_workers=2) as ex:
        list(ex.map(run, todo))
    cases = [((1e-3, 0, i, 0.75), s22.fname(1e-3, i)) for i in s22.INTER] + \
            [((3e-5, 0, i, 0.75), s22.fname(3e-5, i)) for i in s22.INTER] + [(j, fname(*j)) for j in JOBS]
    rows, ep = [], {}
    for (mu, seed, inter, f), path in cases:
        m, net = steps(path)
        stl = m < 0.5
        done, open_ = episodes(stl)
        ep[(mu, seed, inter, f)] = (done, open_)
        perm = float(stl[-10:].all(0).mean())
        rows.append([mu, seed, inter, f, round(float(stl[-5:].mean()), 4), round(perm, 4), round(float(net.mean()), 3),
                     len(done), round(float(done.mean()), 2) if len(done) else '', int(np.percentile(done, 90)) if len(done) else '',
                     len(open_), round((len(done) + len(open_)) / (stl.shape[1] * NLOOP), 4)])
        print(rows[-1], flush=True)
    with open(DATA / 'operating_point_robust.csv', 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['mu', 'seed', 'interactions', 'f', 'stalled_last5', 'stalled_all_last10', 'mean_net_over_ideal',
                    'n_finished_stall_episodes', 'mean_episode_loops', 'p90_episode_loops', 'n_open_episodes_at_end',
                    'episode_start_rate_per_colloid_loop'])
        w.writerows(rows)

    fig, ax = plt.subplots(1, 2, figsize=(6.6, 2.6))
    cols = {'none': '#6B6B6B', 'core': '#1f5fa8', 'L0.1': '#00a087', 'L0.15': '#E08A1E'}
    labs = {'none': 'non-interacting', 'core': r'soft core, $\Lambda=0$', 'L0.1': r'$\Lambda=0.1$', 'L0.15': r'$\Lambda=0.15$'}
    bins = np.arange(1, NLOOP + 2)
    for inter in ('core', 'L0.1', 'L0.15'):
        done, _ = ep[(1e-3, 0, inter, 0.75)]
        if len(done):
            h, _ = np.histogram(done, bins)
            ccdf = 1 - np.cumsum(h) / h.sum()
            ax[0].step(bins[:-1], np.maximum(ccdf, 1e-4), where='post', color=cols[inter], lw=1.0, label=labs[inter])
    ax[0].set_yscale('log'); ax[0].set_xlim(1, 25); ax[0].set_ylim(1e-3, 1.2)
    dn, on = ep[(1e-3, 0, 'none', 0.75)]
    ax[0].text(9, 0.25, f'non-interacting: {len(on)} stalls never end,\n{len(dn)} end after one loop', fontsize=6, color='#6B6B6B')
    ax[0].set_xlabel('stall episode length (loops)'); ax[0].set_ylabel('fraction longer')
    ax[0].set_title(r'finished stalls, $\mu=10^{-3}$, seed 0', fontsize=8); ax[0].legend(fontsize=6, frameon=False, loc='upper right')
    lab = []
    vals_perm, vals_net, cl = [], [], []
    order = [(1e-3, 0, 'L0.1', 0.75), (1e-3, 1, 'L0.1', 0.75), (1e-3, 2, 'L0.1', 0.75), (1e-3, 0, 'L0.1', 0.5),
             (1e-3, 0, 'L0.1', 0.9), (1e-3, 0, 'core', 0.75), (1e-3, 0, 'core', 0.9), (1e-3, 0, 'none', 0.75), (1e-3, 1, 'none', 0.75)]
    R = {(r[0], r[1], r[2], r[3]): r for r in rows}
    for k_ in order:
        r = R[k_]
        lab.append(f"{ {'L0.1': 'Λ0.1', 'core': 'core', 'none': 'none'}[k_[2]] } s{k_[1]} f{k_[3]}")
        vals_perm.append(r[5]); vals_net.append(r[6]); cl.append(cols[k_[2]])
    y = np.arange(len(order))[::-1]
    ax[1].barh(y, vals_perm, color=cl, height=0.7)
    for yy, v in zip(y, vals_perm):
        ax[1].text(v + 0.005, yy, f'{v:.3f}', va='center', fontsize=5.5)
    ax[1].set_yticks(y); ax[1].set_yticklabels(lab, fontsize=6)
    ax[1].set_xlabel('stalled in all of the last 10 loops'); ax[1].set_xlim(0, 0.45)
    ax[1].set_title(r'permanent stalls, $\mu=10^{-3}$', fontsize=8)
    fig.tight_layout()
    for k, a_ in enumerate(ax):
        a_.text(-0.24 if k == 0 else -0.42, 1.05, 'ab'[k], transform=a_.transAxes, fontweight='bold', fontsize=10)
    fig.savefig(FIG / 'fig23_operating_point_robust.png', dpi=400)
    plt.close(fig)
