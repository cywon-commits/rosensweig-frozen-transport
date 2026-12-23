"""Unseeded circular fronts, resolved in time: how polycrystalline is the nucleus, and do its boundaries survive?

Same ramp as frt.sh.ramp_front (g2 = 1, 512^2), but snapshots are kept whenever the threshold eps = 0 has reached
r_f = 20, 40, ..., 200, and more noise seeds are run.  Then a survey of the nucleus alone (256^2 box, up to r_f = 80) over mu and v with 24 noise seeds each, for the probability
that the front starts as one crystal.  Usage: python 32_front_nucleus.py run | survey | (no argument: analyse)
"""
from _common import *
import numpy as np, csv, sys
import scipy.fft as sfft
from frt import sh
N, DX = 512, np.pi / 4
RF = tuple(range(20, 201, 20))
JOBS = [(1e-3, v, s) for s in range(6) for v in (0.2, 0.3, 0.5, 1.0)]
SURVEY = {1e-3: (0.1, 0.2, 0.3, 0.5, 1.0), 3e-4: (0.03, 0.06, 0.1, 0.2, 0.4), 1e-4: (0.015, 0.03, 0.06, 0.12, 0.25, 0.5)}
SEEDS = range(24)


def fname(j):
    return CACHE / f'nucleus_mu{j[0]:g}_v{j[1]:g}_s{j[2]}.npz'


def run(j, F=1e-10, dt=0.5, g2=1.0, floor=-0.2, emax=0.3, N=N, RF=RF, out=None):
    out = out or fname(j)
    if out.exists():
        return
    mu, v, seed = j
    rng = np.random.default_rng(seed); KX, KY = sh.wavenumbers(N, DX)
    K2 = (KX ** 2 + KY ** 2).astype(np.float32); Lk = -(1 - K2) ** 2; E = np.exp(Lk * dt).astype(np.float32)
    Phi = np.where(np.abs(Lk) > 1e-8, (np.exp(Lk * dt) - 1) / np.where(np.abs(Lk) > 1e-8, Lk, 1), dt).astype(np.float32)
    x = np.abs(np.arange(N) * DX - N * DX / 2); R = np.hypot(x[:, None], x[None]).astype(np.float32)
    u = (1e-6 * rng.standard_normal((N, N))).astype(np.float32); uk = sfft.rfft2(u); namp = np.float32(np.sqrt(2 * F * dt) / DX)
    snaps, tj = [], np.nan; want = [(-floor / mu + r / v) for r in RF]; n = 0
    while want:
        t = n * dt; n += 1
        eps = np.clip(floor + mu * t - (mu / v) * R, floor, emax).astype(np.float32)
        uk = E * uk + Phi * sfft.rfft2(eps * u + g2 * u * u - u * u * u); u = sfft.irfft2(uk, s=(N, N)).astype(np.float32)
        u = u + namp * rng.standard_normal((N, N)).astype(np.float32); uk = sfft.rfft2(u)
        if np.isnan(tj) and n % 10 == 0 and np.abs(u).max() > 0.3:
            tj = t + floor / mu                                   # time since eps = 0 at the centre
        if t >= want[0]:
            snaps.append(u.astype(np.float16)); want.pop(0)
    np.savez_compressed(out, snaps=np.array(snaps), t_jump=tj)


if __name__ == '__main__' and sys.argv[1:] == ['run']:
    for j in JOBS:
        run(j); print(j, flush=True)

if __name__ == '__main__' and sys.argv[1:] == ['survey']:
    for s in SEEDS:
        for mu, vs in SURVEY.items():
            for v in vs:
                run((mu, v, 1000 + s), N=256, RF=(60, 80), out=CACHE / f'nucsurvey_mu{mu:g}_v{v:g}_s{s}.npz')
        print(s, flush=True)


from scipy.ndimage import gaussian_filter, maximum_filter
from scipy.spatial import Delaunay
A_LAT = 4 * np.pi / np.sqrt(3)


def analyse(u):
    """ordered radius r_ord about the centre; cones with coordination and psi6 inside r_ord - 1.5 a"""
    N = u.shape[0]
    u = u.astype(np.float32); x = np.arange(N) * DX - N * DX / 2; R = np.hypot(x[:, None], x[None])
    env = np.sqrt(gaussian_filter(u * u, 4 / DX, mode='wrap')); lev = 0.15
    r_ord = float(R[env < lev].min()) if (env < lev).any() else float(x.max())
    if r_ord < 3 * A_LAT:
        return r_ord, None
    mf = maximum_filter(u, 5, mode='wrap'); I = np.argwhere((u == mf) & (u > 0.4 * np.percentile(u[R < r_ord], 99.5)))
    P = np.array([x[I[:, 0]], x[I[:, 1]]]).T; tri = Delaunay(P); nb = [set() for _ in P]
    for s in tri.simplices:
        for i in s:
            nb[i].update(s)
    z = np.array([len(n) - 1 for n in nb]); r = np.hypot(*P.T)
    ps = np.array([np.mean([np.exp(6j * np.arctan2(*(P[j] - P[i])[::-1])) for j in nb[i] if j != i]) for i in range(len(P))])
    return r_ord, (r, z, ps, P)


def ring(d, lo, hi):
    r, z, ps, P = d; s = (r >= lo) & (r < hi)
    return int(s.sum()), int((z[s] != 6).sum()), float(np.abs(np.mean(ps[s] / np.abs(ps[s])))) if s.any() else np.nan


if __name__ == '__main__' and sys.argv[1:] not in (['run'], ['survey']):
    rows = []
    for j in JOBS:
        if not fname(j).exists():
            continue
        d = np.load(fname(j)); S = d['snaps']; first = None
        for rf, u in zip(RF, S):
            ro, q = analyse(u)
            if q is None:
                continue
            n0, k0, o0 = ring(q, 0, min(40, ro - 1.5 * A_LAT)); nA, kA, oA = ring(q, 0, ro - 1.5 * A_LAT)
            nO, kO, oO = ring(q, max(0, ro - 4 * A_LAT), ro - 1.5 * A_LAT)
            rows.append([*j, round(float(d['t_jump']), 0), rf, round(ro, 1), n0, k0, round(o0, 3), nA, kA, round(oA, 3), nO, kO, round(oO, 3)])
    with open(DATA / 'front_nucleus.csv', 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['mu', 'v', 'seed', 't_jump_after_threshold', 'r_threshold', 'r_ordered', 'n_r<40', 'defects_r<40', 'psi6_order_r<40',
                    'n_all', 'defects_all', 'psi6_order_all', 'n_outer', 'defects_outer', 'psi6_order_outer'])
        w.writerows(rows)
    for r in rows:
        if r[4] in (40, 100, 200) or '-v' in sys.argv:
            print(r)


def survey_table():
    rows = []
    for mu, vs in SURVEY.items():
        for v in vs:
            o, sizes, tj = [], [], []
            for s in SEEDS:
                f = CACHE / f'nucsurvey_mu{mu:g}_v{v:g}_s{s}.npz'
                if not f.exists():
                    continue
                d = np.load(f); ro, q = analyse(d['snaps'][-1])
                if q is None:                                      # order lags the threshold: too little pattern yet
                    continue
                n, k, od = ring(q, 0, ro - 1.5 * A_LAT); o.append(od); sizes.append(ro); tj.append(float(d['t_jump']))
            if o:
                o = np.array(o); rows.append([mu, v, round(mu / v, 5), len(o), int((o > 0.95).sum()), round(float(np.median(o)), 3),
                                              round(float(np.median(sizes)), 1), round(float(np.median(tj)), 0)])
    return rows


def half_speed(rows):
    """speed at which half of the nuclei are single crystals: maximum-likelihood logistic in ln v, 68 % range by bootstrap"""
    from scipy.optimize import minimize
    v = np.repeat([r[1] for r in rows], [r[3] for r in rows]); y = np.concatenate([np.r_[np.ones(r[4]), np.zeros(r[3] - r[4])] for r in rows])
    def fit(v, y):
        f = lambda p: np.sum(np.logaddexp(0, np.where(y > 0, 1, -1) * np.exp(p[1]) * (np.log(v) - p[0])))
        return minimize(f, [np.log(.15), 1.0], method='Nelder-Mead').x[0]
    rng = np.random.default_rng(0); b = [fit(v[i], y[i]) for i in (rng.integers(0, len(v), len(v)) for _ in range(300))]
    return np.exp(fit(v, y)), *np.exp(np.percentile(b, [16, 84]))


def sectors():
    """persistence of grain boundaries: psi6 order of the whole ordered disk at r_f = 100 and at 200 (512^2 runs)"""
    r = list(csv.DictReader(open(DATA / 'front_nucleus.csv'))); g = {}
    for q in r:
        g.setdefault((q['v'], q['seed']), {})[int(q['r_threshold'])] = float(q['psi6_order_all'])
    return [(float(k[0]), v[100], v[200]) for k, v in g.items() if 100 in v and 200 in v]


if __name__ == '__main__' and sys.argv[1:] not in (['run'], ['survey']):
    T = survey_table()
    with open(DATA / 'front_nucleus_survey.csv', 'w', newline='') as fh:
        w = csv.writer(fh); w.writerow(['mu', 'v', 'slope_mu_over_v', 'n_seeds', 'n_single_crystal(order>0.95)', 'median_psi6_order', 'median_ordered_radius', 'median_t_jump'])
        w.writerows(T)
    for r in T:
        print(r)
    fig, ax = plt.subplots(1, 4, figsize=(7.4, 2.4), gridspec_kw=dict(width_ratios=[1, 1, 1, 1]))
    for mu, col, mk in ((1e-4, '#1f5fa8', 'o'), (3e-4, '#E08A1E', '^'), (1e-3, '#00a087', 's')):
        q = [r for r in T if r[0] == mu]; h = half_speed(q); print('half speed', mu, np.round(h, 3), 'slope there', round(mu / h[0], 5))
        lab = rf'$\mu={mu:g}$'
        ax[0].plot([r[1] for r in q], [r[4] / r[3] for r in q], '-', marker=mk, ms=3.5, lw=0.9, color=col, label=lab)
        ax[1].plot([r[2] for r in q], [r[4] / r[3] for r in q], '-', marker=mk, ms=3.5, lw=0.9, color=col)
    ax[0].set_xlabel(r'threshold speed $v$'); ax[1].set_xlabel(r'slope $\mu/v$'); ax[0].set_ylabel('single-crystal nuclei'); ax[1].set_ylabel('single-crystal nuclei')
    for a_ in ax[:2]:
        a_.set_xscale('log'); a_.set_ylim(-.03, 1.05); a_.xaxis.set_minor_formatter(plt.NullFormatter())
    ax[0].set_xticks([.02, .05, .1, .3]); ax[0].set_xticklabels(['0.02', '0.05', '0.1', '0.3']); ax[1].set_xticks([.001, .003, .01]); ax[1].set_xticklabels(['0.001', '0.003', '0.01'])
    ax[1].axvline(0.004, color='#C0392B', lw=0.8, ls='--')
    ax[0].legend(fontsize=5.8, frameon=False, loc='lower left', handlelength=1.3, borderpad=0)
    for a_, k in zip(ax[2:], (3, 9)):
        ro, (r, z, ps, P) = analyse(np.load(fname((1e-3, 0.2, 2)))['snaps'][k])
        a_.scatter(*P.T, c=np.degrees(np.angle(ps)) / 6, cmap='twilight', vmin=-30, vmax=30, s=5 if k == 3 else 0.9, lw=0)
        L_ = min(ro + 8, 201); a_.set_xlim(-L_, L_); a_.set_ylim(-L_, L_); a_.set_aspect('equal'); a_.set_xlabel('x'); a_.set_title(f'threshold at r = {RF[k]}', fontsize=8)
    for a_ in ax:
        a_.xaxis.label.set_size(7.5); a_.yaxis.label.set_size(7.5); a_.tick_params(labelsize=7)
    fig.tight_layout(w_pad=0.6)
    for k, a_ in enumerate(ax):
        a_.text(-0.3, 1.08, 'abcd'[k], transform=a_.transAxes, fontweight='bold', fontsize=10)
    fig.savefig(FIG / 'fig30_front_nucleus.png', dpi=400); plt.close(fig)
    q = np.array(sectors()); bad = q[q[:, 1] < 0.95]
    print('polycrystalline at r_f = 100:', len(bad), ' of these single at 200:', int((bad[:, 2] > 0.95).sum()), ' single at 100 and not at 200:', int(((q[:, 1] > .95) & (q[:, 2] < .95)).sum()), 'of', int((q[:, 1] > .95).sum()))
    for v in sorted(set(q[:, 0])):
        print(v, np.round(q[q[:, 0] == v][:, 1:], 2).tolist())
