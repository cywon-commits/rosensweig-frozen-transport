"""Half radius of the single-crystal verdict on the (eps0, g2) plane, and when the verdict is made (notes 5.42).

Same experiment as script 43 (weak isotropic spot, amplitude 1e-6, rho0 = 3, static disc eps0 (1 - r / R), no noise), now
with the orientation order recorded in time: is a polycrystal formed and then healed, or never formed?
Usage: python 44_spot_map.py run | big | (no argument: tables and figure)
"""
from _common import *
import numpy as np, csv, sys
import scipy.fft as sfft
from scipy.ndimage import gaussian_filter
from scipy.optimize import minimize
from concurrent.futures import ProcessPoolExecutor

DX, A_LAT = np.pi / 4, 4 * np.pi / np.sqrt(3)
RS = (1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.5, 8.0, 10.0)
E0S, G2S = (0.1, 0.15, 0.2, 0.3), (0.7, 1.0, 1.3)
MAP = [(e0, R, g2, 256) for e0 in E0S for g2 in G2S for R in RS]
BIG = [(0.1, R, 1.0, 512) for R in (6.5, 10.0, 14.0, 20.0)] + [(0.1, R, 1.3, 512) for R in (6.5, 10.0, 14.0)]      # the 256 box is too small for these
SEEDS = range(16)
_G = {}


def grids(N):
    if N not in _G:
        KX, KY = np.meshgrid(2 * np.pi * np.fft.fftfreq(N, DX), 2 * np.pi * np.fft.fftfreq(N, DX), indexing='ij')
        xs = np.arange(N) * DX - N * DX / 2; X, Y = np.meshgrid(xs, xs, indexing='ij'); K = np.hypot(KX, KY)
        _G[N] = dict(K=K, R=np.hypot(X, Y), PH=np.exp(6j * np.arctan2(KY, KX)) * (K > 0))
    return _G[N]


def order(u, g):
    sm = lambda a: gaussian_filter(a, 0.75 * A_LAT / DX, mode='wrap')
    z6 = sm(u * sfft.ifft2(g['PH'] * sfft.fft2(u))); ok = np.sqrt(sm(u * u)) > 0.15
    if ok.sum() < 50:
        return np.nan, 0.0
    return float(np.abs((z6[ok] / np.abs(z6[ok])).mean())), float(np.sqrt(ok.sum() * DX * DX / np.pi) / A_LAT)


def one(e0, R, g2, N, seed, rho0=3.0, a0=1e-6, dt=0.5):
    g = grids(N); rng = np.random.default_rng(9000 + seed); Rr = R * A_LAT
    Lk = -(1 - g['K'] ** 2) ** 2; E = np.exp(Lk * dt); Phi = np.where(np.abs(Lk) > 1e-8, (np.exp(Lk * dt) - 1) / np.where(np.abs(Lk) > 1e-8, Lk, 1), dt)
    eps = np.clip(e0 * (1 - g['R'] / Rr), -0.2, None)
    w = rng.standard_normal((256, 256)); w = np.pad(w, (N - 256) // 2) if N > 256 else w                 # same spot in both boxes
    iso = sfft.ifft2(sfft.fft2(np.fft.ifftshift(w)) * (np.abs(g['K'] - 1) < 0.15)).real; iso = np.fft.fftshift(iso)
    iso = np.fft.ifftshift(iso) if False else iso
    env = np.exp(-g['R'] ** 2 / (2 * rho0 ** 2)); iso /= iso.std() * (N / 256); u = a0 * env * iso; uk = sfft.fft2(u)
    T = 30 / e0 + 3 * Rr + 1.3 * np.log(0.03 / a0) / e0; hist = []
    for n in range(int(T / dt)):
        uk = E * uk + Phi * sfft.fft2(eps * u + g2 * u * u - u ** 3); u = sfft.ifft2(uk).real
        if n % 20 == 19 and np.abs(u).max() > 0.2:
            hist.append((n * dt + dt,) + order(u, g))
    return np.array(hist)


def name(c):
    return CACHE / f'spotmap_e{c[0]:g}_R{c[1]:g}_g{c[2]:g}_N{c[3]}.npz'


def cond(c):
    if not name(c).exists():
        np.savez_compressed(name(c), **{f'h{s}': one(*c, s) for s in SEEDS})
    return c


def summary(c):
    """Per seed: final order, lowest order after formation, order at formation (pattern radius first >= R), final pattern radius / R,
    order half-way between formation and the end."""
    Z = np.load(name(c)); out = []
    for s in SEEDS:
        h = Z[f'h{s}'].reshape(-1, 3); h = h[np.isfinite(h[:, 1])]
        if len(h) == 0:
            out.append((np.nan,) * 5); continue
        j = np.argmax(h[:, 2] >= c[1]) if (h[:, 2] >= c[1]).any() else len(h) - 1
        out.append((h[-1, 1], h[j:, 1].min(), h[j, 1], h[-1, 2] / c[1], h[(j + len(h) - 1) // 2, 1]))
    return np.array(out)


def half(xs, ys):
    """Logistic fit in ln R; R at which half of the runs are single (nan if never below half)."""
    x = np.log(np.concatenate([[R] * len(y) for R, y in zip(xs, ys)])); y = np.concatenate(ys).astype(float)
    if y.mean() > 0.85:
        return np.nan
    f = lambda v: np.sum(np.logaddexp(0, -(v[0] - v[1] * x)) * y + np.logaddexp(0, v[0] - v[1] * x) * (1 - y))
    r = min((minimize(f, [b0 * np.median(x), b0], method='Nelder-Mead', options=dict(xatol=1e-6, fatol=1e-9, maxiter=4000)) for b0 in (2, 5, 10)), key=lambda r_: r_.fun)
    return float(np.exp(r.x[0] / r.x[1]))


if __name__ == '__main__':
    if sys.argv[1:] in (['run'], ['big']):
        with ProcessPoolExecutor(2) as ex:
            for c in ex.map(cond, MAP if sys.argv[1] == 'run' else BIG):
                print(c, flush=True)
    if not sys.argv[1:]:
        rows = []; H = {}; S = {}
        xi = lambda e0: 2 / np.sqrt(e0) / A_LAT
        print('single crystals of 16: at formation (pattern radius first >= R) -> at the end.  R/a =', RS)
        for e0 in E0S:
            for g2 in G2S:
                for R in RS:
                    S[(e0, g2, R, 256)] = summary((e0, R, g2, 256))
                fits = [R for R in RS if R * A_LAT * (1 + 0.07 * g2 * g2 / e0) < 95]                                   # the pattern must fit in the 256 box
                nf = [int((S[(e0, g2, R, 256)][:, 2] > 0.95).sum()) for R in RS]; ne = [int((S[(e0, g2, R, 256)][:, 0] > 0.95).sum()) for R in RS]
                use = [R for R in fits if R >= 2]; hf = half(use, [S[(e0, g2, R, 256)][:, 2] > 0.95 for R in use]); he = half(use, [S[(e0, g2, R, 256)][:, 0] > 0.95 for R in use]); H[(e0, g2)] = (hf, he)
                print(f' eps0 {e0} g2 {g2}:', ' '.join(f'{a_}>{b_}' for a_, b_ in zip(nf, ne)), f'| half at formation R = {hf:.2f} a = {hf / xi(e0):.1f} xi, at the end {he:.2f} a = {he / xi(e0):.1f} xi (R <= {max(fits)} a fits)')
        for c in BIG:
            if name(c).exists():
                S[(c[0], c[2], c[1], 512)] = s_ = summary(c)
                print(f' 512 box, eps0 {c[0]} g2 {c[2]} R {c[1]} a ({c[1] / xi(c[0]):.1f} xi): {int((s_[:, 2] > 0.95).sum())}>{int((s_[:, 0] > 0.95).sum())}, median order at formation {np.nanmedian(s_[:, 2]):.2f}, half-way {np.nanmedian(s_[:, 4]):.2f}, end {np.nanmedian(s_[:, 0]):.2f}')
        with open(DATA / 'spot_map.csv', 'w', newline='') as fh:
            w = csv.writer(fh); w.writerow(['box', 'eps0', 'g2', 'R_over_a', 'R_over_xi', 'n_seeds', 'n_single_at_formation', 'n_single_final', 'median_order_at_formation', 'median_order_halfway', 'median_order_final', 'median_pattern_radius_over_R'])
            for (e0, g2, R, n), s_ in S.items():
                w.writerow([n, e0, g2, R, round(R / xi(e0), 2), 16, int((s_[:, 2] > 0.95).sum()), int((s_[:, 0] > 0.95).sum())] + [round(float(np.nanmedian(s_[:, k])), 3) for k in (2, 4, 0, 3)])
        # is the order still rising at the end?  runs that were below 0.95 half-way and above at the end, of those below at formation
        print('healing: of the runs below 0.95 at formation, fraction single at the end; and fraction of those that healed only in the second half of the waiting time')
        for g2 in G2S:
            for e0 in E0S:
                A = np.concatenate([S[(e0, g2, R, 256)] for R in RS if R >= 2 and R * A_LAT * (1 + 0.07 * g2 * g2 / e0) < 95]); bad = A[:, 2] < 0.95; healed = bad & (A[:, 0] > 0.95)
                print(f' g2 {g2} eps0 {e0}: {healed.sum()} of {bad.sum()} healed ({healed.sum() / max(bad.sum(), 1):.2f}); late: {int((healed & (A[:, 4] < 0.95)).sum())}')

        # which combination R eps0^p?  all eps0, g2 = 1 (512 box where the 256 box is too small); and the half radii in units of z_F = k xi^2 = 4 / eps0
        zf = lambda e0: 4 / e0 / A_LAT
        def sets(g2):
            out = []
            for e0 in E0S:
                for R in RS:
                    if R >= 2 and R * A_LAT * (1 + 0.07 * g2 * g2 / e0) < 95:
                        out.append((e0, R, S[(e0, g2, R, 256)][:, 0] > 0.95))
                out += [(e0, c[1], S[(e0, g2, c[1], 512)][:, 0] > 0.95) for c in BIG if c[0] == e0 and c[2] == g2 and (e0, g2, c[1], 512) in S]
            return out
        def nll(g2, p_):
            D = sets(g2); x = np.concatenate([[np.log(R * A_LAT) + p_ * np.log(e0)] * len(y) for e0, R, y in D]); y = np.concatenate([y for _, _, y in D]).astype(float)
            f = lambda v: np.sum(np.logaddexp(0, -(v[0] - v[1] * x)) * y + np.logaddexp(0, v[0] - v[1] * x) * (1 - y))
            r = min((minimize(f, [b0 * np.median(x), b0], method='Nelder-Mead', options=dict(xatol=1e-6, fatol=1e-9, maxiter=4000)) for b0 in (2, 5, 10)), key=lambda r_: r_.fun); return r.fun, np.exp(r.x[0] / r.x[1])
        ps = np.linspace(0, 2, 21)
        for g2 in (1.0, 1.3):
            nl = [nll(g2, p_)[0] for p_ in ps]; j = int(np.argmin(nl)); inside = ps[np.array(nl) < nl[j] + 2]
            print(f'g2 {g2}: verdict ~ R eps0^p, p = {ps[j]:.1f} (within 2 of the best nll: {inside.min():.1f} to {inside.max():.1f}); nll at p = 0.5: {nll(g2, 0.5)[0]:.1f}, at p = 1: {nll(g2, 1.0)[0]:.1f}; half at R eps0 = {nll(g2, 1.0)[1]:.1f}, i.e. R = {nll(g2, 1.0)[1] / 4:.2f} k xi^2')
        print('half radius at the end, in units of k xi^2 = 4 / eps0:')
        for g2 in G2S:
            row = []
            for e0 in E0S:
                D = [d for d in sets(g2) if d[0] == e0]; h = half([d[1] for d in D], [d[2] for d in D]); row.append(round(h / zf(e0), 2))
            print(f' g2 {g2}: eps0 = {E0S}: {row}')

        xi = zf
        fig, ax = plt.subplots(1, 3, figsize=(7.4, 2.4)); cols = {0.1: '#9ecae1', 0.15: '#6baed6', 0.2: '#2171b5', 0.3: '#08306b'}; mks = {0.7: 's', 1.0: 'o', 1.3: '^'}
        ok = lambda e0, g2, R: R >= 2 and R * A_LAT * (1 + 0.07 * g2 * g2 / e0) < 95
        for e0 in E0S:
            for g2 in G2S:
                Rr = [R for R in RS if ok(e0, g2, R)]; x = [R / xi(e0) for R in Rr]
                ax[0].plot(x, [np.nanmedian(S[(e0, g2, R, 256)][:, 2]) for R in Rr], '-', marker=mks[g2], ms=3, lw=0.8, color=cols[e0], mfc='none' if g2 != 1 else cols[e0], label=rf'$\varepsilon_0={e0:g}$' if g2 == 1 else None)
            b = [(c[1] / xi(e0), np.nanmedian(S[(c[0], c[2], c[1], 512)][:, 2])) for c in BIG if c[0] == e0 and c[2] == 1.0 and (c[0], c[2], c[1], 512) in S]
            if b:
                ax[0].plot(*zip(*b), ':', marker='o', ms=3, lw=0.8, color=cols[e0])
        for g2, col in zip(G2S, ('#E08A1E', '#2171b5', '#c0392b')):
            for e0 in E0S:
                D = [d for d in sets(g2) if d[0] == e0]
                ax[1].plot([d[1] / xi(e0) for d in D], [d[2].mean() for d in D], '-', marker=mks[g2], ms=3, lw=0.8, color=col, alpha=0.45 + 0.55 * (e0 == 0.2), label=rf'$g_2={g2:g}$' if e0 == 0.2 else None)
            A = [np.concatenate([S[(e0, g2, R, 256)] for R in RS if ok(e0, g2, R)]) for e0 in E0S]
            ax[2].plot(E0S, [((a_[:, 2] < 0.95) & (a_[:, 0] > 0.95)).sum() / max((a_[:, 2] < 0.95).sum(), 1) for a_ in A], '-', marker=mks[g2], ms=3.5, lw=1, color=col, label=rf'$g_2={g2:g}$')
        ax[0].set_xlabel(r'disc radius $R/k\xi^2$'); ax[0].set_ylabel('order at formation'); ax[1].set_xlabel(r'disc radius $R/k\xi^2$'); ax[1].set_ylabel('single-crystal fraction')
        ax[2].set_xlabel(r'$\varepsilon_0$'); ax[2].set_ylabel('healed fraction'); ax[2].set_xticks(E0S); ax[2].set_xticklabels(['0.1', '0.15', '0.2', '0.3'])
        for k, a_ in enumerate(ax):
            if k < 2:
                a_.set_xscale('log'); a_.set_xticks([0.5, 1, 2, 5]); a_.set_xticklabels(['0.5', '1', '2', '5']); a_.minorticks_off()
            a_.set_ylim(-0.03, 1.03); a_.xaxis.label.set_size(8); a_.yaxis.label.set_size(8); a_.tick_params(labelsize=7); a_.text(-0.26, 1.05, 'abc'[k], transform=a_.transAxes, fontweight='bold', fontsize=10)
        ax[0].legend(fontsize=6.5, frameon=False, loc='lower left'); ax[1].legend(fontsize=6.5, frameon=False, loc='lower left'); ax[2].legend(fontsize=6.5, frameon=False, loc='upper right')
        fig.tight_layout(); fig.savefig(FIG / 'fig41_spot_map.png', dpi=400); plt.close(fig)
