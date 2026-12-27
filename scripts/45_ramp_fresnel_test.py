"""Test in the ramp of the criterion found in the static disc (notes 5.43):  v eps_j^2 / (4 mu) = C, C = 1.8 for g2 = 1,
i.e. a threshold speed v_c = 4 C mu / eps_j^2 that depends on the ramp rate only through a logarithm.

Unseeded ramp eps = -0.05 + mu t - (mu / v) r (clipped to [-0.2, 0.3]), noise F = 1e-10, g2 = 1, 512^2 box, mu = 1e-3, 3e-4,
1e-4, six speeds, 20 seeds that are independent between conditions.  Verdict: sixfold orientation order of the pattern when
its radius first reaches 1.5 R_u (R_u = v eps_j / mu of that run; at most 22 a).
Usage: python 45_ramp_fresnel_test.py run | (no argument: table and figure)
"""
from _common import *
import numpy as np, csv, sys
import scipy.fft as sfft
from scipy.ndimage import gaussian_filter
from scipy.optimize import minimize
from concurrent.futures import ProcessPoolExecutor
from frt import sh

N, DX, A_LAT = 512, np.pi / 4, 4 * np.pi / np.sqrt(3)
MUS, VS, NSEED = (1e-3, 3e-4, 1e-4), (0.05, 0.08, 0.12, 0.18, 0.27, 0.4), 20
COND = [(mu, v) for mu in MUS for v in VS]
C_STATIC = 1.83
_G = {}


def order(u):
    if not _G:
        KX, KY = np.meshgrid(2 * np.pi * np.fft.fftfreq(N, DX), 2 * np.pi * np.fft.fftfreq(N, DX), indexing='ij'); _G['PH'] = np.exp(6j * np.arctan2(KY, KX)) * (np.hypot(KX, KY) > 0)
    u = u.astype(np.float64); sm = lambda a: gaussian_filter(a, 0.75 * A_LAT / DX, mode='wrap')
    z6 = sm(u * sfft.ifft2(_G['PH'] * sfft.fft2(u))); ok = np.sqrt(sm(u * u)) > 0.15
    if ok.sum() < 50:
        return np.nan, 0.0
    return float(np.abs((z6[ok] / np.abs(z6[ok])).mean())), float(np.sqrt(ok.sum() * DX * DX / np.pi) / A_LAT)


def one(mu, v, seed, g2=1.0, F=1e-10, dt=0.5, start=-0.05, floor=-0.2, emax=0.3):
    rng = np.random.default_rng([int(round(mu * 1e6)), int(round(v * 1e3)), seed]); KX, KY = sh.wavenumbers(N, DX)
    K2 = (KX ** 2 + KY ** 2).astype(np.float32); Lk = -(1 - K2) ** 2; E = np.exp(Lk * dt).astype(np.float32)
    Phi = np.where(np.abs(Lk) > 1e-8, (np.exp(Lk * dt) - 1) / np.where(np.abs(Lk) > 1e-8, Lk, 1), dt).astype(np.float32)
    xs = np.arange(N) * DX - N * DX / 2; R = np.hypot(xs[:, None], xs[None]).astype(np.float32)
    namp = np.float32(np.sqrt(2 * F * dt) / DX); u = (namp * rng.standard_normal((N, N))).astype(np.float32); uk = sfft.rfft2(u)
    ej = np.nan; target = np.inf; n = 0; nmax = int((emax - start) / mu / dt); res = (np.nan, np.nan, np.nan)
    while n < nmax:
        t = n * dt; n += 1; ec = start + mu * t
        eps = np.clip(ec - (mu / v) * R, floor, emax).astype(np.float32)
        uk = E * uk + Phi * sfft.rfft2(eps * u + g2 * u * u - u * u * u); u = sfft.irfft2(uk, s=(N, N)).astype(np.float32)
        u = u + namp * rng.standard_normal((N, N)).astype(np.float32); uk = sfft.rfft2(u)
        if n % 20 == 0:
            if np.isnan(ej):
                if np.abs(u).max() > 0.3:
                    ej = ec; target = min(1.5 * v * ej / mu / A_LAT, 22.0)
            else:
                o, rad = order(u); res = (o, rad, ec)
                if rad >= target:
                    break
    return [mu, v, seed, ej, v * ej / mu / A_LAT, res[0], res[1], res[2]]


def cond(c):
    f = CACHE / f'rampfres_mu{c[0]:g}_v{c[1]:g}.npy'
    if not f.exists():
        np.save(f, np.array([one(*c, s) for s in range(NSEED)], float))
    return c


def half(x, y):
    """Logistic fit in ln x: the value of x at which half of the runs are single, with a bootstrap interval."""
    def fit(x, y):
        lx = np.log(x); f = lambda p: np.sum(np.logaddexp(0, -(p[0] - p[1] * lx)) * y + np.logaddexp(0, p[0] - p[1] * lx) * (1 - y)) + 1e-3 * p[1] ** 2
        r = min((minimize(f, [b0 * np.median(lx), b0], method='Nelder-Mead', options=dict(xatol=1e-6, fatol=1e-9, maxiter=4000)) for b0 in (2, 5)), key=lambda r_: r_.fun); return np.exp(r.x[0] / r.x[1])
    rng = np.random.default_rng(0); bs = [fit(x[i], y[i]) for i in (rng.integers(0, len(x), len(x)) for _ in range(300))]
    return fit(x, y), np.percentile(bs, 2.5), np.percentile(bs, 97.5)


if __name__ == '__main__':
    if sys.argv[1:] == ['run']:
        with ProcessPoolExecutor(2) as ex:
            for c in ex.map(cond, sorted(COND, key=lambda c: -c[0])):
                print(c, flush=True)
    if not sys.argv[1:]:
        D = {c: np.load(CACHE / f'rampfres_mu{c[0]:g}_v{c[1]:g}.npy') for c in COND if (CACHE / f'rampfres_mu{c[0]:g}_v{c[1]:g}.npy').exists()}
        with open(DATA / 'ramp_fresnel_test.csv', 'w', newline='') as fh:
            w = csv.writer(fh); w.writerow(['mu', 'v', 'n_runs', 'n_single_crystal', 'median_eps_jump', 'median_Ru_over_a', 'median_v_epsj2_over_4mu', 'median_pattern_radius_at_verdict_over_a'])
            for (mu, v), a_ in D.items():
                ok = np.isfinite(a_[:, 5]); w.writerow([mu, v, int(ok.sum()), int((a_[ok, 5] > 0.95).sum()), round(float(np.nanmedian(a_[:, 3])), 4), round(float(np.nanmedian(a_[:, 4])), 2),
                                                         round(float(np.nanmedian(v * a_[:, 3] ** 2 / 4 / mu)), 2), round(float(np.nanmedian(a_[:, 6])), 1)])
        print('single crystals / runs with a verdict; v =', VS)
        H = {}
        for mu in [m for m in MUS if any((m, v) in D for v in VS)]:
            A = np.concatenate([D[(mu, v)] for v in VS if (mu, v) in D]); A = A[np.isfinite(A[:, 5])]; y = (A[:, 5] > 0.95).astype(float); X = A[:, 1] * A[:, 3] ** 2 / 4 / mu
            print(f' mu {mu:g}:', [f"{int((D[(mu, v)][:, 5] > 0.95).sum())}/{int(np.isfinite(D[(mu, v)][:, 5]).sum())}" for v in VS if (mu, v) in D],
                  f'eps_j {np.median(A[:, 3]):.3f} (L\' = eps_j^2/mu = {np.median(A[:, 3] ** 2 / mu):.0f})')
            if 0.1 < y.mean() < 0.9:
                H[mu] = (half(A[:, 1], y), half(X, y), np.median(A[:, 3]))
                print(f'   half single at v = {H[mu][0][0]:.3f} ({H[mu][0][1]:.3f}-{H[mu][0][2]:.3f}); at v eps_j^2 / 4 mu = {H[mu][1][0]:.2f} ({H[mu][1][1]:.2f}-{H[mu][1][2]:.2f}); prediction with C = {C_STATIC}: v_c = {4 * C_STATIC * mu / H[mu][2] ** 2:.3f}')
        # exponents: verdict ~ v eps_j^p / mu^q over all runs
        A = np.concatenate(list(D.values())); A = A[np.isfinite(A[:, 5])]; y = (A[:, 5] > 0.95).astype(float)
        def nll(p, q):
            lx = np.log(A[:, 1]) + p * np.log(A[:, 3]) - q * np.log(A[:, 0]); f = lambda v_: np.sum(np.logaddexp(0, -(v_[0] - v_[1] * lx)) * y + np.logaddexp(0, v_[0] - v_[1] * lx) * (1 - y))
            return min(minimize(f, [b0 * np.median(lx), b0], method='Nelder-Mead', options=dict(xatol=1e-6, fatol=1e-9, maxiter=4000)).fun for b0 in (2, 5))
        print('negative log-likelihood of the verdict against one variable (all mu):')
        for lab, p, q in (('v', 0, 0), ('v / mu^(1/4)', 0, 0.25), ('R_u / xi = v eps_j^1.5 / 2 mu', 1.5, 1), ('v eps_j^2 / 4 mu', 2, 1), ('R_u = v eps_j / mu', 1, 1)):
            print(f'  {lab:30s} {nll(p, q):.1f}')

        fig, ax = plt.subplots(1, 2, figsize=(5.4, 2.5)); cols = dict(zip(MUS, ('#08306b', '#4292c6', '#9ecae1')))
        for mu in [m for m in MUS if any((m, v) in D for v in VS)]:
            vs = [v for v in VS if (mu, v) in D]; fr = [np.mean(D[(mu, v)][np.isfinite(D[(mu, v)][:, 5]), 5] > 0.95) for v in vs]
            lab = rf'$\mu=10^{{{int(np.log10(mu))}}}$' if abs(np.log10(mu) % 1) < 1e-9 else r'$\mu=3\times10^{-4}$'
            ax[0].plot(vs, fr, '-o', ms=3, lw=1, color=cols[mu], label=lab)
            ax[1].plot([np.nanmedian(v * D[(mu, v)][:, 3] ** 2 / 4 / mu) for v in vs], fr, '-o', ms=3, lw=1, color=cols[mu])
        ax[1].axvline(C_STATIC, color='0.5', lw=0.8, ls='--'); ax[1].text(C_STATIC * 1.08, 0.9, 'static disc', fontsize=6.5, color='0.35')
        ax[0].set_xlabel(r'threshold speed $v$'); ax[1].set_xlabel(r'$v\,\varepsilon_j^2/4\mu$  ($=R_u/k\xi^2$)')
        for k, a_ in enumerate(ax):
            a_.set_xscale('log'); a_.minorticks_off(); a_.set_ylim(-0.03, 1.03); a_.set_ylabel('single-crystal fraction'); a_.xaxis.label.set_size(8); a_.yaxis.label.set_size(8); a_.tick_params(labelsize=7)
            a_.text(-0.24, 1.05, 'ab'[k], transform=a_.transAxes, fontweight='bold', fontsize=10)
        ax[0].set_xticks([0.05, 0.1, 0.2, 0.4]); ax[0].set_xticklabels(['0.05', '0.1', '0.2', '0.4']); ax[1].set_xticks([0.5, 1, 2, 3]); ax[1].set_xticklabels(['0.5', '1', '2', '3']); ax[1].set_xlim(0.42, 3.6)
        ax[0].legend(fontsize=6.5, frameon=False, loc='lower left'); fig.tight_layout(); fig.savefig(FIG / 'fig42_ramp_fresnel_test.png', dpi=400); plt.close(fig)
