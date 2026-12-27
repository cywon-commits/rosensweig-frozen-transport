"""From the static disc to the ramp, one change at a time (notes 5.45): which difference moves the constant
C = R_half / k xi^2 from 1.8 (one spot, static disc) to about 1 (noise, growing disc)?

Arms (g2 = 1):
  static-field : static disc eps0 (1 - r / R), no later noise, white initial field over the whole box instead of one spot
  grow-spot    : disc of the ramp, eps = mu t - (mu / v) r from t = 0, one isotropic spot (rho0 = 3) at the centre, no noise;
                 the amplitude is tuned per condition so that eps_j is that of the noisy ramp (script 45)
  freeze       : noisy ramp of script 45 up to nucleation (max|u| = 0.3), then the threshold stops and the noise is switched off
  quiet        : the same up to nucleation, then the ramp goes on without noise
  ramp         : the same with noise to the end (script 45 again, with the seeds of `freeze` and `quiet`)
Verdict, the same in all arms: order > 0.95 when the pattern radius first reaches 1.5 R_u (or at the end if it never does).
Usage: python 47_disc_to_ramp.py run | (no argument: table and figure)
"""
from _common import *
import numpy as np, csv, sys, importlib.util
from pathlib import Path
import scipy.fft as sfft
from concurrent.futures import ProcessPoolExecutor
from frt import sh


def _load(name, f):
    sp = importlib.util.spec_from_file_location(name, Path(__file__).with_name(f)); m = importlib.util.module_from_spec(sp); sp.loader.exec_module(m); return m


s44, s45 = _load('s44', '44_spot_map.py'), _load('s45', '45_ramp_fresnel_test.py')
N, DX, A_LAT, MU = 512, np.pi / 4, 4 * np.pi / np.sqrt(3), 1e-3
VS, RS, NS = (0.05, 0.08, 0.12, 0.18, 0.27, 0.4), (2.5, 3.5, 5.0, 6.5, 8.0), 24
JOBS = [('static-field', 0.2, R) for R in RS] + [('grow-spot', MU, v) for v in VS] + [('branch', MU, v) for v in VS]


def ops(dt):
    KX, KY = sh.wavenumbers(N, DX); K2 = (KX ** 2 + KY ** 2).astype(np.float32); Lk = -(1 - K2) ** 2; xs = np.arange(N) * DX - N * DX / 2
    return K2, np.exp(Lk * dt).astype(np.float32), np.where(np.abs(Lk) > 1e-8, (np.exp(Lk * dt) - 1) / np.where(np.abs(Lk) > 1e-8, Lk, 1), dt).astype(np.float32), np.hypot(xs[:, None], xs[None]).astype(np.float32)


def evolve(u, eps_of, rng, namp, Ru_of, nmax, dt=0.5, ec_of=None, stop_at_nuc=False):
    """Returns (eps_j, R_u, order, radius, field and step at nucleation)."""
    _, E, Phi, _ = ops(dt); uk = sfft.rfft2(u); ej = np.nan; Ru = np.nan; res = (np.nan, np.nan)
    for n in range(nmax):
        eps = eps_of(n); uk = E * uk + Phi * sfft.rfft2(eps * u + u * u - u * u * u); u = sfft.irfft2(uk, s=(N, N)).astype(np.float32)
        if namp:
            u = u + namp * rng.standard_normal((N, N)).astype(np.float32); uk = sfft.rfft2(u)
        if n % 20 == 19:
            if np.isnan(Ru):
                if np.abs(u).max() > 0.3:
                    ej = ec_of(n); Ru = Ru_of(ej)
                    if stop_at_nuc:
                        return ej, Ru, u, n + 1
            else:
                res = s45.order(u)
                if res[1] >= min(1.5 * Ru, 22.0):
                    break
    return ej, Ru, res[0], res[1]


def spot(seed, rho0=3.0):
    K2, _, _, R = ops(0.5); rng = np.random.default_rng(9000 + seed); w = np.pad(rng.standard_normal((256, 256)), (N - 256) // 2)
    iso = sfft.irfft2(sfft.rfft2(w) * (np.abs(np.sqrt(K2) - 1) < 0.15), s=(N, N)); iso /= iso.std() * 2
    return (np.exp(-R ** 2 / (2 * rho0 ** 2)) * iso).astype(np.float32)


def job(j):
    arm, p, x = j; f = CACHE / f'd2r_{arm}_{p:g}_{x:g}.npy'
    if f.exists():
        return j
    _, _, _, R = ops(0.5); out = []; dt = 0.5
    if arm == 'static-field':
        eps = np.clip(p * (1 - R / (x * A_LAT)), -0.2, None).astype(np.float32); K2 = ops(dt)[0]
        for s in range(NS):
            w = np.random.default_rng([77, s]).standard_normal((N, N)); u = sfft.irfft2(sfft.rfft2(w) * (np.abs(np.sqrt(K2) - 1) < 0.15), s=(N, N)); u = (1e-6 * u / u.std()).astype(np.float32)
            out.append(evolve(u, lambda n: eps, None, 0, lambda e: x, int((30 / p + 3 * x * A_LAT + 13.4 / p) / dt), ec_of=lambda n: p))
    if arm == 'grow-spot':
        eps_of = lambda n: np.clip(p * n * dt - (p / x) * R, -0.2, 0.3).astype(np.float32); ec = lambda n: p * n * dt; ru = lambda e: x * e / p / A_LAT
        tgt = np.nanmedian(np.load(CACHE / f'rampfres_mu{p:g}_v{x:g}.npy')[:, 3]); lo, hi = -45.0, np.log(0.02)
        for _ in range(9):                                                                         # bisection on ln(amplitude), three seeds
            la = (lo + hi) / 2; e = [evolve(np.float32(np.exp(la)) * spot(s), eps_of, None, 0, ru, int(0.3 / p / dt), ec_of=ec, stop_at_nuc=True)[0] for s in range(3)]; e = np.median(np.nan_to_num(e, nan=0.3))
            lo, hi = (la, hi) if e > tgt else (lo, la)
        la = (lo + hi) / 2
        for s in range(NS):
            out.append(evolve(np.float32(np.exp(la)) * spot(s), eps_of, None, 0, ru, int(0.3 / p / dt) + 600, ec_of=ec))
    if arm == 'branch':
        start = -0.05; F = 1e-10; namp = np.float32(np.sqrt(2 * F * dt) / DX); eps_of = lambda n: np.clip(start + p * n * dt - (p / x) * R, -0.2, 0.3).astype(np.float32); ec = lambda n: start + p * n * dt; ru = lambda e: x * e / p / A_LAT
        for s in range(NS):
            rng = np.random.default_rng([int(p * 1e6), int(round(x * 1e3)), 100 + s]); u = (namp * rng.standard_normal((N, N))).astype(np.float32); nm = int(0.35 / p / dt) + 600
            r = evolve(u, eps_of, rng, namp, ru, nm, ec_of=ec, stop_at_nuc=True)
            if len(r) == 4 and np.ndim(r[2]) == 2:
                ej, Ru, u0, n0 = r; fz = eps_of(n0)
                g = lambda ef, nz, rg: evolve(u0.copy(), ef, rg, nz, lambda e: Ru, nm, ec_of=lambda n: ej)[2:]
                a_ = g(lambda n: fz, 0, None); b_ = g(lambda n: eps_of(n + n0), 0, None); c_ = g(lambda n: eps_of(n + n0), namp, rng)
                out.append((ej, Ru) + a_ + b_ + c_)
            else:
                out.append((np.nan,) * 8)
    np.save(f, np.array(out, float)); return j


if __name__ == '__main__':
    if sys.argv[1:] == ['run']:
        with ProcessPoolExecutor(2) as ex:
            for j in ex.map(job, JOBS):
                print(j, flush=True)
    if not sys.argv[1:]:
        def static_spot(R):
            Z = np.load(s44.name((0.2, R, 1.0, 256))); o = []
            for s in s44.SEEDS:
                h = Z[f'h{s}'].reshape(-1, 3); h = h[np.isfinite(h[:, 1])]; j = np.argmax(h[:, 2] >= 1.5 * R) if (h[:, 2] >= 1.5 * R).any() else len(h) - 1; o.append(h[j, 1])
            return np.array(o)
        ld = lambda a_, p, x: np.load(CACHE / f'd2r_{a_}_{p:g}_{x:g}.npy')
        ARMS = {'static, spot': [(R, np.full(16, R * A_LAT * 0.2 / 4), static_spot(R)) for R in (2.5, 3.0, 4.0, 5.0, 6.5, 8.0)],
                'static, field': [(R, np.full(NS, R * A_LAT * 0.2 / 4), ld('static-field', 0.2, R)[:, 2]) for R in RS],
                'growing, spot': [(v, v * ld('grow-spot', MU, v)[:, 0] ** 2 / 4 / MU, ld('grow-spot', MU, v)[:, 2]) for v in VS]}
        B = {v: ld('branch', MU, v) for v in VS}
        for k, lab in enumerate(('noise, then frozen', 'noise, then quiet', 'noise throughout')):
            ARMS[lab] = [(v, v * B[v][:, 0] ** 2 / 4 / MU, B[v][:, 2 + 2 * k]) for v in VS]
        rows = []; HALF = {}
        for lab, cs in ARMS.items():
            X = np.concatenate([c[1] for c in cs]); O = np.concatenate([c[2] for c in cs]); ok = np.isfinite(X) & np.isfinite(O); HALF[lab] = s45.half(X[ok], (O[ok] > 0.95).astype(float))
            print(f'{lab:20s}', ' '.join(f'{c[0]:g}:{int((c[2] > 0.95).sum())}/{int(np.isfinite(c[2]).sum())}' for c in cs), '| half at R/k xi^2 = %.2f (%.2f-%.2f)' % HALF[lab])
            rows += [[lab, c[0], round(float(np.nanmedian(c[1])), 3), int(np.isfinite(c[2]).sum()), int((c[2] > 0.95).sum()), round(float(np.nanmedian(c[2])), 3)] for c in cs]
        with open(DATA / 'disc_to_ramp.csv', 'w', newline='') as fh:
            w = csv.writer(fh); w.writerow(['arm', 'R_over_a (static) or v (growing)', 'median_R_over_kxi2', 'n_runs', 'n_single_crystal', 'median_order']); w.writerows(rows)
        A = np.concatenate([B[v] for v in VS]); A = A[np.isfinite(A).all(1)]; S = A[:, [2, 4, 6]] > 0.95
        for i, j, lab in ((0, 1, 'frozen vs quiet (growth after nucleation)'), (1, 2, 'quiet vs noise (noise after nucleation)')):
            print(f'paired, {lab}: same verdict {int((S[:, i] == S[:, j]).sum())} of {len(S)}; only first single {int((S[:, i] & ~S[:, j]).sum())}, only second {int((~S[:, i] & S[:, j]).sum())}')
        print('eps_j medians, spot / noise:', [(v, round(float(np.nanmedian(ld('grow-spot', MU, v)[:, 0])), 3), round(float(np.nanmedian(B[v][:, 0])), 3)) for v in VS])

        fig, ax = plt.subplots(1, 2, figsize=(6.2, 2.6)); sty = {'static, spot': ('#08519c', 'o', '-'), 'static, field': ('#08519c', 'o', '--'), 'growing, spot': ('#E08A1E', 's', '-'), 'noise throughout': ('#c0392b', '^', '-')}
        for lab, (col, mk, ls) in sty.items():
            ax[0].plot([np.nanmedian(c[1]) for c in ARMS[lab]], [np.nanmean(c[2] > 0.95) for c in ARMS[lab]], ls, marker=mk, ms=3.5, lw=1, color=col, mfc='none' if ls == '--' else col, label={'noise throughout': 'growing, noise'}.get(lab, lab))
        ax[0].set_xscale('log'); ax[0].set_xticks([0.5, 1, 2, 3]); ax[0].set_xticklabels(['0.5', '1', '2', '3']); ax[0].minorticks_off(); ax[0].set_ylim(-0.03, 1.03)
        ax[0].set_xlabel(r'disc radius at nucleation $R/k\xi^2$'); ax[0].set_ylabel('single-crystal fraction'); ax[0].legend(fontsize=6.5, frameon=False, loc='lower left')
        T = list(csv.DictReader(open(DATA / 'source_radius.csv'))); pc = {0.1: '#9ecae1', 0.15: '#6baed6', 0.2: '#2171b5', 0.3: '#08306b'}; pm = {0.1: 'v', 0.15: 'D', 0.2: 'o', 0.3: 's'}; seen = set()
        for t in T:
            e0 = float(t['eps0']); h, lo, hi = (float(t[k]) for k in ('R_half/a', 'lo', 'hi'))
            ax[1].errorbar(float(t['rho_m']) / A_LAT, h, yerr=[[h - lo], [hi - h]], fmt=pm[e0], ms=4, lw=0.8, color=pc[e0], label=None if e0 in seen else rf'$\varepsilon_0={e0:g}$'); seen.add(e0)
        ax[1].set_xlabel(r'source radius $\rho_m/a$'); ax[1].set_ylabel(r'half radius $R_{1/2}/a$'); ax[1].set_ylim(0, 13); ax[1].set_xlim(0.1, 0.6); ax[1].legend(fontsize=6.5, frameon=False, loc='upper right')
        for k, a_ in enumerate(ax):
            a_.xaxis.label.set_size(8); a_.yaxis.label.set_size(8); a_.tick_params(labelsize=7); a_.text(-0.2, 1.05, 'ab'[k], transform=a_.transAxes, fontweight='bold', fontsize=10)
        fig.tight_layout(); fig.savefig(FIG / 'fig43_disc_to_ramp.png', dpi=400); plt.close(fig)
