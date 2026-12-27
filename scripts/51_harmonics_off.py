"""Where does k enter the threshold law: the paraxial term or the non-resonant harmonics?  (notes 5.48)

The quadratic term also drives waves at |k| = 0, sqrt3, 2 (damping 1, 4, 9).  Eliminating them changes the cubic self-coupling of
a wave from -3 to -3 + 4 g2^2 (1 + 1 / 18) (k = 1): not small, and not contained in the k-free amplitude equations.
Here the damping is raised to 30 away from the ring, which removes this effect and leaves the amplitude equations and the
paraxial term as they are; then the scan of script 48 at constant e = eps0 / g2^2 = 0.2 is repeated.
Usage: python 51_harmonics_off.py run | eps | (no argument: table)
"""
from _common import *
import numpy as np, sys, importlib.util
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from frt import sh

sp = importlib.util.spec_from_file_location('s48', Path(__file__).with_name('48_threshold_law.py')); s48 = importlib.util.module_from_spec(sp); sp.loader.exec_module(s48)
N, DX, A_LAT, E, XS, NS = s48.N, s48.DX, s48.A_LAT, s48.E, (1.3, 1.7, 2.1, 2.6, 3.2, 4.0), 24
G2S = (0.7, 1.0, 1.4)


def ops_off(dt, D_off=30.0):
    KX, KY = sh.wavenumbers(N, DX); K2 = (KX ** 2 + KY ** 2).astype(np.float32); q = np.abs(np.sqrt(K2) - 1); f = 1 / (1 + np.exp(-(q - 0.5) / 0.03))
    Lk = -((1 - K2) ** 2 * (1 - f) + np.maximum((1 - K2) ** 2, D_off) * f); xs = np.arange(N) * DX - N * DX / 2
    return K2, np.exp(Lk * dt).astype(np.float32), np.where(np.abs(Lk) > 1e-8, (np.exp(Lk * dt) - 1) / np.where(np.abs(Lk) > 1e-8, Lk, 1), dt).astype(np.float32), np.hypot(xs[:, None], xs[None]).astype(np.float32)


name = lambda g, x: CACHE / f'harmoff_g{g:g}_x{x:g}.npy'


def job(c):
    g, x = c
    if not name(g, x).exists():
        s48.s47.ops = ops_off; e0 = E * g * g; np.save(name(g, x), np.array([s48.s45.order(s48.run(e0, g, x / np.sqrt(e0), s)[0]) for s in range(NS)]))
    return c


EPS = [(e0, x) for x in (1.3, 1.7, 2.1, 2.6, 3.2, 4.0, 5.0) for e0 in (0.1, 0.4)]            # g2 = 1, harmonics off: the function F(e) itself
ename = lambda e0, x: CACHE / f'harmoff_eps{e0:g}_x{x:g}.npy'


def ejob(c):
    if not ename(*c).exists():
        s48.s47.ops = ops_off; np.save(ename(*c), np.array([s48.s45.order(s48.run(c[0], 1.0, c[1] / np.sqrt(c[0]), s)[0]) for s in range(NS)]))
    return c


if __name__ == '__main__':
    if sys.argv[1:] == ['run']:
        with ProcessPoolExecutor(2) as ex:
            for c in ex.map(job, [(g, x) for x in XS for g in G2S]):
                print(c, flush=True)
    if sys.argv[1:] == ['eps']:
        with ProcessPoolExecutor(2) as ex:
            for c in ex.map(ejob, EPS):
                print(c, flush=True)
    if not sys.argv[1:]:
        import csv
        from scipy.optimize import minimize
        n = lambda a: int((a[:, 0] > 0.95).sum()); rows = []

        def half(groups, ceil=True):
            """groups: list of (x, verdicts); P = c / (1 + (x / x_half)^b).  Returns x_half, c, nll."""
            x = np.concatenate([[g[0]] * len(g[1]) for g in groups]); y = np.concatenate([g[1] for g in groups]).astype(float)
            def f(v):
                P = np.clip((1 / (1 + np.exp(-v[2])) if ceil else 1) / (1 + np.exp(-np.clip(v[1] * (v[0] - np.log(x)), -50, 50))), 1e-9, 1 - 1e-9); return -np.sum(y * np.log(P) + (1 - y) * np.log(1 - P))
            r = min((minimize(f, [v0, 5, 3], method='Nelder-Mead', options=dict(maxiter=5000)) for v0 in (0.7, 1.2)), key=lambda r: r.fun); return np.exp(r.x[0]), 1 / (1 + np.exp(-r.x[2])), r.fun

        def boot(groups, nb=200):
            rng = np.random.default_rng(0); m = len(groups[0][1]); return np.percentile([half([(x, v[i]) for x, v in groups])[0] for i in (rng.integers(0, m, m) for _ in range(nb))], [2.5, 97.5])
        sh_on = lambda g: [(x, np.load(CACHE / f'law_const_{E * g * g:g}_{g:g}_{x / np.sqrt(E * g * g):g}.npy')[:, 0] > 0.95) for x in s48.XS]
        off = lambda g: [(x, np.load(name(g, x))[:, 0] > 0.95) for x in XS]; effs = lambda e0: [(x, np.load(ename(e0, x))[:, 0] > 0.95) for e, x in EPS if e == e0] if e0 != 0.2 else off(1.0)
        print('half value of R sqrt(eps0) / a, and ceiling, at e = 0.2')
        H = {}
        for lab, G, fn in (('Swift-Hohenberg', s48.G2C, sh_on), ('harmonics off', G2S, off)):
            for g in G:
                d = fn(g); h = half(d); H[lab, g] = (h[0], *boot(d)); print(f'  {lab}, g2 {g}: {[int(v.sum()) for _, v in d]} half {h[0]:.2f} ({H[lab, g][1]:.2f}-{H[lab, g][2]:.2f}), ceiling {h[1]:.2f}'); rows += [[lab, round(E * g * g, 4), g, x, int(v.sum())] for x, v in d]
        # one common curve against one curve per g2 (harmonics off): the k-free prediction
        com = half([p for g in G2S for p in off(g)])[2]; sep = sum(half(off(g))[2] for g in G2S); print(f'  harmonics off: nll of one curve {com:.1f}, of three curves {sep:.1f} (6 more parameters)')
        F0 = np.mean([H['harmonics off', g][0] for g in G2S]); c1 = minimize(lambda c: sum((H['Swift-Hohenberg', g][0] - F0 * (1 - c[0] * g * g)) ** 2 for g in s48.G2C), [0.2]).x[0]
        print(f'  R sqrt(eps0) = {F0:.2f} a (1 - c g2^2), c = {c1:.3f}:', {g: (round(F0 * (1 - c1 * g * g), 2), round(H['Swift-Hohenberg', g][0], 2)) for g in s48.G2C}, '(formula, measured)')
        com = half([p for g in G2S for p in sh_on(g)])[2]; sep = sum(half(sh_on(g))[2] for g in G2S); print(f'  Swift-Hohenberg, same g2: one curve {com:.1f}, three {sep:.1f}')
        print('harmonics off, g2 = 1: F(e)'); FE = {}
        for e0 in (0.1, 0.2, 0.4):
            d = effs(e0); h = half(d); FE[e0] = (h[0], *boot(d)); print(f'  eps0 {e0}: x = {[x for x, _ in d]} {[int(v.sum()) for _, v in d]} half R sqrt(eps0) = {h[0]:.2f} a ({FE[e0][1]:.2f}-{FE[e0][2]:.2f}), R eps0 = {h[0] * np.sqrt(e0) * A_LAT:.1f}'); rows += [['harmonics off', e0, 1.0, x, int(v.sum())] for x, v in d] if e0 != 0.2 else []
        with open(DATA / 'harmonics_off.csv', 'w', newline='') as fh:
            w = csv.writer(fh); w.writerow(['damping', 'eps0', 'g2', 'R_sqrt_eps0_over_a', 'n_single of 24']); w.writerows(rows)

        # planted nuclei (scripts 49, 50)
        C = lambda *j: np.load(CACHE / ('seedasym_%s_%g_w%g_R%g_e%g.npy' % j))
        RW, WW = (3.0, 4.0, 5.0, 6.5, 8.0, 10.0, 13.0, 17.0), (1.5, 2.0, 2.5, 3.0, 3.5); rows = []; RH = {}
        for k, xs in dict(amp=(0.0, 0.25, 0.5, 0.75, 1.0), rot=(5.0, 10.0, 15.0, 20.0, 30.0), iso=(0.3, 1.0, 2.0, np.inf)).items():
            for x in xs:
                rows += [[k, x, w, R, 0.2, len(C(k, x, w, R, 0.2)), n(C(k, x, w, R, 0.2))] for w in (2.0, 4.0, 8.0) for R in (4.0, 6.5, 8.0)]
        print('planted perfect hexagons: half radius / a (interpolated in ln R between the grid radii around half); in brackets R eps0 / 4k')
        for e0 in (0.1, 0.2, 0.3):
            for w in WW:
                Rs = [R for R in RW if (CACHE / ('seedasym_amp_0_w%g_R%g_e%g.npy' % (w, R, e0))).exists()]; p = np.array([n(C('amp', 0.0, w, R, e0)) / 12 for R in Rs]); rows += [['amp', 0.0, w, R, e0, 12, int(round(q * 12))] for R, q in zip(Rs, p)]
                j = np.argmax(p < 0.5) if (p < 0.5).any() else 0; RH[e0, w] = float(np.exp(np.interp(-0.5, [-p[j - 1], -p[j]], np.log([Rs[j - 1], Rs[j]])))) if j else np.nan
            print(f'  eps0 {e0}: ' + ', '.join(f'w {w}: {RH[e0, w]:.1f} [{RH[e0, w] * A_LAT * e0 / 4:.2f}]' for w in WW))
        with open(DATA / 'planted_nuclei.csv', 'w', newline='') as fh:
            q = csv.writer(fh); q.writerow(['kind', 'x', 'w', 'R_over_a', 'eps0', 'n_runs', 'n_single_crystal']); q.writerows(rows)
        W = [[k, b, R, len(a), n(a)] for k in ('hex', 'iso') for b in (-1.0, 0.0, 0.5, 1.0, 2.0) for R in (3.0, 4.0, 5.0, 6.5, 8.0, 10.0, 13.0, 16.0) if (CACHE / f'wnsel_{k}_b{b:g}_R{R:g}.npy').exists() for a in [np.load(CACHE / f'wnsel_{k}_b{b:g}_R{R:g}.npy')]]
        with open(DATA / 'wavenumber_selection.csv', 'w', newline='') as fh:
            q = csv.writer(fh); q.writerow(['nucleus', 'beta', 'R_over_a', 'n_runs', 'n_single_crystal']); q.writerows(W)

        fig, ax = plt.subplots(1, 4, figsize=(9.4, 2.4)); gc = {0.7: ('#fdae6b', 'o'), 1.0: ('#e6550d', 's'), 1.4: ('#7f2704', '^')}
        for g, (col, mk) in gc.items():
            for X, fn in ((ax[0], sh_on), (ax[1], off)):
                X.plot([x for x, _ in fn(g)], [v.mean() for _, v in fn(g)], '-', marker=mk, ms=3.5, lw=1, color=col, label=rf'$g_2={g:g}$')
        ax[0].set_title('Swift–Hohenberg', fontsize=8, loc='left'); ax[1].set_title('harmonics damped', fontsize=8, loc='left')
        for X in ax[:2]:
            X.set_xlabel(r'$R\sqrt{\varepsilon_0}/a$  ($\varepsilon_0/g_2^2=0.2$)'); X.set_xlim(0.7, 4.3); X.legend(fontsize=6.5, frameon=False, loc='upper right' if X is ax[0] else 'lower left')
        for e0, col, mk in ((0.1, '#9ecae1', 'v'), (0.2, '#2171b5', 'o'), (0.3, '#08306b', 's')):
            ax[2].plot([w for w in WW if np.isfinite(RH[e0, w])], [RH[e0, w] * A_LAT * e0 / 4 for w in WW if np.isfinite(RH[e0, w])], '-', marker=mk, ms=3.5, lw=1, color=col, label=rf'$\varepsilon_0={e0:g}$')
        ax[2].set_xlabel(r'width of a perfect nucleus $kw$'); ax[2].set_ylabel(r'half radius $R_{1/2}\varepsilon_0/4k$'); ax[2].set_ylim(0, 4.6); ax[2].legend(fontsize=6.5, frameon=False, loc='lower right')
        for b, col, mk in ((-1.0, '#c7e9c0', 'o'), (0.0, '#74c476', 's'), (1.0, '#238b45', '^'), (2.0, '#00441b', 'v')):
            q = [r for r in W if r[0] == 'iso' and r[1] == b]; ax[3].plot([r[2] for r in q], [r[4] / r[3] for r in q], '-', marker=mk, ms=3.5, lw=1, color=col, label=rf'$\beta={b:g}$')
        ax[3].set_xlabel(r'disc radius $R/a$'); ax[3].legend(fontsize=6.5, frameon=False, loc='upper right')
        for k, a_ in enumerate(ax):
            if k != 2:
                a_.set_ylim(-0.03, 1.03); a_.set_ylabel('single-crystal fraction')
            a_.xaxis.label.set_size(8); a_.yaxis.label.set_size(8); a_.tick_params(labelsize=7); a_.text(-0.27, 1.06, 'abcd'[k], transform=a_.transAxes, fontweight='bold', fontsize=10)
        fig.tight_layout(); fig.savefig(FIG / 'fig45_harmonics.png', dpi=400); plt.close(fig)
