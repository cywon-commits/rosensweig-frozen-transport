"""Where does R_half ~ 1 / eps0 come from?  (notes 5.46)

Scaling constraint.  The amplitude equations of the three waves, dA/dt = eps A + 4 (k.grad)^2 A + 2 g2 A*A* - ..., do not
contain k.  With A = g2 B, x = X / g2, t = T / g2^2 every length obeys  R sqrt(eps0) = F(eps0 / g2^2).
In Swift-Hohenberg the only other length is 1 / k, so a scan at constant e = eps0 / g2^2 is a scan of k alone.

Experiments (isotropic spot, rho0 = 3, no noise, 512^2):
  const : static disc at constant e = 0.2, g2 = 0.7, 0.85, 1, 1.2, 1.4 (the spot is scaled as amplitude ~ g2); R sqrt(eps0) on a common grid
  uni   : uniform eps0 (no disc): how far from the first spot does the lattice of the nucleus reach?
  cut   : static disc eps0 = 0.2, g2 = 1; at nucleation (max|u| = 0.3) the field outside r_c is erased
  swap  : the same disc, with one radius up to nucleation and another afterwards
Usage: python 48_threshold_law.py const | uni | cut | swap | (no argument: tables)
"""
from _common import *
import numpy as np, sys, importlib.util
from pathlib import Path
import scipy.fft as sfft
from scipy.ndimage import gaussian_filter
from scipy.optimize import minimize
from concurrent.futures import ProcessPoolExecutor


def _load(name, f):
    sp = importlib.util.spec_from_file_location(name, Path(__file__).with_name(f)); m = importlib.util.module_from_spec(sp); sp.loader.exec_module(m); return m


s44, s45, s47 = _load('s44', '44_spot_map.py'), _load('s45', '45_ramp_fresnel_test.py'), _load('s47', '47_disc_to_ramp.py')
N, DX, A_LAT, NS = 512, np.pi / 4, 4 * np.pi / np.sqrt(3), 24
E = 0.2; G2C = (0.7, 0.85, 1.0, 1.2, 1.4); XS = (0.9, 1.3, 1.7, 2.1, 2.6, 3.2)            # XS = R sqrt(eps0) / a
CONST = [('const', E * g * g, g, x / np.sqrt(E * g * g)) for g in G2C for x in XS]
UNI = [('uni', e0, g2, 0) for e0, g2 in ((0.05, 1.0), (0.1, 1.0), (0.2, 1.0), (0.4, 1.0), (0.1, 0.7), (0.2, 0.7), (0.1, 1.3), (0.2, 1.3), (0.4, 1.4))]
CUT = [('cut', 0.2, R, rc) for R in (5.0, 6.5, 8.0) for rc in (np.inf, 5.0, 3.5, 2.5, 1.5)]
SWAP = [('swap', 0.2, R1, R2) for R1 in (4.0, 8.0) for R2 in (4.0, 8.0)]       # disc radius before / after nucleation
RB = np.arange(0, 25.0, 1.0)


def orient(u):
    s45.order(u); sm = lambda a: gaussian_filter(a, 0.75 * A_LAT / DX, mode='wrap'); u = u.astype(float)
    return sm(u * sfft.ifft2(s45._G['PH'] * sfft.fft2(u))), np.sqrt(sm(u * u))


def run(e0, g2, R, seed, a0=1e-6, rc=None, dt=0.5, rstop=23.0, R2=None):
    _, Ex, Phi, Rr = s47.ops(dt); u = np.float32(a0 * g2) * s47.spot(seed)
    eps = np.float32(e0) if not R else np.clip(e0 * (1 - Rr / (R * A_LAT)), -0.2 * g2 * g2, None).astype(np.float32)
    uk = sfft.rfft2(u); T = 14.5 / e0 + (30 / e0 + 3 * R * A_LAT if R else 40 / e0 + 400); nuc = False
    for n in range(int(T / dt)):
        uk = Ex * uk + Phi * sfft.rfft2(eps * u + np.float32(g2) * u * u - u * u * u); u = sfft.irfft2(uk, s=(N, N)).astype(np.float32)
        if n % 10 == 9 and not nuc and np.abs(u).max() > 0.3 * g2:
            nuc = True
            if R2 is not None:
                eps = np.clip(e0 * (1 - Rr / (R2 * A_LAT)), -0.2 * g2 * g2, None).astype(np.float32)
                z, _ = orient(u); core = Rr < 2.5 * A_LAT; run.hexq = float(abs(z[core].sum()) / (gaussian_filter(u.astype(float) ** 2, 0.75 * A_LAT / DX)[core].sum()))
            if rc is not None and np.isfinite(rc):
                u = u * (0.5 * (1 - np.tanh((Rr - rc * A_LAT) / 2))).astype(np.float32); uk = sfft.rfft2(u)
        if not R and nuc and n % 20 == 19 and s45.order(u)[1] >= rstop:
            break
    return u, n * dt


def job(c):
    k, a, b, d = c; f = CACHE / f'law_{k}_{a:g}_{b:g}_{d:g}.npy'
    if f.exists():
        return c
    out = []; Rr = s47.ops(0.5)[3]; ph = np.arctan2(*(np.meshgrid(np.arange(N) - N / 2, np.arange(N) - N / 2, indexing='ij')[::-1]))
    for s in range(NS):
        u, t = run(a, b, d, s) if k in ('const', 'uni') else run(a, 1.0, b, s, rc=d) if k == 'cut' else run(a, 1.0, b, s, R2=d)
        if k == 'swap':
            out.append(s45.order(u) + (run.hexq,)); continue
        if k != 'uni':
            out.append(s45.order(u)); continue
        z, env = orient(u); q = z / np.abs(z); q0 = z[Rr < 1.5 * A_LAT].sum(); q0 /= abs(q0); row = []
        for lo, hi in zip(RB[:-1], RB[1:]):
            m = (Rr >= lo * A_LAT) & (Rr < hi * A_LAT) & (env > 0.15 * b); w = q[m]
            row += [np.mean(np.real(w * np.conj(q0))), np.mean(np.real(w * np.exp(-6j * ph[m]))), np.mean(np.abs(np.angle(w * np.conj(q0))) > np.radians(72))] if m.sum() > 20 else [np.nan] * 3
        out.append(row + [t])
    np.save(f, np.array(out, float)); return c


if __name__ == '__main__':
    if sys.argv[1:] and sys.argv[1] in ('const', 'uni', 'cut', 'swap'):
        with ProcessPoolExecutor(2) as ex:
            for c in ex.map(job, dict(const=CONST, uni=UNI, cut=CUT, swap=SWAP)[sys.argv[1]]):
                print(c, flush=True)
    if not sys.argv[1:]:
        import csv
        ld = lambda *c: np.load(CACHE / f'law_{c[0]}_{c[1]:g}_{c[2]:g}_{c[3]:g}.npy')
        # verdicts: columns eps0, g2, R/a, seed, single; A = map of script 44, B = constant-e scan
        A = [(e0, g2, R, s, v[s]) for e0 in s44.E0S for g2 in s44.G2S for R in s44.RS if R >= 2 and R * A_LAT * (1 + 0.07 * g2 * g2 / e0) < 95 for v in [s44.summary((e0, R, g2, 256))[:, 0] > 0.95] for s in range(16)]
        A += [(c[0], c[2], c[1], s, v[s]) for c in s44.BIG for v in [s44.summary(c)[:, 0] > 0.95] for s in range(16)]
        A = np.array(A, float); B = np.array([(c[1], c[2], c[3], s, x) for c in CONST for s, x in enumerate(ld(*c)[:, 0] > 0.95)], float)

        def nll(v, D, p, q, slope):
            """P(single) = plateau(g2) / (1 + (R / R_half)^slope), ln R_half = v0 - p ln eps0 - q ln g2; ln plateau = -exp(v2) g2^v3 if slope of the plateau is free"""
            pl = np.exp(-np.exp(np.clip(v[2], -9, 2)) * D[:, 1] ** (np.clip(v[3], 0, 12) if slope else 0)); z = v[1] * (v[0] - p * np.log(D[:, 0]) - q * np.log(D[:, 1]) - np.log(D[:, 2]))
            P = np.clip(pl / (1 + np.exp(-np.clip(z, -50, 50))), 1e-9, 1 - 1e-9); return -np.sum(D[:, 4] * np.log(P) + (1 - D[:, 4]) * np.log(1 - P))

        def fit(D, p=None, q=None, slope=True, link=None):
            """link(p) -> q for constrained laws"""
            def f(w):
                w = list(w); v = w[:4]; r = w[4:]; pp = r.pop(0) if p is None else p; qq = link(pp) if link else (r.pop(0) if q is None else q); return nll(v, D, pp, qq, slope)
            return min((minimize(f, [np.log(D[:, 2].mean()) - 1.6 * p0, 4, -2.5, 3.0] + ([p0] if p is None else []) + ([q0] if q is None and not link else []), method='Nelder-Mead', options=dict(maxiter=20000, maxfev=20000, xatol=1e-4, fatol=1e-6)) for p0 in (0.6, 1.0) for q0 in (0.0, 0.6)), key=lambda r: r.fun)
        rng = np.random.default_rng(0)
        print('R_half ~ eps0^-p g2^-q, i.e. ~ k^(2p+q-1)')
        for lab, D in (('map (script 44)', A), ('map + constant-e scan', np.concatenate([A, B + [0, 0, 0, 100, 0]]))):
            for slope in (False, True):
                r = fit(D, slope=slope); sd = np.unique(D[:, 3]); bs = np.array([fit(np.concatenate([D[D[:, 3] == s] for s in rng.choice(sd, len(sd))]), slope=slope).x[4:] for _ in range(40)]); ci = lambda x: '(%.2f to %.2f)' % tuple(np.percentile(x, [2.5, 97.5]))
                print(f' {lab}, ceiling', 'depends on g2' if slope else 'same for all g2', ': p = %.2f %s, q = %.2f %s, power of k = %.2f %s, nll %.1f' % (r.x[4], ci(bs[:, 0]), r.x[5], ci(bs[:, 1]), 2 * r.x[4] + r.x[5] - 1, ci(2 * bs[:, 0] + bs[:, 1] - 1), r.fun))
            print('   nll of laws (ceiling free): k-free, q = 1 - 2p: %.1f; k xi^2 = 4 k / eps0 (p = 1, q = 0): %.1f; xi (p = 1/2, q = 0): %.1f; k^2 / (eps0 g2): %.1f' % (fit(D, link=lambda p: 1 - 2 * p).fun, fit(D, 1.0, 0.0).fun, fit(D, 0.5, 0.0).fun, fit(D, 1.0, 1.0).fun))
        r = fit(D, 1.0, 0.0); print('   R_half = C k xi^2 with C = %.2f; ceiling' % (np.exp(r.x[0]) * A_LAT / 4), {g: round(float(np.exp(-np.exp(r.x[2]) * g ** r.x[3])), 2) for g in (0.7, 1.0, 1.3, 1.4)})
        n = lambda a: int((a[:, 0] > 0.95).sum()); rows = []
        print('constant e = 0.2, R sqrt(eps0) / a =', XS)
        for g in G2C:
            print('  g2', g, [n(ld('const', E * g * g, g, x / np.sqrt(E * g * g))) for x in XS])
        print('cut at nucleation, r_c / a = inf, 5, 3.5, 2.5, 1.5:'); [print('  R', R, 'a', [n(ld('cut', 0.2, R, rc)) for rc in (np.inf, 5.0, 3.5, 2.5, 1.5)]) for R in (5.0, 6.5, 8.0)]
        S = {(a, b): ld('swap', 0.2, a, b)[:, 0] > 0.95 for _, _, a, b in SWAP}; print('swap, before -> after:', {f'{a:g}->{b:g}': int(v.sum()) for (a, b), v in S.items()})
        print('uniform medium, radius at which the correlation with the nucleus lattice falls to 0.6:')
        for c in UNI:
            m = np.nanmean(ld(*c)[:, :-1].reshape(NS, -1, 3)[:, :, 0], 0); j = np.argmax(m < 0.6); rl = j - 0.5 + (m[j - 1] - 0.6) / (m[j - 1] - m[j]); print(f'  eps0 {c[1]} g2 {c[2]}: {rl:.1f} a'); rows.append(['uni', c[1], c[2], '', '', round(rl, 2)])
        for c in CONST + CUT + SWAP:
            rows.append([c[0], round(c[1], 4), c[2] if c[0] == 'const' else 1.0, round(c[3] if c[0] == 'const' else c[2], 3), '' if c[0] == 'const' else c[3], n(ld(*c))])
        with open(DATA / 'threshold_law.csv', 'w', newline='') as fh:
            w = csv.writer(fh); w.writerow(['experiment', 'eps0', 'g2', 'R_over_a (swap: before nucleation)', 'r_cut_over_a or R after nucleation', 'n_single of 24 (uni: lattice reach / a)']); w.writerows(rows)

        fig, ax = plt.subplots(1, 3, figsize=(7.4, 2.5))
        X = ax[0]; b = np.arange(4); X.bar(b, [S[k].mean() for k in ((4., 4.), (8., 4.), (4., 8.), (8., 8.))], color=['#2171b5', '#2171b5', '#c0392b', '#c0392b'], width=0.65); X.set_xticks(b); X.set_xticklabels(['4→4', '8→4', '4→8', '8→8']); X.set_xlabel(r'disc radius before → after nucleation ($a$)')
        X = ax[1]
        for R, col, mk in ((5.0, '#9ecae1', 'o'), (6.5, '#2171b5', 's'), (8.0, '#08306b', '^')):
            X.plot(range(5), [np.mean(ld('cut', 0.2, R, rc)[:, 0] > 0.95) for rc in (1.5, 2.5, 3.5, 5.0, np.inf)], '-', marker=mk, ms=3.5, lw=1, color=col, label=rf'$R={R:g}\,a$')
        X.set_xticks(range(5)); X.set_xticklabels(['1.5', '2.5', '3.5', '5', 'all']); X.set_xlabel(r'field kept at nucleation, $r<r_c$ ($a$)'); X.legend(fontsize=6, frameon=False, loc='upper center', ncol=3, columnspacing=0.8, handlelength=1.4)
        X = ax[2]
        for g, col, mk in zip(G2C, ('#fdd0a2', '#fdae6b', '#f16913', '#d94801', '#7f2704'), 'osD^v'):
            X.plot([x / np.sqrt(E * g * g) * A_LAT * E * g * g / 4 for x in XS], [np.mean(ld('const', E * g * g, g, x / np.sqrt(E * g * g))[:, 0] > 0.95) for x in XS], '-', marker=mk, ms=3.5, lw=1, color=col, label=rf'$g_2={g:g}$')
        X.set_xlabel(r'$R/k\xi^2=R\,\varepsilon_0/4k$'); X.legend(fontsize=6, frameon=False, loc='upper right')
        for k, a_ in enumerate(ax):
            a_.set_ylim(0 if k == 0 else -0.03, 1.03); a_.set_ylabel('single-crystal fraction'); a_.xaxis.label.set_size(8); a_.yaxis.label.set_size(8); a_.tick_params(labelsize=7); a_.text(-0.26, 1.05, 'abc'[k], transform=a_.transAxes, fontweight='bold', fontsize=10)
        fig.tight_layout(); fig.savefig(FIG / 'fig44_threshold_law.png', dpi=400); plt.close(fig)
