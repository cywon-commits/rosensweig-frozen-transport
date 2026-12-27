"""How the linear stage sets the single-crystal verdict of the unseeded ramp (notes 5.40).

Linear theory in the cone eps = mu (t - r / v).  The noise-grown field is the lowest mode of the cone: a wave fed from
the first spot whose envelope falls as exp[-(2/3) (r / l)^(3/2)], l = (4 v / mu)^(1/3) (local slope sqrt(mu r / v) / 2),
because local growth alone would give the steeper slope eps / v as long as v < 2 sqrt(eps).  At the edge of the supercritical
disc (r = R_u = v eps_j / mu) the exponent is (2/3) R_u / xi with xi = 2 / sqrt(eps_j): the variable of script 41.
A wave from a compact source has its wavevector along the radius (tangential part m / r), which no single hexagon lattice can
follow; hexagons that inherit it are foreign grains between the lattice directions of the nucleus.
`spreading_speed`: a wave whose wavevector is pinned at the angle alpha to the direction of spreading moves at about
4 sqrt(eps) cos(alpha).

Numerics (ramp, noise and seeds of script 41): fields at max|u| = 0.03 (linear), at 0.3 (nucleation) and when the patch area
equals a disc of radius 8 a.  Usage: python 42_linear_spreading.py run | (no argument: tables and figure)
"""
from _common import *
import numpy as np, csv, sys
import scipy.fft as sfft
from scipy.ndimage import gaussian_filter
from scipy.optimize import brentq
from concurrent.futures import ProcessPoolExecutor
from frt import sh

N, DX, A_LAT, MU = 256, np.pi / 4, 4 * np.pi / np.sqrt(3), 1e-3
COND = [(1e-10, v) for v in (0.1, 0.15, 0.2, 0.3, 0.45)] + [(F, 0.2) for F in (1e-14, 1e-6)]
SEEDS = range(16)
EXAMPLE_SEED = 3


# ---------- linear theory ----------
def spreading_speed(eps, alpha):
    """Linear spreading speed in the direction n = (1, 0) of the mode k0 = (cos alpha, sin alpha), with the real part of the
    wavevector pinned to k0 (a wave locked to a lattice): k = k0 + i kappa n, sigma(k) = eps - (1 - k.k)^2.
    Saddle in kappa: d Re sigma / d kappa = v, Re sigma = v kappa."""
    c = np.cos(alpha)

    def sig(kap):
        kk = 1 - kap ** 2 + 2j * kap * c; return (eps - (1 - kk) ** 2).real

    def f(kap):
        h = 1e-6; return (sig(kap + h) - sig(kap - h)) / (2 * h) * kap - sig(kap)
    ks = np.linspace(1e-4, 2.0, 4000); fv = np.array([f(k) for k in ks]); j = np.where(np.sign(fv[1:]) != np.sign(fv[:-1]))[0]
    if len(j) == 0:
        return np.nan, np.nan
    kap = brentq(f, ks[j[0]], ks[j[0] + 1]); return sig(kap) / kap, kap


# ---------- numerics ----------
def one(F, v, seed, g2=1.0, mu=MU, dt=0.5, floor=-0.2, emax=0.3):
    rng = np.random.default_rng(7000 + seed); KX, KY = sh.wavenumbers(N, DX)
    K2 = (KX ** 2 + KY ** 2).astype(np.float32); Lk = -(1 - K2) ** 2; E = np.exp(Lk * dt).astype(np.float32)
    Phi = np.where(np.abs(Lk) > 1e-8, (np.exp(Lk * dt) - 1) / np.where(np.abs(Lk) > 1e-8, Lk, 1), dt).astype(np.float32)
    xs = np.arange(N) * DX - N * DX / 2; R = np.hypot(xs[:, None], xs[None]).astype(np.float32)
    u = (1e-6 * rng.standard_normal((N, N))).astype(np.float32); uk = sfft.rfft2(u); namp = np.float32(np.sqrt(2 * F * dt) / DX)
    snap = {}; n = 0; nmax = int((-floor / mu + (emax - floor) / mu) / dt)
    while n < nmax and 'end' not in snap:
        t = n * dt; n += 1
        eps = np.clip(floor + mu * t - (mu / v) * R, floor, emax).astype(np.float32)
        uk = E * uk + Phi * sfft.rfft2(eps * u + g2 * u * u - u * u * u); u = sfft.irfft2(uk, s=(N, N)).astype(np.float32)
        u = u + namp * rng.standard_normal((N, N)).astype(np.float32); uk = sfft.rfft2(u)
        if n % 10 == 0:
            m = np.abs(u).max(); ec = mu * (t + floor / mu)
            if 'lin' not in snap and m > 0.03:
                snap['lin'] = (u.copy(), ec)
            if 'nuc' not in snap and m > 0.3:
                snap['nuc'] = (u.copy(), ec)
            if 'nuc' in snap:
                env = np.sqrt(gaussian_filter(u * u, 4 / DX, mode='wrap'))
                if (env > 0.15).sum() * DX * DX >= np.pi * (8 * A_LAT) ** 2:
                    snap['end'] = (u.copy(), ec)
    if 'end' not in snap:
        snap['end'] = (u.copy(), mu * (n * dt + floor / mu))
    return snap


def cond(c):
    F, v = c; f = CACHE / f'linspread_F{F:g}_v{v:g}.npz'
    if not f.exists():
        out = {}
        for s in SEEDS:
            sn = one(F, v, s)
            for k in ('lin', 'nuc', 'end'):
                if k in sn:
                    out[f'{k}_{s}'] = sn[k][0].astype(np.float16 if k == 'end' else np.float32); out[f'e{k}_{s}'] = sn[k][1]
        np.savez_compressed(f, **out)
    return c


# ---------- orientation fields ----------
_KX, _KY = None, None


def fields(u, sig=0.75 * A_LAT):
    """Local k direction mod 180 deg (structure tensor) and mod 60 deg (sixfold moment of the local power), with coherences."""
    global _KX, _KY
    if _KX is None:
        _KX, _KY = np.meshgrid(2 * np.pi * np.fft.fftfreq(N, DX), 2 * np.pi * np.fft.fftfreq(N, DX), indexing='ij')
    u = u.astype(np.float64); uk = np.fft.fft2(u); g = lambda a: gaussian_filter(a, sig / DX, mode='wrap')
    ux = np.fft.ifft2(1j * _KX * uk).real; uy = np.fft.ifft2(1j * _KY * uk).real
    z2 = g(ux * ux - uy * uy) + 2j * g(ux * uy); p = g(ux * ux + uy * uy)
    kk = np.hypot(_KX, _KY); ph = np.exp(6j * np.arctan2(_KY, _KX)) * (kk > 0)
    # sixfold moment of the windowed power: sum over pairs of components, here from the analytic signal of each half-plane
    z6 = g(u * np.fft.ifft2(ph * uk))                           # = sum_k |c_k|^2 e^{6 i phi_k} after smoothing
    return 0.5 * np.angle(z2), np.abs(z2) / (p + 1e-300), np.angle(z6) / 6, z6, np.sqrt(g(u * u))


def polar(x0):
    xs = np.arange(N) * DX; dx = (xs[:, None] - x0[0] + N * DX / 2) % (N * DX) - N * DX / 2; dy = (xs[None] - x0[1] + N * DX / 2) % (N * DX) - N * DX / 2
    return np.hypot(dx, dy), np.arctan2(dy, dx)


def analyse(F, v):
    Z = np.load(CACHE / f'linspread_F{F:g}_v{v:g}.npz'); rows = []; prof = []
    rb = np.arange(0.5, 9.01, 0.5) * A_LAT
    for s in SEEDS:
        if f'nuc_{s}' not in Z:
            continue
        ej = float(Z[f'enuc_{s}']); xi = 2 / np.sqrt(ej); Ru = v * ej / MU
        un = Z[f'nuc_{s}']; i0 = np.unravel_index(np.argmax(np.abs(un)), un.shape); x0 = (i0[0] * DX, i0[1] * DX); r, phi = polar(x0)
        # linear snapshot: how radial is the wavevector, and how fast does the envelope fall?
        ul = Z[f'lin_{s}']; t2, c2, _, _, envl = fields(ul); rad2 = np.cos(2 * (t2 - phi))
        R2 = [float(np.average(rad2[(r >= a_) & (r < b_)], weights=c2[(r >= a_) & (r < b_)])) for a_, b_ in zip(rb[:-1], rb[1:])]
        le = [float(np.log(envl[(r >= a_) & (r < b_)].mean())) for a_, b_ in zip(rb[:-1], rb[1:])]
        # final pattern
        ue = Z[f'end_{s}'].astype(np.float32); _, _, t6, z6, enve = fields(ue); ok = enve > 0.15
        C6 = [float(np.cos(6 * (t6 - phi))[(r >= a_) & (r < b_) & ok].mean()) if ((r >= a_) & (r < b_) & ok).sum() > 30 else np.nan for a_, b_ in zip(rb[:-1], rb[1:])]
        th0 = float(np.angle(z6[i0]) / 6)                                       # lattice direction of the nucleus
        mis = np.angle(np.exp(6j * (t6 - th0))) / 6                             # misorientation, (-30, 30] deg
        order = float(np.abs(np.exp(6j * t6[ok & (r < 7 * A_LAT)]).mean()))
        foreign = ok & (np.abs(mis) > np.radians(12)) & (r < 8 * A_LAT)
        nat = ok & (np.abs(mis) <= np.radians(12)) & (r < 8 * A_LAT)
        cf = float(np.cos(6 * (t6 - phi))[foreign].mean()) if foreign.sum() > 50 else np.nan      # foreign grains: k along the radius?
        cn = float(np.cos(6 * (t6 - phi))[nat].mean()) if nat.sum() > 50 else np.nan
        pf = float(np.cos(6 * (phi - th0))[foreign].mean()) if foreign.sum() > 50 else np.nan     # -1: between the lattice directions
        dmin = float(np.percentile(r[foreign], 5)) if foreign.sum() > 50 else np.nan
        rows.append([F, v, s, ej, Ru / xi, order, foreign.sum() / max(ok[r < 8 * A_LAT].sum(), 1), cf, cn, pf, dmin / xi, dmin / A_LAT]); prof.append((R2, le, C6, ej))
    return rows, prof, rb


if __name__ == '__main__':
    if sys.argv[1:] == ['run']:
        with ProcessPoolExecutor(2) as ex:
            for c in ex.map(cond, COND):
                print(c, flush=True)
    if not sys.argv[1:]:
        print('linear spreading speed v*(alpha) / (4 sqrt(eps)), wavevector pinned:')
        for eps in (0.05, 0.1, 0.2):
            print(' eps', eps, [round(spreading_speed(eps, np.radians(al))[0] / (4 * np.sqrt(eps)), 3) for al in (0, 10, 20, 30, 45)])
        allrows = []; P = {}
        for c in COND:
            if (CACHE / f'linspread_F{c[0]:g}_v{c[1]:g}.npz').exists():
                rows, prof, rb = analyse(*c); allrows += rows; P[c] = prof
        with open(DATA / 'linear_spreading.csv', 'w', newline='') as fh:
            w = csv.writer(fh); w.writerow(['noise_F', 'v', 'seed', 'eps_jump', 'Ru_over_xi', 'order_7a', 'foreign_fraction', 'foreign_k_radial_cos6', 'native_k_radial_cos6',
                                             'foreign_position_cos6', 'nearest_foreign_over_xi', 'nearest_foreign_over_a'])
            for r in allrows:
                w.writerow([r[0], r[1], r[2]] + [round(float(x), 4) for x in r[3:]])
        A = np.array(allrows, float); rc = (rb[:-1] + rb[1:]) / 2
        for c in COND:
            a_ = A[(A[:, 0] == c[0]) & (A[:, 1] == c[1])]; po = a_[a_[:, 6] > 0.03]
            print(f'F {c[0]:g} v {c[1]:g}: single (order>0.95) {int((a_[:, 5] > 0.95).sum())}/{len(a_)}, Ru {c[1] * np.median(a_[:, 3]) / MU / A_LAT:.1f} a = {np.median(a_[:, 4]):.1f} xi, runs with foreign grains {len(po)}:',
                  f'k-radial cos6 foreign {np.nanmedian(po[:, 7]):+.2f} native {np.nanmedian(po[:, 8]):+.2f}, position cos6 {np.nanmedian(po[:, 9]):+.2f}' if len(po) else '')
        # envelope slope against the lowest-mode (Airy) form, inside the supercritical disc and above the noise floor
        print('envelope log-slope of the linear field: measured / [sqrt(mu r / v) / 2]')
        M = {}
        for c in COND:
            R2 = np.mean([p[0] for p in P[c]], 0); LE = np.mean([p[1] for p in P[c]], 0); C6 = np.nanmean([p[2] for p in P[c]], 0); ej = np.median([p[3] for p in P[c]])
            sl = -(LE[1:] - LE[:-1]) / (rb[1] - rb[0]); rs = rb[1:-1]; M[c] = (R2, sl, C6, ej)
            sel = (rs > 1.5 * A_LAT) & (rs < min(c[1] * ej / MU, 6 * A_LAT)) & (LE[1:] > LE.min() + 1.5)
            print(f' F {c[0]:g} v {c[1]:g}:', np.round(sl[sel] / (0.5 * np.sqrt(MU * rs[sel] / c[1])), 2), '; eps_j / v =', round(ej / c[1], 2), ', 1 / xi =', round(np.sqrt(ej) / 2, 3))
        # radial alignment against the compact-source form <cos 2 alpha> = exp(-2 rho_s^2 / r^2)
        from scipy.optimize import curve_fit
        for c in COND[:5]:
            sel = (rc > 1.5 * A_LAT) & (rc < 5 * A_LAT); rho = curve_fit(lambda r_, rho: np.exp(-2 * rho ** 2 / r_ ** 2), rc[sel], M[c][0][sel], p0=[4])[0][0]
            print(f' source radius from cos2, v {c[1]:g}: rho_s = {rho:.2f} = {rho / A_LAT:.2f} a; xi = {2 / np.sqrt(M[c][3]):.2f}; l = {(4 * c[1] / MU) ** (1 / 3):.2f}')

        # which power p of eps_j in v eps_j^p separates the verdicts of script 41 (three noise strengths, per run)?
        from scipy.optimize import minimize
        D = []
        for F in (1e-14, 1e-10, 1e-6):
            for v in (0.05, 0.1, 0.15, 0.2, 0.3, 0.45):
                f = CACHE / f'nucmech_g1_F{F:g}_v{v:g}.npy'
                if f.exists():
                    a_ = np.load(f); o = np.full(len(a_), np.nan)
                    for j in range(4):
                        o = np.where(np.isfinite(a_[:, 6 + 3 * j]), a_[:, 6 + 3 * j], o)
                    D += [(v, sd, e, od > 0.95) for sd, (e, od) in enumerate(zip(a_[:, 4], o)) if np.isfinite(e)]
        if D:
            D = np.array(D, float)

            def fit(D_, p=None):
                y = D_[:, 3]; lv = np.log(D_[:, 0]); le = np.log(D_[:, 2])

                def nll(q):
                    z = q[0] - q[1] * (lv + (q[2] if p is None else p) * le); return np.sum(np.log1p(np.exp(-z)) * y + np.log1p(np.exp(z)) * (1 - y)) + 1e-6 * np.sum(np.square(q))
                return min((minimize(nll, [0, 2] + ([p0] if p is None else []), method='Nelder-Mead', options=dict(xatol=1e-5, fatol=1e-8, maxiter=4000)) for p0 in (0.5, 1.5, -1)), key=lambda r_: r_.fun)
            rng = np.random.default_rng(0); ps = [fit(np.concatenate([D[D[:, 1] == s_] for s_ in rng.integers(0, 16, 16)])).x[2] for _ in range(300)]
            print(f'verdict ~ v eps_j^p: p = {fit(D).x[2]:.2f} (seed bootstrap {np.percentile(ps, 2.5):.2f} to {np.percentile(ps, 97.5):.2f});',
                  'negative log-likelihood at p = 0.5, 1, 1.5:', [round(fit(D, p_).fun, 1) for p_ in (0.5, 1.0, 1.5)])

        fig, ax = plt.subplots(1, 3, figsize=(7.4, 2.5)); cols = {0.1: '#9ecae1', 0.2: '#4292c6', 0.45: '#08306b'}
        for v in (0.1, 0.2, 0.45):
            R2, sl, C6, ej = M[(1e-10, v)]; rs = rb[1:-1]; sel = rs < min(v * ej / MU, 6.3 * A_LAT)
            ax[0].plot(rs[sel] / A_LAT, sl[sel], 'o', ms=3, color=cols[v], label=rf'$v={v:g}$'); rr = np.linspace(0.3, rs[sel].max() / A_LAT, 80) * A_LAT
            ax[0].plot(rr / A_LAT, 0.5 * np.sqrt(MU * rr / v), '-', lw=1, color=cols[v])
            ax[1].plot(rc[rc < 5.4 * A_LAT] / A_LAT, R2[rc < 5.4 * A_LAT], '-o', ms=3, lw=1, color=cols[v], )
        ax[0].set_xlabel(r'distance from the first spot $r/a$'); ax[0].set_ylabel('envelope decay rate'); ax[0].set_xlim(0, 6.6); ax[0].set_ylim(0, 0.3)
        ax[0].text(0.97, 0.05, r'lines: $\frac{1}{2}\sqrt{\mu r/v}$', transform=ax[0].transAxes, ha='right', fontsize=7)
        for c, col, mk, lab in (((1e-10, 0.1), '#E08A1E', 's', r'final pattern $\langle\cos 6\alpha\rangle$, $v=0.1$'), ((1e-10, 0.45), '#c0392b', '^', r'final pattern $\langle\cos 6\alpha\rangle$, $v=0.45$')):
            ax[1].plot(rc[rc < 6.1 * A_LAT] / A_LAT, M[c][2][rc < 6.1 * A_LAT], '--', marker=mk, ms=3, lw=1, color=col, mfc='none', label=lab)
        ax[1].set_xlabel(r'distance from the first spot $r/a$'); ax[1].set_ylabel('wavevector along the radius'); ax[1].set_xlim(0, 6.2); ax[1].set_ylim(-0.05, 1.05)
        # example: misorientation to the nucleus lattice, with its six lattice directions
        Z = np.load(CACHE / 'linspread_F1e-10_v0.3.npz'); s = EXAMPLE_SEED; un = Z[f'nuc_{s}']; i0 = np.unravel_index(np.argmax(np.abs(un)), un.shape); r, phi = polar((i0[0] * DX, i0[1] * DX))
        _, _, t6, z6, enve = fields(Z[f'end_{s}'].astype(np.float32)); th0 = float(np.angle(z6[i0]) / 6); mis = np.degrees(np.angle(np.exp(6j * (t6 - th0))) / 6)
        img = np.roll(np.roll(np.where(enve > 0.15, mis, np.nan), N // 2 - i0[0], 0), N // 2 - i0[1], 1); ext = N * DX / 2 / A_LAT
        im = ax[2].imshow(img.T, origin='lower', extent=[-ext, ext, -ext, ext], cmap='RdBu_r', vmin=-30, vmax=30, interpolation='nearest')
        for j in range(6):
            ax[2].plot([0, 9 * np.cos(th0 + j * np.pi / 3)], [0, 9 * np.sin(th0 + j * np.pi / 3)], '-', lw=0.6, color='k')
        ax[2].plot(0, 0, 'o', ms=3, color='k'); ax[2].set_xlim(-9, 9); ax[2].set_ylim(-9, 9); ax[2].set_aspect('equal'); ax[2].set_xlabel(r'$x/a$'); ax[2].set_ylabel(r'$y/a$')
        cb = fig.colorbar(im, ax=ax[2], fraction=0.046, pad=0.03, ticks=[-30, 0, 30]); cb.set_label('misorientation to the nucleus (deg)', fontsize=7); cb.ax.tick_params(labelsize=7)
        for k, a_ in enumerate(ax):
            a_.xaxis.label.set_size(8); a_.yaxis.label.set_size(8); a_.tick_params(labelsize=7); a_.text(-0.27, 1.05, 'abc'[k], transform=a_.transAxes, fontweight='bold', fontsize=10)
        ax[0].legend(fontsize=6.5, frameon=False, loc='upper left'); ax[1].legend(fontsize=6, frameon=False, loc='center right', bbox_to_anchor=(1.02, 0.55))
        ax[1].text(0.99, 0.70, r'linear field: $\langle\cos 2\alpha\rangle$', transform=ax[1].transAxes, ha='right', fontsize=6)
        fig.tight_layout(); fig.savefig(FIG / 'fig39_linear_spreading.png', dpi=400); plt.close(fig)
