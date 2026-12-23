"""Why the core cusp leaves the lens along its mirror meridian, and how fast: the two-wave limit and the third wave.

Climbing the core by psi is a translation of the lattice along G2hat relative to the core: the three wave phases at the
core shift by G_i . G2hat psi = (-1/2, 1, -1/2) psi.  Near the lens an elevation step de shifts arg c_i by (-2, 4, 4) de and
an azimuth step only changes |c2| / |c3|.  (-1/2, 1) is parallel to (-2, 4): waves 1 and 2 are compensated together by
de = dpsi / 4, wave 3 is not.  Tests with the weight lam3 of wave 3 in the model core (lam3 = 1: the model of script 33):
 (1) lam3 = 0, linear core: the critical points obey the closed one-dimensional reduction
        Y = 1 - (X + 1/sqrt3) tan(tau),  eps2 = E(tau) = theta2 + X/2 - (sqrt3/2) Y,  sin(theta2) = -2 sin(tau) / (sqrt3 mu),
     tau = X + eps1, mu = xi |c2| / |c1|; a cusp is E' = E'' = 0.
 (2) the cusp track H*(psi) and its rate de/dpsi for lam3 = 0 ... 1.
Usage: python 34_cusp_two_wave.py   (~3 min)
"""
from _common import *
import numpy as np, csv, sympy as sp
from scipy.optimize import least_squares
from frt.model import A1, G, A_LAT

a = A_LAT
X, Y, az, el, ps, xi, l3 = sp.symbols('X Y az el psi xi lam3', real=True)
Hv = sp.Matrix([sp.cos(el) * sp.cos(az), sp.cos(el) * sp.sin(az), sp.sin(el)])
rc = sp.Matrix(A1) / 6 + ps * sp.Matrix(G[1])
r = sp.sqrt(X ** 2 + Y ** 2); phi = sp.atan2(Y, X)


def build(core):
    T = sp.tanh(r / xi) if core == 'tanh' else r / xi
    U = 0
    for Gi, n, w in zip(G, (1, 0, -1), (1, 1, l3)):
        ai = Hv[0] * Gi[0] + Hv[1] * Gi[1]; z = Hv[2]
        th = Gi[0] * (X + rc[0]) + Gi[1] * (Y + rc[1]) + n * phi
        U += -w * (T if n else 1) * ((z ** 2 - ai ** 2) * sp.cos(th) + 2 * z * ai * sp.sin(th))
    Ux, Uy = sp.diff(U, X), sp.diff(U, Y); Uxx, Uxy, Uyy = sp.diff(Ux, X), sp.diff(Ux, Y), sp.diff(Uy, Y)
    det = Uxx * Uyy - Uxy ** 2; dX, dY = sp.diff(det, X), sp.diff(det, Y)
    return sp.lambdify((X, Y, az, el, ps, xi, l3), [Ux, Uy, det, Uyy * dX - Uxy * dY, -Uxy * dX + Uxx * dY, Uxx + Uyy], cse=True)


FT, FL = build('tanh'), build('linear')


def solve(F, p0, psi, xi_, lam):
    s = least_squares(lambda p: F(*p, psi, xi_, lam)[:5], p0, xtol=1e-13, ftol=1e-13, gtol=1e-13)
    return s.x, float(np.abs(s.fun).max())


def cvec(az_, el_):
    H = np.array([np.cos(el_) * np.cos(az_), np.cos(el_) * np.sin(az_), np.sin(el_)])
    return (H[2] + 1j * (G @ H[:2])) ** 2


def branch(F, p, psis, xi_, lam):
    out = []
    for psi in psis:
        q, res = solve(F, p, psi, xi_, lam)
        if res > 1e-8 or (out and np.linalg.norm(q - p) > 1.0):
            break
        p = q; out.append((psi, *np.degrees(p[2:]), *(p[:2] / a)))
    return np.array(out), p


def E_reduced(tau, eps1, mu, sign):
    Xc = tau - eps1; Yc = 1 - (Xc + 1 / np.sqrt(3)) * np.tan(tau)
    th2 = -np.arcsin(2 * np.sin(tau) / (np.sqrt(3) * mu)); th2 = th2 if sign > 0 else np.pi - th2
    return th2 + Xc / 2 - np.sqrt(3) / 2 * Yc, Yc


if __name__ == '__main__':
    XI = 2.5
    B = np.array([[float(v) for v in r_] for r_ in list(csv.reader(open(DATA / 'core_cusp_branch.csv')))[1:]])
    b0 = B[(B[:, 0] == 1) & (np.abs(B[:, 1] - 7.596) < 0.011)][0]            # cusp of script 33 at psi = 7.6, 14 deg below the lens
    p = np.array([b0[4] * a, b0[5] * a, np.radians(b0[2]), np.radians(b0[3])]); psi0 = b0[1]
    LAMS = (1.0, 0.75, 0.5, 0.25, 0.0); tracks = {}; starts = {}
    for lam in np.linspace(1, 0, 41):                                         # carry the cusp to smaller lam3 at fixed psi
        p, res = solve(FT, p, psi0, XI, lam)
        assert res < 1e-8, (lam, res)
        if min(abs(lam - np.array(LAMS))) < 1e-9:
            starts[round(float(lam), 2)] = p.copy()
    rows = []
    for lam in LAMS:
        dn, _ = branch(FT, starts[lam], np.arange(psi0, psi0 - 3.5, -0.02), XI, lam); up, _ = branch(FT, starts[lam], np.arange(psi0 + 0.02, psi0 + 2.5, 0.02), XI, lam)
        t = np.concatenate([dn[::-1], up]); tracks[lam] = t
        k = int(np.argmin(np.abs(t[:, 2] + 10)))                              # rate where the cusp is 10 deg below the equator
        rate = np.gradient(np.radians(t[:, 2]), t[:, 0])
        sel = (t[:, 2] < -5) & (t[:, 2] > -20)
        rows.append([lam, round(float(rate[k]), 4), round(float(rate[sel].min()), 4), round(float(rate[sel].max()), 4), round(float(np.abs(t[sel, 1]).max()), 2), round(float(np.hypot(*t[k, 3:5])), 3)])
        print('lam3', rows[-1], flush=True)
    with open(DATA / 'cusp_rate_vs_wave3.csv', 'w', newline='') as fh:
        w = csv.writer(fh); w.writerow(['lam3', 'de_dpsi_at_minus10deg', 'de_dpsi_min_5_to_20deg', 'de_dpsi_max_5_to_20deg', 'max_abs_azimuth_deg_5_to_20deg', 'trap_distance_over_a'])
        w.writerows(rows)

    # (1) closed reduction, lam3 = 0, linear core: carry the cusp from the tanh core to the linear core, then plug in
    q, res = solve(FL, starts[0.0], psi0, XI, 0.0); print('linear core, two waves: residual', res, 'H*', np.round(np.degrees(q[2:]), 2), 'trap', np.round(q[:2] / a, 3))
    for psi in (psi0, psi0 - 1.0, psi0 - 2.0):
        tb, q = branch(FL, q, np.linspace(psi + (0 if psi == psi0 else 1.0), psi, 26), XI, 0.0)
        c = cvec(q[2], q[3]); eps1 = np.pi / 3 - psi / 2 - np.angle(c[0]); eps2 = psi - np.angle(c[1]); mu = XI * abs(c[1]) / abs(c[0]); tau = q[0] + eps1
        for sgn in (1, -1):
            E0, Yc = E_reduced(tau, eps1, mu, sgn); h = 1e-3
            if abs(np.angle(np.exp(1j * (E0 - eps2)))) < 1e-6:
                E1 = (E_reduced(tau + h, eps1, mu, sgn)[0] - E_reduced(tau - h, eps1, mu, sgn)[0]) / (2 * h)
                E2 = (E_reduced(tau + h, eps1, mu, sgn)[0] - 2 * E0 + E_reduced(tau - h, eps1, mu, sgn)[0]) / h ** 2
                print(f'  psi {psi:.2f}: H* {np.round(np.degrees(q[2:]), 2)}  Y - Y(X) = {q[1] - Yc:.1e}, E - eps2 = {np.angle(np.exp(1j * (E0 - eps2))):.1e}, dE/dtau = {E1:.1e}, d2E/dtau2 = {E2:.1e}, mu = {mu:.3f}')

    fig, ax = plt.subplots(1, 3, figsize=(7.4, 2.6))
    cols = {1.0: '#1f5fa8', 0.75: '#5b8fc7', 0.5: '#9a9a9a', 0.25: '#e3a857', 0.0: '#E08A1E'}
    for lam in LAMS:
        t = tracks[lam]
        ax[0].plot(t[:, 1], t[:, 2], '-', color=cols[lam], lw=1.1, label=rf'$\lambda_3={lam:g}$'); ax[1].plot(t[:, 0], t[:, 2], '-', color=cols[lam], lw=1.1)
    ax[0].plot(0, 0, 'D', ms=4, color='#333333'); ax[0].axvline(0, color='#bbbbbb', lw=0.6, zorder=0); ax[0].set_xlim(-30, 30); ax[0].set_ylim(-45, 15); ax[0].set_aspect('equal')
    ax[0].set_xlabel('field azimuth (deg)'); ax[0].set_ylabel('field elevation (deg)'); ax[0].legend(fontsize=5.5, frameon=False, loc='lower left', handlelength=1.2)
    pp = np.array([psi0 - 1.2, psi0 + 0.6]); ax[1].plot(pp, -14 + np.degrees((pp - psi0) / 4), 'k--', lw=0.8); ax[1].text(psi0 - 1.2, -36, 'slope 1/4', fontsize=6)
    ax[1].set_xlabel(r'climb phase $\psi$ (rad)'); ax[1].set_ylabel('cusp elevation (deg)'); ax[1].set_ylim(-45, 15)
    R_ = np.array(rows); ax[2].plot(R_[:, 0], R_[:, 1], 'o-', ms=3.5, color='#333333', lw=1)
    ax[2].axhline(0.25, color='#E08A1E', lw=0.8, ls='--'); ax[2].text(0.98, 0.252, 'two waves: 1/4', fontsize=6, ha='right', va='bottom', color='#E08A1E')
    ax[2].set_xlabel(r'weight of the third wave $\lambda_3$'); ax[2].set_ylabel(r'$de^*/d\psi$ at $e^*=-10°$'); ax[2].set_ylim(0, 0.3)
    for a_ in ax:
        a_.xaxis.label.set_size(7.5); a_.yaxis.label.set_size(7.5); a_.tick_params(labelsize=7)
    fig.tight_layout(w_pad=0.6)
    for k, a_ in enumerate(ax):
        a_.text(-0.3, 1.06, 'abc'[k], transform=a_.transAxes, fontweight='bold', fontsize=10)
    fig.savefig(FIG / 'fig32_cusp_two_wave.png', dpi=400); plt.close(fig)
