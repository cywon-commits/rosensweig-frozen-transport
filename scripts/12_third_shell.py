"""Fig. 11 - third height harmonic (2G): lens -> point -> fence, and what sets the filter edge.

On the channel line theta_1 = pi a Fourier component k and its mirror image across the line add with relative
phase exp(2 pi i k_x): half-integer k_x cancel, integer k_x survive (k parallel to D is killed by the induced-pattern weight).
The first surviving term is the third shell 2G; it corrugates the channel with period a/2 and gives the
along-channel curvature eps = -3 e3. The inversion-centre Hessian at the lens direction is
    [[1 - 9 e3, kappa], [kappa, -3 e3]],   kappa = (sqrt3 - 27 eta)/8,
and the equatorial half-width of the singular object is
    w = |det0| / det',  det0 = -3 e3 (1 - 9 e3) - kappa^2,  det' = (3/4)(sqrt3 - 3 eta) - 6 sqrt3 e3.
det0 < 0: lens (degenerate inversion pair, pitchfork ends); det0 > 0: the two channel centres are both minima,
mirror-degenerate on the meridian gamma = 0 (a fence with hops of a/2). e3 > 0 (sharp tips) widens the lens.
Filter: the colloid's branch ends in a jump and sign(gamma at the jump) decides pass/block (mirror meridian);
for circular loops the edge sits at theta_c ~ rho - t^2/(2 rho), t = meridional reach of the jump.
Thermal noise blurs the edge (overdamped Langevin, one loop).  ~5 min.
"""
from _common import *
import numpy as np
import csv
from scipy.optimize import curve_fit
from scipy.special import erfc
from frt.model import A1, A2, A_LAT, G, hvec, to_lattice
from frt.transport import small_loop
from frt.harmonics import HPat, refined_minima

C1C = np.linalg.solve(np.stack([G[0], G[1]]), [np.pi, 0.0])
C2C = np.linalg.solve(np.stack([G[0], G[1]]), [np.pi, np.pi])
CC = np.array([C1C, C2C])


def dets(p, g):
    Hs = p.hess(CC, hvec(np.pi / 2, g))
    return np.linalg.det(Hs), Hs[:, 0, 0]


def halfwidth(eta, e3):
    p = HPat(eta, e3)
    reg = 'fence' if dets(p, 0.0)[0][0] > 0 else 'lens'
    for g in np.radians(np.arange(0.01, 30.0001, 0.01)):
        d, xx = dets(p, g)
        if int(((d > 0) & (xx > 0)).sum()) == 1:
            return reg, np.degrees(g)
    return reg, 30.0


def w_closed(eta, e3):
    k = (np.sqrt(3) - 27 * eta) / 8
    d0 = -3 * e3 * (1 - 9 * e3) - k ** 2
    dp = 0.75 * (np.sqrt(3) - 3 * eta) - 6 * np.sqrt(3) * e3
    return np.degrees(abs(d0) / dp)


rows = []
E3 = np.round(np.arange(-0.06, 0.0601, 0.005), 3)
for eta in (0.0, 0.04, 0.1):
    for e3 in E3:
        reg, wn = halfwidth(eta, e3)
        rows.append([eta, e3, reg, round(wn, 3), round(w_closed(eta, e3), 3)])
with open(DATA / 'third_shell_width.csv', 'w', newline='') as fh:
    w = csv.writer(fh); w.writerow(['eta', 'e3', 'regime', 'w_hessian_scan_deg', 'w_closed_form_deg']); w.writerows(rows)
print('widths done', flush=True)


def track_all(p, L, r0, inner=40):
    r = np.array(r0, float); out = []
    for H in L:
        sc = np.abs(p.C(H)).max()
        for _ in range(inner):
            r = r - 0.2 * p.grad(r, H) / sc
        out.append(r.copy())
    return np.array(out)


def loop_once(p, rho, th, T=300):
    """transport over the third loop and the field directions (dbeta, gamma) of jumps > 0.05 a in it"""
    L = small_loop(np.pi / 2, np.radians(-th), np.radians(rho), T=T, sense=+1)
    r0 = np.array([m[0] * A1 + m[1] * A2 for m in refined_minima(p, L[0], n=24)])
    LL = np.concatenate([L] * 3)
    tr = track_all(p, LL, r0)
    d = np.concatenate([to_lattice(tr[2 * T - 1] - tr[T - 1]), to_lattice(tr[3 * T - 1] - tr[2 * T - 1])])
    st = np.linalg.norm(np.diff(tr[2 * T - 1:3 * T], axis=0), axis=2) / A_LAT
    js = [(np.degrees(np.arccos(LL[2 * T + k][2])) - 90, np.degrees(np.arctan2(LL[2 * T + k][1], LL[2 * T + k][0])))
          for k in np.where(st[:, 0] > 0.05)[0]]
    return bool(np.allclose(d, [0, -1], atol=0.05)), js


def merid_t(p, step=0.25):
    for b in np.arange(90, 30, -step):
        if len(refined_minima(p, hvec(np.radians(b), 0.0), n=24)) < 2:
            return 90 - b - step / 2


CASES = [(0.0, 0.0), (0.0, -0.04), (0.0, -0.06), (0.0, 0.05), (0.1, 0.05)]
edges, jrows = {}, []
for eta, e3 in CASES:
    p = HPat(eta, e3)
    t = merid_t(p)
    for rho in (12, 20, 30):
        for th in np.arange(rho - 5, rho + 1.01, 0.25):
            ok, js = loop_once(p, rho, th)
            jrows.append([eta, e3, rho, th, ok, round(js[0][1], 2) if js else ''])
            if not ok:
                edges[(eta, e3, rho)] = (th, t)
                break
    print('edges', eta, e3, {k[2]: v[0] for k, v in edges.items() if k[:2] == (eta, e3)}, 't =', t, flush=True)
with open(DATA / 'third_shell_filter_edges.csv', 'w', newline='') as fh:
    w = csv.writer(fh); w.writerow(['eta', 'e3', 'radius_deg', 'first_blocked_theta_deg', 'meridional_reach_t_deg'])
    for (eta, e3, rho), (th, t) in edges.items():
        w.writerow([eta, e3, rho, th, t])
with open(DATA / 'jump_rule.csv', 'w', newline='') as fh:
    w = csv.writer(fh); w.writerow(['eta', 'e3', 'radius_deg', 'theta_deg', 'passes', 'gamma_at_first_jump_deg'])
    w.writerows(jrows)


def langevin_pass(p, rho, ths, kT, ntraj=100, T=300, tper=16.0, dt=0.1, seed=0):
    rng = np.random.default_rng(seed)
    nsub = int(round(tper / dt))
    Ls = np.array([small_loop(np.pi / 2, np.radians(-th), np.radians(rho), T=T, sense=+1) for th in ths])
    st = []
    for L in Ls:
        m = refined_minima(p, L[0], n=24)[0]
        st.append(m[0] * A1 + m[1] * A2)
    r = np.repeat(np.array(st), ntraj, axis=0); r0 = r.copy()
    idx = np.repeat(np.arange(len(ths)), ntraj)
    for t in range(T):
        Hs = Ls[idx, t]
        z = Hs[:, 2:3] - 1j * (Hs[:, :2] @ p.kh.T)
        C = p.amp * z * z
        for _ in range(nsub):
            g = np.imag(C * np.exp(1j * (r @ p.K.T))) @ p.K
            r = r - g * dt + np.sqrt(2 * kT * dt) * rng.standard_normal(r.shape)
    d = to_lattice(r - r0)
    ok = np.all(np.abs(d - np.array([0, -1])) < 0.25, axis=1)
    return np.array([ok[idx == i].mean() for i in range(len(ths))])


ths = np.arange(18.0, 21.51, 0.25)
import pickle
_bc = CACHE / 'third_shell_blur.pkl'
if _bc.exists():
    blur = pickle.load(open(_bc, 'rb'))
else:
    blur = {kT: langevin_pass(HPat(0.0), 20, ths, kT) for kT in (0.002, 0.01, 0.03)}
    pickle.dump(blur, open(_bc, 'wb'))
pf = lambda th, th0, dl: 0.5 * erfc((th - th0) / (np.sqrt(2) * dl))
fits = {kT: curve_fit(pf, ths, P, p0=[20, 0.5])[0] for kT, P in blur.items()}
with open(DATA / 'filter_edge_thermal.csv', 'w', newline='') as fh:
    w = csv.writer(fh); w.writerow(['kT_over_U0', 'theta_deg', 'pass_probability'])
    for kT, P in blur.items():
        for th, v in zip(ths, P):
            w.writerow([kT, th, v])
print('thermal fits (centre, width):', {k: np.round(v, 2).tolist() for k, v in fits.items()}, flush=True)

# figure
fig, ax = plt.subplots(1, 3, figsize=(7.4, 2.7))
a_ = ax[0]
cols = {0.0: '#1f5fa8', 0.04: '#00a087', 0.1: '#E08A1E'}
ee = np.linspace(-0.06, 0.06, 400)
for eta in (0.0, 0.04, 0.1):
    R = [r for r in rows if r[0] == eta]
    a_.plot(ee, [w_closed(eta, e) for e in ee], color=cols[eta], lw=1)
    a_.plot([r[1] for r in R if r[2] == 'lens'], [r[3] for r in R if r[2] == 'lens'], 'o', ms=2.6, color=cols[eta], label=fr'$\eta={eta:g}$')
    a_.plot([r[1] for r in R if r[2] == 'fence'], [r[3] for r in R if r[2] == 'fence'], 's', ms=2.6, mfc='none', color=cols[eta])
a_.axvline(0, color='#6B6B6B', lw=0.6, ls=':')
a_.text(-0.064, 0.4, 'fence\n(open)', fontsize=6.5, color='#6B6B6B', va='bottom')
a_.text(0.035, 1.0, 'lens\n(filled)', fontsize=6.5, color='#6B6B6B')
a_.set_xlabel(r'third-shell weight $e_3$'); a_.set_ylabel('half-width (deg)')
a_.set_title('lens, point, fence', fontsize=8); a_.legend(fontsize=6.5, frameon=False, loc='upper center')
a_ = ax[1]
mk = {(0.0, 0.0): ('o', '#6B6B6B'), (0.0, -0.04): ('s', '#7B4B94'), (0.0, -0.06): ('D', '#C0392B'),
      (0.0, 0.05): ('^', '#1f5fa8'), (0.1, 0.05): ('v', '#00a087')}
rr = np.linspace(10, 32, 50)
for key, (m_, c_) in mk.items():
    E = {k[2]: v for k, v in edges.items() if k[:2] == key}
    if not E:
        continue
    t = list(E.values())[0][1]
    a_.plot(list(E), [v[0] - 0.125 - r for r, v in E.items()], m_, ms=4, color=c_)
    lab = (fr'$e_3={key[1]:+g}$' if key[1] else r'$e_3=0$') + (fr', $\eta={key[0]:g}$' if key[0] else '')
    a_.text(32.3, E[30][0] - 0.125 - 30, lab, fontsize=6.2, color=c_, va='center')
    if key[1] <= 0:
        a_.plot(rr, -np.degrees(np.radians(t) ** 2 / (2 * np.radians(rr))), color=c_, lw=0.8, ls='--')
a_.axhline(0, color='#333333', lw=0.6)
a_.set_xlabel(r'loop radius $\rho$ (deg)'); a_.set_ylabel(r'$\theta_c-\rho$ (deg)')
a_.set_title(r'edge shift; dashed $-t^2/2\rho$', fontsize=8); a_.set_xlim(9, 46); a_.set_xticks([10, 20, 30])
a_.text(10, -3.9, r'$\eta=0$ unless noted', fontsize=6.2, color='#6B6B6B')
a_ = ax[2]
for (kT, P), c_ in zip(blur.items(), ['#1f5fa8', '#E08A1E', '#C0392B']):
    a_.plot(ths, P, 'o', ms=3, color=c_, label=f'{kT:g}')
    tf = np.linspace(ths[0], ths[-1], 200)
    a_.plot(tf, pf(tf, *fits[kT]), color=c_, lw=0.8)
a_.set_xlabel(r'misorientation $\theta$ (deg), $\rho=20°$'); a_.set_ylabel('pass probability')
a_.set_title('thermal blur of the edge', fontsize=8); a_.legend(fontsize=6.5, frameon=False, loc='lower left', title=r'$k_BT/U_0$', title_fontsize=6.5)
fig.tight_layout()
for k, a_ in enumerate(ax):
    a_.text(-0.2, 1.06, 'abc'[k], transform=a_.transAxes, fontweight='bold', fontsize=10)
fig.savefig(FIG / 'fig11_third_shell.png', dpi=400)
plt.close(fig)
