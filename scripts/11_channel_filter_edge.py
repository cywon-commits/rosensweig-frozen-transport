"""Fig. 10 - why the lens is a puncture, and why the filter edge is sharp.

At the lens direction (drive in plane along Ghat_1) the trap Hessian at the inversion centre is
    H = [[1, kappa], [kappa, 0]],  kappa = (sqrt3 - 27 eta)/8,
i.e. the curvature along the transport direction D vanishes for every eta: the trap is an exactly flat channel
along D (first two Fourier shells; a third shell 2G corrugates it).  The lens (pitchfork) half-width follows from
det H = -kappa^2 + (3/4)(sqrt3 - 3 eta) gamma + O(gamma^2):
    w(eta) = (27 eta - sqrt3)^2 / [48 (sqrt3 - 3 eta)]  rad,   vanishing at eta* = sqrt3/27.
The orientation-filter edge sits at theta = rho for every eta tested, including wide non-pitchfork
bistable regions (eta = 0.18, 0.2): the loop counts the channel point, not the extent of the lens.
Needs data/orientation_filter.csv from script 10.  ~2 min.
"""
from _common import *
import numpy as np
import csv
from frt.model import A1, A2, A_LAT, G, to_lattice, hvec
from frt.transport import small_loop
from frt.harmonics import HPat, refined_minima, lens_halfwidth_pitchfork

a = A_LAT
w_formula = lambda e: np.degrees((27 * e - np.sqrt(3)) ** 2 / (48 * (np.sqrt(3) - 3 * e)))
etas = np.round(np.arange(0, 0.1451, 0.005), 4)
w_num = np.array([lens_halfwidth_pitchfork(e) for e in etas])
with open(DATA / 'lens_width_closed_form.csv', 'w', newline='') as fh:
    w = csv.writer(fh); w.writerow(['eta', 'w_hessian_scan_deg', 'w_closed_form_deg'])
    for e, v in zip(etas, w_num):
        w.writerow([e, round(v, 3), round(w_formula(e), 3)])

# flat channel
Hl = hvec(np.pi / 2, 0.0)
cen = np.linalg.solve(np.stack([G[0], G[1]]), np.array([np.pi, 0.0]))
s = np.linspace(0, 1, 201)
for e in (0.0, 0.1, 0.2):
    Ul = HPat(e).U(cen[None] + s[:, None] * A2[None], Hl)
    print(f'eta={e}: energy variation along the channel {Ul.max() - Ul.min():.1e}', flush=True)


# filter edges for wide lenses
def track_all(pat, L, r0, inner=40):
    r = np.array(r0, float); out = []
    for H in L:
        sc = np.abs(pat.C(H)).max()
        for _ in range(inner):
            r = r - 0.2 * pat.grad(r, H) / sc
        out.append(r.copy())
    return np.array(out)


def passes(pat, rho, theta, T=300):
    L = small_loop(np.pi / 2, np.radians(-theta), np.radians(rho), T=T, sense=+1)
    r0 = np.array([m[0] * A1 + m[1] * A2 for m in refined_minima(pat, L[0], n=24)])
    tr = track_all(pat, np.concatenate([L] * 3), r0)
    d = np.concatenate([to_lattice(tr[2 * T - 1] - tr[T - 1]), to_lattice(tr[3 * T - 1] - tr[2 * T - 1])])
    return np.allclose(d, [0, -1], atol=0.05)


rows = list(csv.DictReader(open(DATA / 'orientation_filter.csv')))
edges = {0.0: {}}
for r in (6, 12, 20, 25, 30):
    edges[0.0][r] = next((int(x['theta_deg']) for x in rows if x[f'rho_{r}'] != 'pass'), 31)
for e in (0.1, 0.18, 0.2):
    pat = HPat(e); edges[e] = {}
    for rho in (20, 30):
        edges[e][rho] = next((th for th in range(0, 31) if not passes(pat, rho, th)), 31)
    print('eta', e, edges[e], flush=True)
with open(DATA / 'filter_edges_vs_eta.csv', 'w', newline='') as fh:
    w = csv.writer(fh); w.writerow(['eta', 'radius_deg', 'first_blocked_theta_deg'])
    for e, d in edges.items():
        for r, v in d.items():
            w.writerow([e, r, v])

# figure
fig, ax = plt.subplots(1, 3, figsize=(7.6, 2.8), gridspec_kw=dict(width_ratios=[1, 0.75, 1]))
a_ = ax[0]
ee = np.linspace(0, 0.145, 300)
a_.plot(ee, w_formula(ee), color='#333333', lw=1.2, label=r'$w=\frac{(27\eta-\sqrt{3})^2}{48(\sqrt{3}-3\eta)}$')
a_.plot(etas, w_num, 'o', ms=3, color='#1f5fa8', label='Hessian scan')
a_.axvline(np.sqrt(3) / 27, color='#6B6B6B', ls=':', lw=0.8)
a_.text(np.sqrt(3) / 27 + 0.003, 3.0, r'$\eta^*=\sqrt{3}/27$', fontsize=7, color='#6B6B6B')
a_.set_xlabel(r'second-harmonic weight $\eta$'); a_.set_ylabel(r'lens half-width $w$ (deg)')
a_.set_title('lens width (closed form)', fontsize=8); a_.set_ylim(-0.2, 4.6)
a_.legend(fontsize=6.5, loc='upper left', frameon=False)
a_ = ax[1]
n = 120
u = np.linspace(-0.5, 1.5, n); U1, U2 = np.meshgrid(u, u)
P = cen[None] + (U1.ravel()[:, None] - 0.5) * np.array([np.pi, 0.0])[None] + (U2.ravel()[:, None] - 0.5) * A2[None]
Z = HPat(0.1).U(P, Hl).reshape(n, n)
cs = a_.contourf(P[:, 0].reshape(n, n) / a, P[:, 1].reshape(n, n) / a, Z, levels=16, cmap='viridis')
a_.axvline(cen[0] / a, color='white', lw=1, ls='--')
a_.annotate('', xy=(cen[0] / a + 0.18, cen[1] / a + 0.9), xytext=(cen[0] / a + 0.18, cen[1] / a - 0.2),
            arrowprops=dict(arrowstyle='->', color='white', lw=1.2))
a_.text(cen[0] / a + 0.24, cen[1] / a + 0.35, r'$\mathbf{D}$', color='white', fontsize=8)
a_.set_aspect('equal'); a_.set_xlabel('x / a'); a_.set_ylabel('y / a')
a_.set_title(r'flat channel, $\eta=0.1$', fontsize=8)
cb = fig.colorbar(cs, ax=a_, fraction=0.046, pad=0.03); cb.set_label(r'$U/U_0$', fontsize=7); cb.ax.tick_params(labelsize=6.5)
a_ = ax[2]
rr = np.linspace(0, 32, 10); a_.plot(rr, rr, color='#333333', lw=1, label=r'$\theta=\rho$')
mk = {0.0: ('o', '#6B6B6B'), 0.1: ('s', '#00a087'), 0.18: ('D', '#E08A1E'), 0.2: ('^', '#C0392B')}
for e, d in edges.items():
    m_, c_ = mk[e]
    a_.plot(list(d.keys()), [v - 0.5 for v in d.values()], m_, ms=4.5, color=c_, mfc='none' if e > 0.15 else c_,
            label=fr'$\eta={e:g}$' + {0.18: ', w=16°', 0.2: ', w=20°'}.get(e, ''))
a_.set_xlabel(r'loop radius $\rho$ (deg)'); a_.set_ylabel(r'filter edge $\theta_c$ (deg)')
a_.set_title(r'sharp edge at $\theta_c=\rho$', fontsize=8)
a_.set_xlim(0, 32); a_.set_ylim(0, 32); a_.legend(fontsize=6.5, loc='lower right', frameon=False, bbox_to_anchor=(1.06, -0.03), handlelength=1.0, labelspacing=0.25, handletextpad=0.4)
fig.tight_layout()
for k, a_ in enumerate(ax):
    a_.text(-0.42 if k == 1 else -0.2, 1.06, 'abc'[k], transform=a_.transAxes, fontweight='bold', fontsize=10)
fig.savefig(FIG / 'fig10_channel_and_filter_edge.png', dpi=400)
plt.close(fig)
