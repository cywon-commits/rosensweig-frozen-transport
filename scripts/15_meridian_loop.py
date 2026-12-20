"""Fig. 14 - the meridian loop: an orientation filter whose edge sits at theta_c = rho for any cone shape.

Pass/block is decided by the sign of the azimuth at which the colloid's branch ends in a jump (5.10).
A spherical-rectangle loop whose legs cross the equator along meridians (azimuth g0 +- rho, latitudes
+-B) makes that azimuth exactly rho - theta, so theta_c = rho once B exceeds the jump's meridional reach t.
The gap between the circle edge and the meridian edge, rho - theta_c(circle) ~ t^2/(2 rho), reads t and
hence the cone-tip harmonic e3 from transport alone.  Needs data/third_shell_filter_edges.csv (script 12).
~5 min.
"""
from _common import *
import numpy as np
import csv
from frt.model import A1, A2, hvec, to_lattice
from frt.transport import small_loop, rect_loop
from frt.harmonics import HPat, refined_minima

T = 300


def track_all(p, L, r0, inner=40):
    r = np.array(r0, float); out = []
    for H in L:
        sc = np.abs(p.C(H)).max()
        for _ in range(inner):
            r = r - 0.2 * p.grad(r, H) / sc
        out.append(r.copy())
    return np.array(out)


def passes(p, L):
    n = len(L)
    r0 = np.array([m[0] * A1 + m[1] * A2 for m in refined_minima(p, L[0], n=24)])
    tr = track_all(p, np.concatenate([L] * 3), r0)
    d = np.concatenate([to_lattice(tr[2 * n - 1] - tr[n - 1]), to_lattice(tr[3 * n - 1] - tr[2 * n - 1])])
    return bool(np.allclose(d, [0, -1], atol=0.05))


def edge(p, mk, lo, hi, step=0.25):
    for th in np.arange(lo, hi + 1e-9, step):
        if not passes(p, mk(th)):
            return th
    return None


rect = lambda rho, B: (lambda th: rect_loop(np.pi / 2, np.radians(-th), np.radians(rho), np.radians(B), T=T))
circ = lambda rho: (lambda th: small_loop(np.pi / 2, np.radians(-th), np.radians(rho), T=T, sense=+1))

CASES = [(0.0, 0.0), (0.0, -0.04), (0.0, -0.06), (0.0, 0.05), (0.1, 0.05)]
circle = {}
for r in csv.DictReader(open(DATA / 'third_shell_filter_edges.csv')):
    circle[(float(r['eta']), float(r['e3']), int(r['radius_deg']))] = float(r['first_blocked_theta_deg'])
import pickle
_cache = CACHE / 'meridian_loop.pkl'
if _cache.exists():
    mer, Bdep, cal, NM = pickle.load(open(_cache, 'rb'))
    CASES = []
else:
    mer = None
if mer is None:
    mer = {}
for eta, e3 in CASES:
    p = HPat(eta, e3)
    for rho in (12, 20, 30):
        mer[(eta, e3, rho)] = edge(p, rect(rho, 20), rho - 2, rho + 1.5)
    print('meridian edges', eta, e3, [mer[(eta, e3, r)] for r in (12, 20, 30)], flush=True)

if not _cache.exists():
    Bdep = {}
for eta, e3, Bs in ([] if _cache.exists() else [(0.0, 0.05, (4, 8, 12, 16, 20)), (0.0, -0.06, (3, 5, 8, 12))]):
    p = HPat(eta, e3)
    for B in Bs:
        Bdep[(eta, e3, B)] = edge(p, rect(20, B), 15.5, 20.5)
    print('B dependence', eta, e3, [Bdep[(eta, e3, B)] for B in Bs], flush=True)

if not _cache.exists():
    cal = {}
for e3 in ([] if _cache.exists() else (-0.06, -0.04, -0.02, 0.0, 0.02, 0.04, 0.06)):
    p = HPat(0.0, e3)
    tc, tm = edge(p, circ(20), 15.5, 20.5), edge(p, rect(20, 20), 19.0, 20.5)
    cal[e3] = (tc, tm, np.degrees(np.sqrt(2 * np.radians(20) * np.radians(tm - tc))))
print('calibration', cal, flush=True)

# bistable region (two or more minima) around the lens for e3 = +0.05, for the sketch
pmap = HPat(0.0, 0.05)
gg, bb = np.arange(-28, 18.01, 1.0), np.arange(-24, 24.01, 1.0)
if not _cache.exists():
    NM = np.array([[len(refined_minima(pmap, hvec(np.radians(90 + b), np.radians(g)), n=20)) for g in gg] for b in bb])
    pickle.dump((mer, Bdep, cal, NM), open(_cache, 'wb'))

with open(DATA / 'meridian_loop_edges.csv', 'w', newline='') as fh:
    w = csv.writer(fh); w.writerow(['eta', 'e3', 'radius_deg', 'circle_first_blocked_deg', 'meridian_first_blocked_deg_B20'])
    for k in mer:
        w.writerow([*k, circle.get(k, ''), mer[k]])
with open(DATA / 'meridian_loop_B_and_calibration.csv', 'w', newline='') as fh:
    w = csv.writer(fh); w.writerow(['kind', 'eta', 'e3', 'B_deg', 'circle_edge_deg', 'meridian_edge_deg', 't_inferred_deg'])
    for (eta, e3, B), v in Bdep.items():
        w.writerow(['B_dependence_rho20', eta, e3, B, '', v, ''])
    for e3, (tc, tm, t) in cal.items():
        w.writerow(['calibration_rho20_B20', 0.0, e3, 20, tc, tm, round(t, 2)])

fig, ax = plt.subplots(1, 4, figsize=(7.6, 2.4), gridspec_kw=dict(width_ratios=[1.05, 1, 1, 1]))
a_ = ax[0]
a_.contourf(gg, bb, (NM >= 2).astype(float), levels=[0.5, 1.5], colors=['#E9D8B4'])
th, rho = 6, 20                                 # a grain rotated by 6 deg, seen in its own frame
for L, c_, lab in [(small_loop(np.pi / 2, np.radians(-th), np.radians(rho), T=400), '#1f5fa8', 'circle'),
                   (rect_loop(np.pi / 2, np.radians(-th), np.radians(rho), np.radians(20), T=400), '#C0392B', 'meridian')]:
    b_ = np.degrees(np.arccos(L[:, 2])) - 90; g_ = np.degrees(np.arctan2(L[:, 1], L[:, 0]))
    a_.plot(np.append(g_, g_[0]), np.append(b_, b_[0]), color=c_, lw=1.1, label=lab)
a_.axvline(0, color='#6B6B6B', lw=0.6, ls=':')
a_.plot(0, 0, '+', color='#333333', ms=6)
a_.set_xlim(-28, 18); a_.set_ylim(24, -24); a_.set_aspect('equal')
a_.set_xlabel(r'azimuth $\gamma$ (deg)'); a_.set_ylabel(r'latitude $\delta\beta$ (deg)')
a_.set_title('blue circle, red meridian', fontsize=8)
a_ = ax[1]
mk = {(0.0, 0.0): ('o', '#6B6B6B'), (0.0, -0.04): ('s', '#7B4B94'), (0.0, -0.06): ('D', '#C0392B'),
      (0.0, 0.05): ('^', '#1f5fa8'), (0.1, 0.05): ('v', '#00a087')}
for key, (m_, c_) in mk.items():
    rs = [12, 20, 30]
    a_.plot(rs, [circle[(*key, r)] - r for r in rs], m_, ms=3.6, color=c_, mfc='none')
    a_.plot(rs, [mer[(*key, r)] - r for r in rs], m_, ms=3.6, color=c_)
a_.axhline(0, color='#333333', lw=0.6)
a_.set_xlabel(r'loop radius $\rho$ (deg)'); a_.set_ylabel(r'$\theta_c-\rho$ (deg)')
a_.set_title('open circle, filled meridian', fontsize=8); a_.set_xticks([12, 20, 30])
a_ = ax[2]
for (key, c_, m_) in [((0.0, 0.05), '#1f5fa8', '^'), ((0.0, -0.06), '#C0392B', 'D')]:
    Bs = sorted(B for (e, f, B) in Bdep if (e, f) == key)
    a_.plot(Bs, [Bdep[(*key, B)] - 20 for B in Bs], m_ + '-', ms=3.6, lw=0.8, color=c_,
            label=fr'$e_3={key[1]:+g}$')
a_.axhline(0, color='#333333', lw=0.6)
a_.set_xlabel(r'leg half-length $B$ (deg)'); a_.set_ylabel(r'$\theta_c-\rho$ (deg)')
a_.set_title(r'$\rho=20°$: needs $B>t$', fontsize=8); a_.legend(fontsize=6.2, frameon=False, loc='lower right')
a_ = ax[3]
E3 = sorted(cal)
a_.plot(E3, [cal[e][1] - cal[e][0] for e in E3], 'o-', ms=3.6, lw=0.8, color='#333333')
a_.set_xlabel(r'third-shell weight $e_3$'); a_.set_ylabel('edge gap (deg)')
a_.set_title(r'gap, $\rho=20°$, $\eta=0$', fontsize=8)
fig.tight_layout()
for k, a_ in enumerate(ax):
    a_.text(-0.3, 1.08, 'abcd'[k], transform=a_.transAxes, fontweight='bold', fontsize=10)
fig.savefig(FIG / 'fig14_meridian_loop.png', dpi=400)
plt.close(fig)
