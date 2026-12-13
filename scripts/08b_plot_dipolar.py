"""Draw fig7_dipolar.png from data/dipolar_*.csv and the snapshots in cache/ written by 08_dipolar.py."""
from _common import *
import numpy as np
import csv
from frt.model import A2, A_LAT

a = A_LAT
a2n = np.linalg.norm(A2)
lc_t = np.array([float(r['Lambda_c_linear']) for r in csv.DictReader(open(DATA / 'dipolar_threshold_along_loop.csv'))])
bulk = {(float(r['f']), float(r['Lambda'])): float(r['transport_per_loop_over_D'])
        for r in csv.DictReader(open(DATA / 'dipolar_bulk.csv'))}
rows = list(csv.DictReader(open(DATA / 'dipolar_clog.csv')))
clog = {lam: np.array([int(r[f'Lambda_{lam}']) for r in rows]) for lam in (0.0, 0.05, 0.1)}
tt = np.arange(1, len(rows) + 1)

fig, ax = plt.subplots(2, 2, figsize=(7.6, 6.0), gridspec_kw=dict(width_ratios=[1.25, 1]))
a_ = ax[0, 0]
a_.axvspan(lc_t.min(), lc_t.max(), color='#EEEEEE', lw=0)
for f, col, m in ((1.0, '#1f5fa8', 'o'), (0.5, '#C25E00', 's')):
    lams = sorted(l for (ff, l) in bulk if ff == f)
    a_.plot(lams, [bulk[(f, l)] for l in lams], marker=m, ms=4, color=col, lw=1.2, label=f'occupancy f = {f:g}')
a_.text(lc_t.max() + 0.01, 0.86, 'grey: linear instability\nwindow along the loop (f = 1)', fontsize=7, color='#6B6B6B', va='center')
a_.set_xlabel(r'$\Lambda=U_{dd}(a)/U_0$'); a_.set_ylabel('transport per loop / |D|')
a_.set_title('bulk: lockstep transport, then collapse', fontsize=8)
a_.legend(fontsize=7, loc='center right', bbox_to_anchor=(1.0, 0.42), frameon=False); a_.set_ylim(-0.08, 1.12)
a_ = ax[0, 1]
X = np.load(CACHE / 'dip_bulk_f1_L0.2.npy')[-1] / a
a_.scatter(X[:, 0], X[:, 1], s=6, color='#1f5fa8', lw=0)
a_.set_xlim(-7, 7); a_.set_ylim(-7, 9.5); a_.set_aspect('equal')
a_.annotate('', xy=(-3.6, 8.3), xytext=(-6.4, 8.3), arrowprops=dict(arrowstyle='->', lw=1.3, color='#C0392B'))
a_.text(-3.3, 8.3, r'moments $\hat{\mathbf{H}}_\parallel$', fontsize=7, color='#C0392B', va='center')
a_.annotate('', xy=(5.8, 7.0), xytext=(5.8, 9.3), arrowprops=dict(arrowstyle='->', lw=1.3, color='k'))
a_.text(5.3, 8.2, r'$\mathbf{D}$', fontsize=8, ha='right', va='center')
a_.set_xlabel('x / a'); a_.set_ylabel('y / a')
a_.set_title(r'$\Lambda=0.2$: head-to-tail pairs $\perp\,\mathbf{D}$', fontsize=8)
a_ = ax[1, 0]
for lam, col, m in ((0.0, '#6B6B6B', 'o'), (0.05, '#E08A1E', 's'), (0.1, '#C0392B', '^')):
    tot = clog[lam]
    sel = (tot > tot[0]) & (tot < 0.8 * tot.max())
    slope = np.polyfit(tt[sel], tot[sel], 1)[0]
    a_.plot(tt, tot, marker=m, ms=3, lw=1, color=col, label=fr'$\Lambda={lam:g}$: {slope:.1f} per loop')
a_.plot(tt, 5 + 2.5 * (tt - 1), ':', color='#6B6B6B', lw=0.9)
a_.text(20, 30, 'RH, no dipoles\n(2.5 per loop)', fontsize=7, color='#6B6B6B', ha='right', va='top')
a_.set_xlabel('field loops'); a_.set_ylabel('particles at core + stalled')
a_.set_title('a dislocation nucleates the collapse', fontsize=8)
a_.legend(fontsize=7, loc='upper left', frameon=False); a_.set_ylim(0, 85)
a_ = ax[1, 1]
S = np.load(CACHE / 'dip_clog_L0.1.npy'); X = S[-1] / a
stl = np.linalg.norm(S[-1] - S[-2], axis=1) / a2n < 0.5
a_.scatter(X[~stl, 0], X[~stl, 1], s=6, color='#9DB8D9', lw=0, label='moving')
a_.scatter(X[stl, 0], X[stl, 1], s=7, color='#C0392B', lw=0, label='stalled')
a_.plot(0, 0, marker='+', color='k', ms=9, mew=1.5)
a_.set_xlim(-6, 6); a_.set_ylim(-14, 4); a_.set_aspect('equal')
a_.set_xlabel('x / a'); a_.set_ylabel('y / a'); a_.set_title(r'$\Lambda=0.1$, after 20 loops', fontsize=8)
a_.legend(fontsize=7, loc='upper right', markerscale=1.4, handletextpad=0.1, borderaxespad=0.1, frameon=False)
fig.tight_layout()
for k, a_ in enumerate(ax.ravel()):
    bb = a_.get_position()
    fig.text(bb.x0 - 0.06, bb.y1 + 0.025, 'abcd'[k], fontweight='bold', fontsize=10)
fig.savefig(FIG / 'fig7_dipolar.png', dpi=400)
plt.close(fig)
