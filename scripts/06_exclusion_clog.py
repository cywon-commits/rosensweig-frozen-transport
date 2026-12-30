"""Fig. 5 - excluded volume turns the quantized dislocation sink into a clog.

Induced pattern, dislocation b = a1, lens loop with perfect-lattice transport +a2 (ideal sink rate +1).
Particles fill minima with probability f; soft-core exclusion of range sigma.
After the core fills (4-5 particles) a compressed single-file queue grows upstream; its growth per loop
follows Rankine-Hugoniot  dN/dloop = f rho_j / (rho_j - f),  rho_j = a / sigma (particles per site).
Needs cache/disl_g0_s-1.npy from script 04 for panel a.  ~6 min.
"""
from _common import *
import numpy as np
import csv
from frt.model import A1, A2, A_LAT, coeffs, Pattern
from frt.transport import small_loop, drive
from frt.interact import populate_rect, drive_excl

a = A_LAT
a2n = np.linalg.norm(A2)
disl = Pattern(b=A1, rc=(0.0, 0.0), xi=1.5)
L = small_loop(np.pi / 2, 0.0, np.radians(6), T=200, sense=-1)
c0 = coeffs(L[0], 1.0)
SITES = populate_rect(disl, c0, -12 * a, 12 * a, -30 * a, 6 * a, a / 5)
u = np.random.default_rng(2).random(len(SITES))
NL = 30
cases = [(1.0, 0.6), (0.75, 0.6), (0.5, 0.6), (1.0, 0.35), (0.5, 0.0)]
res = {}
for f, s in cases:
    P = SITES[u < f].copy()
    snaps = [P.copy()]
    for k in range(NL):
        P = drive_excl(disl, L, P, s * a) if s > 0 else drive(disl, L, P, inner=25)
        snaps.append(P.copy())
    S = np.array(snaps)
    np.save(CACHE / f'excl_f{f}_s{s}.npy', S)
    steps = np.linalg.norm(S[1:] - S[:-1], axis=2) / a2n
    nj, nc = [], []
    for t in range(1, len(S)):
        X = S[t]
        inc = np.hypot(X[:, 0], X[:, 1]) < a
        col = (steps[t - 1] < 0.5) & ~inc & (np.abs(X[:, 0]) < a) & (X[:, 1] < -0.5 * a)
        nj.append(int(col.sum()))
        nc.append(int(inc.sum()))
    res[(f, s)] = (np.array(nj), np.array(nc), S)
    print(f, s, 'core', nc[::5], 'jam', nj[::5], flush=True)

rows, rh = [], {}
t = np.arange(1, NL + 1)
for key in [(1.0, 0.6), (0.75, 0.6), (0.5, 0.6), (1.0, 0.35)]:
    f, s = key
    nj, nc, S = res[key]
    tot = nj + nc
    sel = (nj > 0) & (tot < 0.8 * tot.max())
    slope = np.polyfit(t[sel], tot[sel], 1)[0]
    rho = a / (s * a)
    pred = f * rho / (rho - f)
    rh[key] = (slope, pred)
    rows.append([f, s, round(slope, 3), round(pred, 3)])
with open(DATA / 'exclusion_clog.csv', 'w', newline='') as fh:
    w = csv.writer(fh)
    w.writerow(['f', 'sigma_over_a', 'clog_growth_fitted_per_loop', 'rankine_hugoniot_per_loop'])
    w.writerows(rows)
with open(DATA / 'exclusion_clog_timeseries.csv', 'w', newline='') as fh:
    w = csv.writer(fh)
    w.writerow(['f', 'sigma_over_a', 'loop', 'core', 'stalled_in_approach_column'])
    for (f, s), (nj, nc, _) in res.items():
        for k in range(NL):
            w.writerow([f, s, k + 1, nc[k], nj[k]])

tsnap = 12
fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.8), gridspec_kw=dict(width_ratios=[1, 1, 1.45]))
for k, (src, ttl) in enumerate([(CACHE / 'disl_g0_s-1.npy', 'no exclusion'), (CACHE / 'excl_f1.0_s0.6.npy', r'exclusion $\sigma=0.6a$')]):
    S = np.load(src)[:tsnap + 1]
    X = S[-1] / a
    stp = np.linalg.norm(S[-1] - S[-2], axis=1) / a2n
    inc = np.hypot(X[:, 0], X[:, 1]) < 1
    stl = (stp < 0.5) & ~inc
    a_ = ax[k]
    a_.scatter(X[~stl & ~inc, 0], X[~stl & ~inc, 1], s=6, color='#9DB8D9', lw=0, label='moving')
    a_.scatter(X[stl, 0], X[stl, 1], s=9, color='#E08A1E', lw=0, label='stalled')
    a_.scatter(X[inc, 0], X[inc, 1], s=9, color='#1f5fa8', lw=0, label='at core')
    a_.plot(0, 0, marker='+', color='#C0392B', ms=9, mew=1.5)
    a_.text(0.5, 0.015, f'{inc.sum()} at core, {stl.sum()} stalled', transform=a_.transAxes, ha='center', va='bottom',
            fontsize=7, bbox=dict(fc='white', ec='none', pad=0.6))
    a_.set_xlim(-4, 4); a_.set_ylim(-9.5, 3.2); a_.set_aspect('equal')
    a_.set_title(ttl, fontsize=8); a_.set_xlabel('x / a')
    if k == 0:
        a_.set_ylabel('y / a')
    else:
        a_.set_yticklabels([])
    a_.text(-0.18, 1.02, 'ab'[k], transform=a_.transAxes, fontweight='bold', fontsize=10)
ax[0].legend(loc='lower left', bbox_to_anchor=(0.0, 0.09), fontsize=6.5, handletextpad=0.1, borderaxespad=0.0, markerscale=1.4, labelspacing=0.2, frameon=False)
a_ = ax[2]
sty = [((1.0, 0.6), 'o', r'$f=1,\ \sigma=0.6a$', '#C25E00', 35.5), ((1.0, 0.35), 'D', r'$f=1,\ \sigma=0.35a$', '#7B4B94', 31.5),
       ((0.75, 0.6), 's', r'$f=0.75,\ \sigma=0.6a$', '#E08A1E', 26.5), ((0.5, 0.6), '^', r'$f=0.5,\ \sigma=0.6a$', '#B08A3E', 17.5)]
for key, m, lab, col, yl in sty:
    nj, nc, _ = res[key]
    tot = nj + nc
    a_.plot(t, tot, marker=m, ms=2.8, lw=1, color=col)
    i0 = np.argmax(nj > 0)
    slope_rh = rh[key][1]
    tl = np.linspace(t[i0], min(30, t[i0] + (tot.max() - tot[i0]) / slope_rh), 20)
    a_.plot(tl, tot[i0] + slope_rh * (tl - t[i0]), color=col, lw=0.8, ls=':')
    a_.text(31, yl, lab + f': {rh[key][0]:.2f} vs {slope_rh:.2f}', fontsize=6.5, color=col, va='center')
nj, nc, _ = res[(0.5, 0.0)]
a_.plot(t, nc, color='#1f5fa8', lw=1.3, ls='--')
a_.text(31, 12.5, r'$f=0.5$, no exclusion', fontsize=6.5, color='#1f5fa8', va='center')
a_.set_xlim(0, 30.5); a_.set_ylim(0, 37)
a_.set_xlabel('field loops'); a_.set_ylabel('particles at core + stalled')
a_.set_title('clog growth: fitted vs RH (dotted)', fontsize=8, loc='right')
a_.text(-0.18, 1.02, 'c', transform=a_.transAxes, fontweight='bold', fontsize=10)
fig.tight_layout(); fig.subplots_adjust(right=0.79)
fig.savefig(FIG / 'fig5_exclusion_clog.png', dpi=400)
plt.close(fig)
