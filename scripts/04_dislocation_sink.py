"""Fig. 4 - an edge dislocation (b = a1) as a quantized topological sink / source.

Prediction: particles gathered at the core per loop = (b x D).z / A_cell  (full occupancy).
Induced pattern, ~815 non-interacting particles, 12 lens loops in each of 6 cases.  ~4 min.
"""
from _common import *
import numpy as np
import csv
from frt.model import A1, A2, A_LAT, ACELL, cross2, coeffs, Pattern
from frt.transport import small_loop, drive, populate

a = A_LAT
b = A1.copy()
disl = Pattern(b=b, rc=(0.0, 0.0), xi=1.5)
Dvec = {0: -A2, 60: A1 - A2, 120: A1}        # displacement per loop, sense +1 (perfect lattice)
R, NLOOP = 15 * a, 12

rows = []
for g0 in (0, 60, 120):
    for sense in (+1, -1):
        L = small_loop(np.pi / 2, np.radians(g0), np.radians(6), T=400, sense=sense)
        P = populate(disl, coeffs(L[0], 1.0), R, a / 5)
        snaps = [P.copy()]
        for k in range(NLOOP):
            P = drive(disl, L, P)
            snaps.append(P.copy())
        np.save(CACHE / f'disl_g{g0}_s{sense:+d}.npy', np.array(snaps))
        if g0 == 0:          # stroboscopic positions near the core, for Fig. 3 of the paper
            S_ = np.array(snaps); keep = np.any((np.abs(S_[..., 0]) < 4.2 * a) & (np.abs(S_[..., 1]) < 4.2 * a), axis=0)
            np.save(DATA / f'dislocation_paths_s{sense:+d}.npy', (S_[:, keep] / a).astype(np.float32))
        counts = [int(np.sum(np.hypot(S[:, 0], S[:, 1]) < a)) for S in snaps]
        pred = round(cross2(b, sense * Dvec[g0]) / ACELL)
        rows.append([g0, sense, len(snaps[0]), pred] + counts)
        print(g0, sense, 'pred', pred, 'core counts', counts, flush=True)
with open(DATA / 'dislocation_core_counts.csv', 'w', newline='') as f:
    w = csv.writer(f)
    w.writerow(['lens_azimuth_deg', 'sense', 'n_particles', 'predicted_rate'] + [f'after_{k}' for k in range(NLOOP + 1)])
    w.writerows(rows)

fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.7), gridspec_kw=dict(width_ratios=[1, 1, 1.15]))
W = 3.2
for k, (g0, sense, title) in enumerate([(0, -1, 'loop drives $+\\mathbf{a}_2$: core is a sink'),
                                         (0, +1, 'reversed loop $-\\mathbf{a}_2$: a source')]):
    S = np.load(CACHE / f'disl_g{g0}_s{sense:+d}.npy') / a
    a_ = ax[k]
    inwin = np.any((np.abs(S[..., 0]) < W + 0.5) & (np.abs(S[..., 1]) < W + 0.5), axis=0)
    for p in np.nonzero(inwin)[0]:
        a_.plot(S[:, p, 0], S[:, p, 1], color='#9DB8D9', lw=0.6, zorder=1)
    fin = S[-1]; atcore = np.hypot(fin[:, 0], fin[:, 1]) < 1
    a_.scatter(fin[~atcore, 0], fin[~atcore, 1], s=5, color='#1f5fa8', lw=0, zorder=2)
    a_.plot(0, 0, marker='+', color='#C0392B', ms=9, mew=1.6, zorder=3)
    a_.text(0.25, 0.3, f'{atcore.sum()} at core', fontsize=7, color='#C0392B', zorder=4,
            bbox=dict(fc='white', ec='none', pad=0.5))
    a_.set_xlim(-W, W); a_.set_ylim(-W, W); a_.set_aspect('equal')
    a_.set_xlabel('x / a'); a_.set_title(title, fontsize=8)
    if k == 0:
        a_.set_ylabel('y / a')
    else:
        a_.set_yticklabels([])
    a_.text(-0.18, 1.02, 'ab'[k], transform=a_.transAxes, fontweight='bold', fontsize=10)
a_ = ax[2]
mk = {0: 'o', 60: 's', 120: '^'}
for row in rows:
    g0, sense, pred, cnt = row[0], row[1], row[3], row[4:]
    col = '#1f5fa8' if pred > 0 else ('#E08A1E' if pred < 0 else '#6B6B6B')
    a_.plot(range(len(cnt)), cnt, marker=mk[g0], ms=3.5, lw=1, color=col, mfc='white' if sense < 0 else col)
a_.text(0.3, 14.5, 'sink, rate +1 per loop', fontsize=7, color='#1f5fa8')
a_.text(12.3, 5.3, 'transparent ($\\mathbf{D}\\parallel\\mathbf{b}$)', fontsize=7, ha='right', color='#6B6B6B')
a_.text(12.3, 0.4, 'source', fontsize=7, ha='right', color='#E08A1E')
a_.set_xlabel('field loops'); a_.set_ylabel('particles within $a$ of core')
a_.set_title('rate = $(\\mathbf{b}\\times\\mathbf{D})\\cdot\\hat z/A_c$', fontsize=8)
a_.set_ylim(0, 17.5); a_.set_xlim(-0.5, 12.5)
a_.text(-0.18, 1.02, 'c', transform=a_.transAxes, fontweight='bold', fontsize=10)
fig.tight_layout()
fig.savefig(FIG / 'fig4_dislocation_sink.png', dpi=400)
plt.close(fig)
