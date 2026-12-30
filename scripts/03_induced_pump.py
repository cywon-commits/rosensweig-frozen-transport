"""Fig. 3 - induced pattern: small loops around the equatorial lenses each pump one nearest-neighbour
vector, smoothly (no bistable crossing).  Also writes the lens-loop table.  ~30 s.
"""
from _common import *
import numpy as np
import csv
from frt.model import A1, A2, coeffs
from frt.transport import small_loop, transport, displacement_per_loop

with open(DATA / 'lens_loops.csv', 'w', newline='') as f:
    w = csv.writer(f); w.writerow(['lens_azimuth_deg', 'radius_deg', 'sense', 'n1', 'n2'])
    for g0 in (0, 60, 120, 30):
        for rad in (4, 10):
            for sense in (1, -1):
                d = displacement_per_loop(small_loop(np.pi / 2, np.radians(g0), np.radians(rad), sense=sense), 1.0, nper=2)[0][1]
                w.writerow([g0, rad, sense, int(round(d[0])), int(round(d[1]))])

fig, ax = plt.subplots(figsize=(6.2, 5.4))
pts = np.array([i * A1 + j * A2 for i in range(-3, 4) for j in range(-3, 4)])
ax.plot(pts[:, 0], pts[:, 1], '^', color='#999', ms=6, label='spike tips')
from frt.transport import transport as _tr
from frt.model import gradU
for g0, col in ((0, C1), (60, C2), (120, C3)):
    L = small_loop(np.pi / 2, np.radians(g0), np.radians(6))
    c = coeffs(L[0], 1.0)
    r0 = np.array([[0.3, 0.3]])
    for _ in range(2000):
        r0 = r0 - 0.25 * gradU(r0, c) / np.abs(c).max()
    tr = _tr(np.concatenate([L] * 2), r0, 1.0)[:, 0]
    ax.plot(tr[:, 0], tr[:, 1], color=col, lw=2, label=f'loop around lens at γ={g0}°')
    ax.plot(*tr[-1], 'o', color=col, ms=6)
ax.set_aspect('equal'); ax.set_xlim(-14, 24); ax.set_ylim(-20, 16)
ax.set_xticks([]); ax.set_yticks([])
ax.set_title('Induced pattern: one small field loop (6°) around each lens\n'
             'moves the particle by one nearest-neighbour vector (2 loops shown)', fontsize=9.5, color=INK)
ax.legend(frameon=False, fontsize=8, loc='upper left')
fig.tight_layout()
fig.savefig(FIG / 'fig3_induced_pump.png')
plt.close(fig)
