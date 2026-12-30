"""Fig. 2 - (a) transport per vertical-plane rotation vs rho*kappa (step 1 -> 2 at rho*kappa = 1);
(b) lens latitude and half-width vs rho.  Also writes the azimuth-sector table for remanent / induced.  ~3 min.
"""
from _common import *
import numpy as np
import csv
from frt.model import lam_of_rho
from frt.transport import great_circle, displacement_per_loop
from frt.lens import beta_star, gamma_c, EPS_MERGE

# (a) transport per turn across the transition
rk = np.round(np.concatenate([np.arange(0.2, 0.95, 0.1), np.arange(0.95, 1.06, 0.01), np.arange(1.1, 3.01, 0.2)]), 3)
rows = []
for kap in (1.0, 0.6):
    for x in rk:
        rho = x / kap
        d = displacement_per_loop(great_circle(np.radians(30), T=600), lam_of_rho(rho), kappa=kap, nper=2)[0][1]
        rows.append((kap, x, float(np.linalg.norm(d))))
with open(DATA / 'transport_vs_rho.csv', 'w', newline='') as f:
    w = csv.writer(f); w.writerow(['kappa', 'rho_kappa', 'lattice_vectors_per_turn']); w.writerows(rows)

# azimuth sectors of the vertical-plane rotation
with open(DATA / 'great_circle_sectors.csv', 'w', newline='') as f:
    w = csv.writer(f); w.writerow(['pattern', 'azimuth_deg', 'n1', 'n2'])
    for name, lam in (('remanent', 0.0), ('induced', 1.0)):
        for g0 in range(0, 181, 5):
            d = displacement_per_loop(great_circle(np.radians(g0), T=600), lam, nper=2)[0][1]
            w.writerow([name, g0, int(round(d[0])), int(round(d[1]))])

# (b) lens geometry, closed form
rho = np.logspace(np.log10(0.52), 2, 400)
eps = 1 / (2 * rho)
bst = np.degrees(np.arccos(-eps))
gcs = np.array([gamma_c(e) for e in eps])
with open(DATA / 'lens_geometry.csv', 'w', newline='') as f:
    w = csv.writer(f); w.writerow(['rho', 'beta_star_deg', 'gamma_c_deg'])
    for r_, b_, g_ in zip(rho, bst, gcs):
        w.writerow([f'{r_:.5g}', f'{b_:.5g}', f'{g_:.5g}'])

T = np.array(rows)
fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.8))
a = ax[0]
k1 = T[T[:, 0] == 1.0]; k6 = T[T[:, 0] == 0.6]
a.step(k1[:, 1], k1[:, 2], where='post', color=C1, lw=2, label=r'$\kappa=1$')
a.plot(k6[:, 1], k6[:, 2], 'o', ms=4, mfc='none', mec=C2, label=r'$\kappa=0.6$')
a.axvline(1, color='#999', lw=1, ls=':'); a.set_ylim(0, 2.5); a.set_yticks([0, 1, 2])
a.set_xlabel(r'$\rho\kappa=\chi_\perp H_0/M_r$'); a.set_ylabel('lattice vectors per turn')
a.set_title('(a) transport per vertical-plane field rotation', fontsize=10, color=INK)
a.legend(frameon=False, loc='lower right'); a.grid(color=GRID, lw=.6)
a = ax[1]
a.plot(rho, bst - 90, color=C1, lw=2, label=r'$\beta^*-90°$  (lens latitude)')
a.plot(rho, gcs, color=C2, lw=2, label=r'$\gamma_c$  (lens half-width)')
a.plot([1.2, 3], [5.75, 2.4], 's', ms=6, mfc='none', mec=INK, label='numerical check')
a.axhline(2.051, color=C2, lw=1, ls=':'); a.text(60, 2.4, '2.05°', color=INK, fontsize=8)
a.axvline(1 / (2 * EPS_MERGE), color='#999', lw=1, ls=':')
a.text(0.8, 44, 'ring→lenses\n$\\cos^2\\beta^*=3/7$', fontsize=8, color=INK)
a.set_xscale('log'); a.set_xlabel(r'$\rho$  ($\kappa=1$)'); a.set_ylabel('degrees')
a.set_title('(b) geometry of the symmetric-latitude lenses', fontsize=10, color=INK)
a.legend(frameon=False, fontsize=8); a.grid(color=GRID, lw=.6)
fig.tight_layout()
fig.savefig(FIG / 'fig2_transition.png')
plt.close(fig)
print('step position (kappa=1):', k1[np.argmax(k1[:, 2] > 1.5), 1])
