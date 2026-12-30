"""Fig. 1 - bistability maps of the control sphere (remanent / mixed rho=1.2 / induced).

Blue = two coexisting minima; fences are its boundary.  ~45 s.
"""
from _common import *
import numpy as np
from frt.model import hvec, coeffs, count_minima, lam_of_rho
from frt.lens import beta_star, gamma_c

nb, ng = 181, 361
B = np.linspace(0.0005, np.pi - 0.0005, nb)
Gm = np.linspace(0, 2 * np.pi, ng)
BB, GG = np.meshgrid(B, Gm, indexing='ij')
Hs = hvec(BB, GG).reshape(-1, 3)

cases = [('remanent', 0.0, None), ('rho12', lam_of_rho(1.2), 1.2), ('induced', 1.0, np.inf)]
maps = {}
for tag, lam, _ in cases:
    maps[tag] = count_minima(coeffs(Hs, lam)).reshape(nb, ng)
    print(tag, 'fraction bistable', round(float(np.mean(maps[tag] >= 2)), 4))
np.savez(CACHE / 'maps.npz', B=B, Gm=Gm, **maps)

Bd, Gd = np.degrees(B), np.degrees(Gm)
titles = {'remanent': r'(a) remanent only, $\rho=0$',
          'rho12': r'(b) mixed, $\rho\kappa=1.2$',
          'induced': r'(c) induced only, $\rho\to\infty$'}
fig, ax = plt.subplots(1, 3, figsize=(13, 3.9), sharey=True)
for a, (tag, lam, rho) in zip(ax, cases):
    m = (maps[tag] >= 2).astype(float)
    a.imshow(m, extent=[0, 360, 180, 0], aspect='auto',
             cmap=matplotlib.colors.ListedColormap(['white', C1]), vmin=0, vmax=1, interpolation='nearest')
    if rho is not None:
        bs = 90.0 if np.isinf(rho) else np.degrees(beta_star(rho))
        gc = gamma_c(0.0 if np.isinf(rho) else 1 / (2 * rho))
        a.axhline(bs, color=C2, lw=1, ls='--')
        for g0 in range(0, 361, 60):
            a.plot([g0 - gc, g0 + gc], [bs, bs], color=C1, lw=4, solid_capstyle='round')
        a.text(150, bs - 5, r'$\cos\beta^*=-1/[(1+\kappa)\rho]$', ha='right', va='bottom', fontsize=8, color=INK)
    a.set_title(titles[tag], fontsize=10, color=INK)
    a.set_xlabel(r'field azimuth $\gamma$ (deg)')
    a.set_xticks(range(0, 361, 60)); a.set_yticks(range(0, 181, 30))
ax[0].set_ylabel(r'field polar angle $\beta$ (deg)')
ax[0].text(180, 160, 'bistable cap\n(B/C pair)', ha='center', color='white', fontsize=9)
ax[2].text(180, 140, 'lenses: half-width $\\gamma_c$=2.05°\n(drawn enlarged)', ha='center', fontsize=8, color=INK)
fig.suptitle('Control-space map: blue = two coexisting minima (fences are its boundary)',
             fontsize=10, color=INK, x=0.01, ha='left')
fig.tight_layout()
fig.savefig(FIG / 'fig1_control_space.png')
plt.close(fig)
