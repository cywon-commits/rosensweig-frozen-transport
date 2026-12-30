"""Fig. 6 - grain boundaries.

(a) low-angle tilt boundary = array of dislocations (b = a1, spacing 5a): a line sink absorbing
    (b x D).z / A_cell per dislocation per loop; transparent for D || b.
(b, c) high-angle boundary between grains rotated by theta: a lens loop of radius r_L moves only grains
    whose lens lies inside it, so transport stops at boundaries with theta >~ r_L (orientation filter).
Induced pattern, non-interacting particles.  ~4 min.
"""
from _common import *
import numpy as np
import csv
from frt.model import A1, A_LAT, coeffs
from frt.transport import small_loop, drive
from frt.interact import MultiPattern, populate_rect, TwoGrain, drive_two_grain, populate_grain1

a = A_LAT
# (a) dislocation array
ehat = np.array([np.cos(np.radians(120)), np.sin(np.radians(120))])
cores = [k * 5 * a * ehat for k in range(4)]
mp = MultiPattern(A1, cores)
loops = {'D=a2': small_loop(np.pi / 2, 0.0, np.radians(6), T=200, sense=-1),
         'D=a1 (parallel to b)': small_loop(np.pi / 2, np.radians(120), np.radians(6), T=200, sense=+1)}
counts = {}
for name, LL in loops.items():
    P = populate_rect(mp, coeffs(LL[0], 1.0), -13 * a, 5 * a, -20 * a, 20 * a, a / 5)
    cnt = []
    for k in range(13):
        dmin = np.min([np.hypot(*(P - rc).T) for rc in cores], axis=0)
        cnt.append(int((dmin < a).sum()))
        P = drive(mp, LL, P, inner=25)
    counts[name] = cnt
    print(name, cnt, flush=True)
with open(DATA / 'grain_boundary_line_sink.csv', 'w', newline='') as fh:
    w = csv.writer(fh); w.writerow(['loop'] + list(counts))
    for k in range(13):
        w.writerow([k] + [counts[n][k] for n in counts])

# (b) misorientation filter
Lf = small_loop(np.pi / 2, np.radians(120), np.radians(6), T=200, sense=+1)   # transport a1 in grain 1
thetas = [0, 2, 3, 4, 5, 6, 7, 8, 9, 10, 15, 30]
trans, snaps = [], {}
for th in thetas:
    tg = TwoGrain(np.radians(th))
    P = populate_grain1(tg, Lf[0])
    for k in range(14):
        P = drive_two_grain(tg, Lf, P)
    trans.append(float(np.mean(P[:, 0] > 2 * a)))
    if th in (2, 10):
        snaps[th] = P.copy()
    print('theta', th, trans[-1], flush=True)
with open(DATA / 'grain_boundary_transmission.csv', 'w', newline='') as fh:
    w = csv.writer(fh); w.writerow(['misorientation_deg', 'fraction_beyond_2a', 'relative_to_theta0'])
    for th, T in zip(thetas, trans):
        w.writerow([th, round(T, 3), round(T / trans[0], 3)])

fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.7), gridspec_kw=dict(width_ratios=[1, 1, 1.25]))
tt = np.arange(13)
c_s, c_t = counts['D=a2'], counts['D=a1 (parallel to b)']
a_ = ax[0]
a_.plot(tt, c_s, 'o-', ms=3, color='#1f5fa8'); a_.plot(tt, c_t, '^-', ms=3, color='#6B6B6B')
a_.plot(tt, c_s[0] + 4 * tt, ':', color='#1f5fa8', lw=0.9)
a_.text(1, 58, r'$\mathbf{D}=\mathbf{a}_2$: +4 per loop' + '\n(4 dislocations)', fontsize=7, color='#1f5fa8', va='top')
a_.text(12, 7, r'$\mathbf{D}\parallel\mathbf{b}$: transparent', fontsize=7, color='#6B6B6B', ha='right')
a_.set_xlabel('field loops'); a_.set_ylabel('particles at the 4 cores')
a_.set_title('low-angle: line sink', fontsize=8); a_.set_ylim(0, 66)
a_ = ax[1]
a_.axvspan(6 - 2.05, 6 + 2.05, color='#EEEEEE', lw=0)
a_.plot(thetas, np.array(trans) / trans[0], 'o-', ms=3.5, color='#C25E00')
a_.axvline(6, color='#6B6B6B', lw=0.8, ls='--')
a_.text(6.3, 0.93, 'loop radius 6°', fontsize=7, color='#6B6B6B')
a_.text(6.3, 0.80, r'grey: $\pm\gamma_c$', fontsize=7, color='#6B6B6B')
a_.set_xlabel(r'misorientation $\theta$ (deg)'); a_.set_ylabel(r'transmission (rel. to $\theta=0$)')
a_.set_title('high-angle: orientation filter', fontsize=8); a_.set_xlim(-0.5, 16); a_.set_ylim(-0.05, 1.08)
a_ = ax[2]
for th, col, mk in ((2, '#1f5fa8', 'o'), (10, '#C25E00', 's')):
    P = snaps[th]
    a_.scatter(P[:, 0] / a, P[:, 1] / a, s=7, color=col, marker=mk, lw=0, label=f'θ = {th}°')
a_.axvline(0, color='#333333', lw=0.8)
a_.text(0.3, 13.2, 'grain 2', fontsize=7); a_.text(-0.3, 13.2, 'grain 1', fontsize=7, ha='right')
a_.set_xlim(-6, 14); a_.set_ylim(-2, 14.5); a_.set_aspect('equal')
a_.set_xlabel('x / a'); a_.set_ylabel('y / a'); a_.set_title('after 14 loops', fontsize=8)
a_.legend(loc='lower left', fontsize=6.5, markerscale=1.3, handletextpad=0.1, borderaxespad=0.1)
for k, a_ in enumerate(ax):
    a_.text(-0.18, 1.02, 'abc'[k], transform=a_.transAxes, fontweight='bold', fontsize=10)
fig.tight_layout()
fig.savefig(FIG / 'fig6_grain_boundaries.png', dpi=400)
plt.close(fig)
