"""Why the 30-deg loop leaks even without dipoles (5.18): barriers into the neighbouring rows along the loop.

Perfect induced pattern, first harmonic.  Along each loop (transport +a2) the occupied trap r*(t) is tracked;
for each of its six neighbours r* + d (d = +-a1, +-a2, +-(a1 - a2)) the barrier is estimated on the straight
path with relaxation perpendicular to it.  The two row-neighbour directions (+-a2, along D) are the transport
channel; the other four lead into the neighbouring rows.  Also: the softest Hessian direction relative to D.
Then non-interacting particles at the dislocation core (as script 04) for the 6- and 30-deg loops: a true
sink collects one particle per loop whatever the loop, so any leak must come from interactions.  Last, the
release force: a constant push F on the particle held at (or next to) the core, along +-D and +-perp, and the
smallest F (step 0.01) that moves it more than 0.7a in two loops.  ~8 min.
"""
from _common import *
import numpy as np
import csv
from frt.model import A1, A2, A_LAT, G, coeffs, U, gradU, Pattern
from frt.transport import small_loop, transport, drive, populate

a = A_LAT
NB = {'+a2 (channel)': A2, '-a2 (channel)': -A2, '+a1': A1, '-a1': -A1, '+(a1-a2)': A1 - A2, '-(a1-a2)': A2 - A1}


def barrier(r0, d, c, ns=41, nrel=60):
    e = d / np.linalg.norm(d); p = np.array([-e[1], e[0]])
    s = np.linspace(0, 1, ns)
    P = r0[None] + s[:, None] * d[None]
    sc = np.abs(c).max()
    for _ in range(nrel):                        # relax perpendicular to the path only
        g = gradU(P, c)
        P = P - 0.2 * (g @ p)[:, None] * p[None] / sc
        P[0], P[-1] = r0, r0 + d
    E = U(P, c)
    return float(E.max() - E[0]), float(E.max() - E[-1])


def scan(rho, T=240):
    L = small_loop(np.pi / 2, 0.0, np.radians(rho), T=T, sense=-1)
    c0 = coeffs(L[0], 1.0); r = np.array([[0.3, 0.3]])
    for _ in range(3000):
        r = r - 0.25 * gradU(r, c0) / np.abs(c0).max()
    tr = transport(L, r, 1.0)[:, 0]
    out = []
    for t in range(0, T, 4):
        c = coeffs(L[t], 1.0); r0 = tr[t]
        b = {k: barrier(r0, d, c)[0] for k, d in NB.items()}
        th = r0 @ G.T
        K = np.einsum('i,ia,ib->ab', np.real(c * np.exp(-1j * th)), G, G)
        w, V = np.linalg.eigh(K)
        ang = np.degrees(np.arccos(abs(V[:, 0] @ (A2 / np.linalg.norm(A2)))))
        out.append((t / T, b, w[0] / np.abs(c).max(), ang))
    return out


rows = []
res = {}
for rho in (6, 30):
    res[rho] = scan(rho)
    side = np.array([min(b[k] for k in ('+a1', '-a1', '+(a1-a2)', '-(a1-a2)')) for _, b, _, _ in res[rho]])
    chan = np.array([min(b['+a2 (channel)'], b['-a2 (channel)']) for _, b, _, _ in res[rho]])
    ang = np.array([x[3] for x in res[rho]])
    rows.append([rho, round(float(side.min()), 4), round(float(side.max()), 4), round(float(chan.min()), 4),
                 round(float(ang.max()), 1)])
    print(f'rho={rho}: barrier into the neighbouring rows min {side.min():.3f} max {side.max():.3f}; '
          f'channel barrier min {chan.min():.3f}; soft direction off D by up to {ang.max():.0f} deg', flush=True)
with open(DATA / 'leak_barriers.csv', 'w', newline='') as fh:
    w = csv.writer(fh)
    w.writerow(['loop_radius_deg', 'side_barrier_min', 'side_barrier_max', 'channel_barrier_min', 'soft_direction_max_angle_to_D_deg'])
    w.writerows(rows)

# non-interacting core counts at the dislocation
disl = Pattern(b=A1.copy(), rc=(0.0, 0.0), xi=1.5)
core = {}
for rho, T in ((6, 300), (30, 600)):
    L = small_loop(np.pi / 2, 0.0, np.radians(rho), T=T, sense=-1)
    P = populate(disl, coeffs(L[0], 1.0), 12 * a, a / 5)
    cnt = [int(np.sum(np.hypot(P[:, 0], P[:, 1]) < a))]
    for k in range(8):
        P = drive(disl, L, P); cnt.append(int(np.sum(np.hypot(P[:, 0], P[:, 1]) < a)))
    core[rho] = cnt
    print(f'rho={rho}: non-interacting particles within a of the core per loop: {cnt}', flush=True)
with open(DATA / 'leak_core_noninteracting.csv', 'w', newline='') as fh:
    w = csv.writer(fh); w.writerow(['loop_radius_deg'] + [f'after_{k}' for k in range(9)])
    for rho, c_ in core.items():
        w.writerow([rho] + c_)

# release force of the held particle
Dh = A2 / np.linalg.norm(A2); Ph = np.array([-Dh[1], Dh[0]])


def loop_run(P, L, F=np.zeros(2), inner=25, eta=0.3):
    for H in L:
        c = coeffs(H, 1.0); sc = np.abs(c).max()
        for _ in range(inner):
            P = P - eta * (disl.grad(P, c) - F) / sc
    return P


release = {}
for rho, T in ((6, 300), (30, 600)):
    L = small_loop(np.pi / 2, 0.0, np.radians(rho), T=T, sense=-1)
    P = populate(disl, coeffs(L[0], 1.0), 4 * a, a / 5)
    P = loop_run(loop_run(P, L), L)
    Q = loop_run(P.copy(), L)
    still = np.where(np.hypot(*(Q - P).T) < 0.3 * a)[0]
    k = still[np.argmin(np.hypot(P[still, 0], P[still, 1]))]
    r = P[k:k + 1]
    out = {'held_dist_over_a': round(float(np.hypot(*r[0]) / a), 2)}
    for name, e in (('+D', Dh), ('-D', -Dh), ('+perp', Ph), ('-perp', -Ph)):
        out[name] = None
        for F in np.round(np.arange(0.01, 0.41, 0.01), 2):
            q = loop_run(loop_run(r.copy(), L, F * e), L, F * e)
            if np.hypot(*(q - r)[0]) > 0.7 * a:
                out[name] = float(F); break
    release[rho] = out
    print(f'rho={rho}: release force {out}', flush=True)
with open(DATA / 'leak_release_force.csv', 'w', newline='') as fh:
    w = csv.writer(fh); w.writerow(['loop_radius_deg', 'held_particle_dist_from_core_over_a', 'F_release_plusD',
                                    'F_release_minusD', 'F_release_plusperp_(none_below_0.4)', 'F_release_minusperp'])
    for rho, o in release.items():
        w.writerow([rho, o['held_dist_over_a'], o['+D'], o['-D'], o['+perp'], o['-perp']])

fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.5))
for rho, ls in ((6, '-'), (30, '--')):
    ph = np.array([x[0] for x in res[rho]])
    side = np.array([min(b[k] for k in ('+a1', '-a1', '+(a1-a2)', '-(a1-a2)')) for _, b, _, _ in res[rho]])
    chan = np.array([min(b['+a2 (channel)'], b['-a2 (channel)']) for _, b, _, _ in res[rho]])
    ax[0].plot(ph, side, ls, color='#C0392B', lw=1.1, label=f'{rho}°: into next row')
    ax[0].plot(ph, chan, ls, color='#1f5fa8', lw=1.1, label=f'{rho}°: along the row')
    ax[1].plot(ph, [x[3] for x in res[rho]], ls, color='#333333', lw=1.1, label=f'{rho}° loop')
ax[0].set_xlabel('loop phase'); ax[0].set_ylabel(r'barrier ($U_0$)'); ax[0].set_title('lowest barrier from the trap', fontsize=8)
ax[0].legend(fontsize=5.8, frameon=False, loc='upper center', bbox_to_anchor=(0.56, 1.0), ncol=2); ax[0].set_ylim(0, 3.6); ax[0].set_yticks([0, 1, 2])
ax[1].set_xlabel('loop phase'); ax[1].set_ylabel('soft direction vs D (deg)'); ax[1].set_title('softest trap direction', fontsize=8)
ax[1].legend(fontsize=6, frameon=False, loc='upper right'); ax[1].set_ylim(0, 95)
xs = np.arange(2)
for j, (rho, col) in enumerate(((6, '#6B6B6B'), (30, '#C0392B'))):
    vals = [release[rho]['+D'], release[rho]['-D']]
    ax[2].bar(xs + (j - 0.5) * 0.36, vals, 0.34, color=col, label=f'{rho}° loop')
    for x_, v in zip(xs + (j - 0.5) * 0.36, vals):
        ax[2].text(x_, v + 0.006, f'{v:.2f}', ha='center', fontsize=6)
ax[2].set_xticks(xs); ax[2].set_xticklabels(['+D (forward)', '−D (back)']); ax[2].set_xlabel('push direction')
ax[2].set_ylabel('release force'); ax[2].set_title('push that frees the held particle', fontsize=8)
ax[2].legend(fontsize=6, frameon=False, loc='upper center', ncol=2); ax[2].set_ylim(0, 0.42)
fig.tight_layout()
for k, a_ in enumerate(ax):
    a_.text(-0.26, 1.06, 'abc'[k], transform=a_.transAxes, fontweight='bold', fontsize=10)
fig.savefig(FIG / 'fig19_leak_mechanism.png', dpi=400)
plt.close(fig)
