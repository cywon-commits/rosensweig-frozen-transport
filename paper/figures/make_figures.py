"""Figures of the paper from data/.  Usage: python make_figures.py [1 2 ...]
Data: scripts/40_paper_fig12_data.py (borders, trajectories), scripts/02_rho_transition.py (step, lens geometry)."""
from style import *
import csv
from matplotlib.patches import ConnectionPatch
rd = lambda n: list(csv.DictReader(open(DATA / n)))


def _cap():
    """border of the cap of the remanent pattern, beta_b(gamma) on 0..360 deg (mirror at 30 deg, period 60 deg)"""
    r = [(float(x['azimuth_from_centre_deg']), float(x['beta_low_deg'])) for x in rd('paper_borders.csv') if x['object'] == 'cap']
    g, b = np.array(r).T
    g60 = np.r_[g, 60 - g[-2::-1]]; b60 = np.r_[b, b[-2::-1]]
    G_ = np.concatenate([g60[:-1] + 60 * k for k in range(6)] + [[360.0]]); B_ = np.concatenate([b60[:-1]] * 6 + [[b60[0]]])
    return G_, B_


def _lens(rho):
    r = [(float(x['azimuth_from_centre_deg']), float(x['beta_low_deg']), float(x['beta_high_deg'])) for x in rd('paper_borders.csv') if x['object'] == 'lens' and float(x['rho']) == rho]
    return np.array(r).T


def _inset(fig, a, dg, lo, hi, b0, col, xl, ylab):
    """enlarged view of the lens at azimuth 180 deg, in the empty upper part of the panel"""
    ins = a.inset_axes([0.47, 0.67, 0.44, 0.27]); ins.fill_between(dg, lo - b0, hi - b0, color=FILL, lw=0); ins.plot(dg, lo - b0, color=col, lw=0.8); ins.plot(dg, hi - b0, color=col, lw=0.8)
    m = 1.25 * max(np.abs(lo - b0).max(), np.abs(hi - b0).max()); ins.set_xlim(-xl, xl); ins.set_ylim(m, -m); ins.tick_params(labelsize=7, length=2, pad=1.5); ins.locator_params(axis='both', nbins=3)
    ins.set_xlabel(r'$\gamma-180^\circ$', fontsize=7, labelpad=0.5); ins.set_ylabel(ylab, fontsize=7, labelpad=0.5)
    for cx in (0, 1):
        fig.add_artist(ConnectionPatch(xyA=(180, lo.min()), coordsA=a.transData, xyB=(cx, 0), coordsB=ins.transAxes, color=GREY, lw=0.4))


def fig1():
    """control space: where the colloid energy has two minima"""
    W, H = TEXTW, 2.55; fig = plt.figure(figsize=(W, H)); x0, pw, gap, y0, ph = 0.50, 2.02, 0.16, 0.42, 1.80
    ax = [fig.add_axes([(x0 + i * (pw + gap)) / W, y0 / H, pw / W, ph / H]) for i in range(3)]
    for i, a in enumerate(ax):
        a.set_xlim(-10, 370); a.set_ylim(180, 0); a.set_xticks(range(0, 361, 60)); a.set_yticks(range(0, 181, 30)); a.set_xlabel(r'azimuth $\gamma$ (deg)', labelpad=1)
        a.tick_params(top=True, right=True)
        if i:
            a.set_yticklabels([])
    ax[0].set_ylabel(r'polar angle $\beta$ of the field (deg)', labelpad=2)
    # (a) remanent
    a = ax[0]; g, b = _cap(); g = np.r_[g[:-1] - 360, g, g[1:] + 360]; b = np.r_[b[:-1], b, b[1:]]; a.fill_between(g, b, 180, color=FILL, lw=0); a.plot(g, b, color=REM, lw=0.9)
    a.text(180, 152, 'two minima', ha='center', va='center', fontsize=8); a.text(180, 55, 'one minimum', ha='center', va='center', fontsize=8)
    a.set_title(r'(a) remanent, $\rho=0$', pad=3, loc='left')
    # (b) partly remanent
    a = ax[1]; rho = 1.2; dg, lo, hi = _lens(rho); bs = np.degrees(np.arccos(-1 / (2 * rho)))
    a.axhline(bs, color=GREY, lw=0.6, ls=(0, (4, 3)), zorder=1)
    for k in range(7):
        a.fill_between(60 * k + dg, lo, hi, color=MIX, lw=0.8, zorder=2)
    a.text(30, bs + 4, r'$\beta^*$', ha='center', va='top', fontsize=8, color=INK)
    a.set_title(r'(b) partly remanent, $\rho=1.2$', pad=3, loc='left'); _inset(fig, a, dg, lo, hi, bs, MIX, 8, r'$\beta-\beta^*$')
    # (c) induced
    a = ax[2]; dg, lo, hi = _lens(np.inf); a.axhline(90, color=GREY, lw=0.6, ls=(0, (4, 3)), zorder=1)
    for k in range(7):
        c = LENS_COL[(60 * k) % 180]; a.fill_between(60 * k + dg, lo, hi, color=c, lw=0.8, zorder=2); a.text(60 * k, 99, str((k % 3) + 1), ha='center', va='top', fontsize=8, color=c)
    a.set_title(r'(c) induced, $\rho\to\infty$', pad=3, loc='left'); _inset(fig, a, dg, lo, hi, 90.0, LENS_COL[0], 3, r'$\beta-90^\circ$')
    return fig


def fig2():
    """smooth pump and integer step"""
    T = {}
    for x in rd('paper_trajectories.csv'):
        T.setdefault(x['case'], []).append([float(x[k]) for k in ('phase', 'x', 'y', 'n1', 'n2')])
    T = {k: np.array(v) for k, v in T.items()}
    W, H = TEXTW, 2.30; fig = plt.figure(figsize=(W, H)); y0, ph = 0.40, 1.62
    # (a) trajectories in the plane
    from frt.model import A1, A2
    a = fig.add_axes([0.10 / W, y0 / H, 1.62 / W, ph / H])
    P = np.array([i * A1 + j * A2 for i in range(-4, 5) for j in range(-4, 5)]); a.plot(P[:, 0], P[:, 1], '^', color='0.72', ms=3.2, mew=0, zorder=1)
    c0 = T['lens0'][0, 1:3]
    for g in (0, 60, 120):
        t = T[f'lens{g}']; a.plot(t[:, 1] - t[0, 1] + c0[0], t[:, 2] - t[0, 2] + c0[1], color=LENS_COL[g], lw=1.3, zorder=3)
        e = t[-1, 1:3] - t[0, 1:3] + c0; d = (t[-1, 1:3] - t[-40, 1:3]); a.annotate('', xy=e + 0.15 * d, xytext=e - d, arrowprops=dict(arrowstyle='-|>', color=LENS_COL[g], lw=0, mutation_scale=7), zorder=4)
        a.text(*(e + 0.24 * (e - c0)), str(g // 60 + 1), color=LENS_COL[g], ha='center', va='center', fontsize=8)
    a.plot(*c0, 'o', color=INK, ms=3, zorder=5); a.set_aspect('equal'); a.set_xlim(c0[0] - 1.45 * A_LAT, c0[0] + 1.45 * A_LAT); a.set_ylim(c0[1] - 1.45 * A_LAT, c0[1] + 1.45 * A_LAT); a.set_xticks([]); a.set_yticks([])
    a.plot([c0[0] - 1.3 * A_LAT, c0[0] - 0.3 * A_LAT], [c0[1] - 1.3 * A_LAT] * 2, color=INK, lw=1.2); a.text(c0[0] - 0.8 * A_LAT, c0[1] - 1.24 * A_LAT, r'$a$', ha='center', va='bottom', fontsize=8)
    a.text(0.03, 0.97, '(a)', transform=a.transAxes, va='top', fontsize=8)
    # (b) length of the steps during one loop (1500 steps): continuous motion against a jump
    a = fig.add_axes([2.22 / W, y0 / H, 1.32 / W, ph / H])
    for name, col, ls, lab in (('rotation10_remanent', REM, '-', 'rotation, remanent'), ('rotation10_induced', INK, '-', 'rotation, induced'), ('lens0', LENS_COL[0], (0, (4, 1.5)), 'loop around lens 1')):
        t = T[name]; a.plot(t[1:, 0], np.hypot(np.diff(t[:, 1]), np.diff(t[:, 2])) / A_LAT, color=col, ls=ls, lw=1.1, label=lab)
    a.set_yscale('log'); a.set_xlim(0, 1); a.set_ylim(1e-4, 30); a.set_yticks([1e-4, 1e-3, 1e-2, 1e-1, 1]); a.set_xticks([0, 0.5, 1]); a.set_xticklabels(['0', '0.5', '1']); a.set_xlabel('fraction of the loop', labelpad=1); a.set_ylabel(r'displacement per step ($a$)', labelpad=1)
    a.legend(loc='upper left', fontsize=7, handlelength=2.2, borderaxespad=0.2, labelspacing=0.25); label(a, 'b', dx=-0.30)
    # (c) integer step
    a = fig.add_axes([4.06 / W, y0 / H, 1.20 / W, ph / H]); S = np.array([[float(x['kappa']), float(x['rho_kappa']), float(x['lattice_vectors_per_turn'])] for x in rd('transport_vs_rho.csv')])
    keep = np.isin(np.round(S[:, 1], 2), np.r_[np.round(np.arange(0.2, 0.91, 0.1), 2), 0.99, 1.01, np.round(np.arange(1.1, 3.01, 0.2), 2)]); S = S[keep]; k1 = S[S[:, 0] == 1.0]; k6 = S[S[:, 0] == 0.6]; a.axvline(1, color=GREY, lw=0.6, ls=(0, (4, 3)))
    a.plot(k1[:, 1], k1[:, 2], 'o', ms=3.2, mfc=MIX, mec=MIX, mew=0.6, label=r'$\kappa=1$'); a.plot(k6[:, 1], k6[:, 2], 's', ms=4.4, mfc='none', mec=INK, mew=0.6, label=r'$\kappa=0.6$')
    a.set_xlim(0, 3.1); a.set_ylim(0, 2.9); a.set_yticks([0, 1, 2]); a.set_xlabel(r'$\rho\kappa=\chi_\perp H_0/M_r$', labelpad=1); a.set_ylabel('lattice vectors per rotation', labelpad=1)
    a.legend(loc='upper left', fontsize=7, borderaxespad=0.2, handletextpad=0.2); label(a, 'c', dx=-0.22)
    # (d) lens latitude and half-width
    a = fig.add_axes([5.72 / W, y0 / H, 1.20 / W, ph / H]); Lg = np.array([[float(x['rho']), float(x['beta_star_deg']), float(x['gamma_c_deg'])] for x in rd('lens_geometry.csv')])
    a.plot(Lg[:, 0], Lg[:, 1] - 90, color=INK, lw=1.1); a.plot(Lg[:, 0], Lg[:, 2], color=MIX, lw=1.1)
    num = [(1.2, np.ptp(_lens(1.2)[0]) / 2), ]; a.axvline(np.sqrt(7 / 3) / 2, color=GREY, lw=0.6, ls=(0, (4, 3))); a.axhline(2.0507, color=GREY, lw=0.5, ls=(0, (1, 2)))
    a.set_xscale('log'); a.set_xlim(0.5, 100); a.set_ylim(0, 75); a.set_xticks([1, 10, 100]); a.set_xticklabels(['1', '10', '100']); a.set_xlabel(r'$\rho$ ($\kappa=1$)', labelpad=1); a.set_ylabel('angle (deg)', labelpad=1)
    a.text(2.2, 40, r'$\beta^*-90^\circ$', fontsize=7, color=INK); a.text(9, 7.5, r'$\gamma_c$', fontsize=8, color=MIX); a.text(95, 3.6, r'$2.05^\circ$', fontsize=7, color=GREY, ha='right', va='bottom')
    label(a, 'd', dx=-0.24)
    return fig


def fig3():
    """a dislocation as a quantized sink"""
    W, H = TEXTW, 2.45; fig = plt.figure(figsize=(W, H)); y0, ph, win = 0.42, 1.78, 3.3
    for k, (sense, ttl) in enumerate(((-1, r'(a) $\mathbf{D}=+\mathbf{a}_2$: sink'), (+1, r'(b) $\mathbf{D}=-\mathbf{a}_2$: source'))):
        a = fig.add_axes([(0.46 + k * 1.96) / W, y0 / H, ph / W, ph / H]); S = np.load(DATA / f'dislocation_paths_s{sense:+d}.npy')
        for p_ in range(S.shape[1]):
            a.plot(S[:, p_, 0], S[:, p_, 1], color=FILL, lw=0.7, zorder=1)
        fin = S[-1]; core = np.hypot(fin[:, 0], fin[:, 1]) < 1; a.plot(fin[~core, 0], fin[~core, 1], 'o', ms=2.0, color=IND, mew=0, zorder=2)
        key, cnt = np.unique(np.round(fin[core] / 0.05).astype(int), axis=0, return_counts=True)      # colloids stacked on one point: area of the marker grows with their number
        a.scatter(key[:, 0] * 0.05, key[:, 1] * 0.05, s=5.0 * cnt, color=REM, lw=0, zorder=4); a.plot(0, 0, marker='+', color=INK, ms=8, mew=1.2, zorder=3)
        dy = 0.9 if sense < 0 else -0.9; a.annotate('', xy=(2.75, 0.1 + dy / 2), xytext=(2.75, 0.1 - dy / 2), arrowprops=dict(arrowstyle='-|>', color=INK, lw=0.9, mutation_scale=7)); a.text(2.62, 0.1, r'$\mathbf{D}$', ha='right', va='center', fontsize=8)
        a.set_xlim(-win, win); a.set_ylim(-win, win); a.set_aspect('equal'); a.set_xticks([-2, 0, 2]); a.set_yticks([-2, 0, 2]); a.set_xlabel(r'$x/a$', labelpad=1); a.set_title(ttl, pad=3, loc='left')
        a.tick_params(top=True, right=True)
        if k == 0:
            a.set_ylabel(r'$y/a$', labelpad=1)
        else:
            a.set_yticklabels([])
    a = fig.add_axes([4.62 / W, y0 / H, 2.20 / W, ph / H]); R = rd('dislocation_core_counts.csv'); n = np.arange(13)
    lab = {(0, -1): r'$+\mathbf{a}_2$', (60, -1): r'$\mathbf{a}_2-\mathbf{a}_1$', (0, 1): r'$-\mathbf{a}_2$', (60, 1): r'$\mathbf{a}_1-\mathbf{a}_2$', (120, 1): r'$+\mathbf{a}_1$', (120, -1): r'$-\mathbf{a}_1$'}
    mk = {0: 'o', 60: 's', 120: '^'}
    for r in R:
        g, s_, pr = int(r['lens_azimuth_deg']), int(r['sense']), int(r['predicted_rate']); c = np.array([int(r[f'after_{k}']) for k in n]); col = {1: IND, -1: REM, 0: GREY}[pr]
        if pr > 0:
            a.plot(n, c[0] + n, color=col, lw=0.7, zorder=1)
        a.plot(n, c, mk[g], ms=3.6, mfc=col if s_ < 0 else 'white', mec=col, mew=0.8, zorder=2 + pr, label=r'$\mathbf{D}=$' + lab[(g, s_)])
    a.set_xlim(-0.5, 12.5); a.set_ylim(0, 17.5); a.set_xticks([0, 4, 8, 12]); a.set_yticks([0, 5, 10, 15]); a.set_xlabel('field loops', labelpad=1); a.set_ylabel(r'colloids within $a$ of the core', labelpad=1)
    h, l = a.get_legend_handles_labels(); order = [1, 3, 0, 2, 4, 5]; a.legend([h[i] for i in order], [l[i] for i in order], loc='upper left', fontsize=7, ncol=1, borderaxespad=0.2, labelspacing=0.2, handletextpad=0.2)
    a.set_title('(c)', pad=3, loc='left')
    return fig


def _hstar(psi):
    """point H* fitted to the opening radii of five loops with shifted centres (least squares), for one core"""
    from scipy.optimize import least_squares
    o = [r for r in rd('core_opening_offcentre.csv') if abs(float(r['psi4']) - psi) < 0.01]
    cen = np.array([[float(r['centre_gamma_deg']), float(r['centre_elevation_deg'])] for r in o]); rr = np.array([float(r['opening_radius_deg']) for r in o])
    h = least_squares(lambda h: np.hypot(*(cen - h).T) - rr, [0, 20 if psi < 4 else -20]).x
    return h, cen, rr


def fig4():
    """the singular point that a dislocation core adds to the control space"""
    W, H = TEXTW, 2.42; fig = plt.figure(figsize=(W, H)); y0, ph = 0.42, 1.62; F = rd('core_fence_jumps.csv'); t = np.linspace(0, 2 * np.pi, 200)
    OR = '#E69F00'
    for k, (psi, ttl) in enumerate(((2.70, r'(a) core with $\psi=2.70$'), (5.48, r'(b) core with $\psi=5.48$'))):
        a = fig.add_axes([(0.46 + k * 1.74) / W, y0 / H, ph / W, ph / H]); h, cen, rr = _hstar(psi)
        for r_ in (15, 30):
            a.plot(r_ * np.cos(t), r_ * np.sin(t), color='0.82', lw=0.5, zorder=1)
        for closed, col, mk, lab in ((True, GREY, 'o', 'returns'), (False, MIX, '^', 'leaves')):
            e = np.array([(float(f['gamma_deg']), float(f['elevation_deg'])) for f in F if abs(float(f['psi4']) - psi) < 1e-6 and (f['orbit_closed'] == 'True') == closed])
            a.plot(e[:, 0], e[:, 1], mk, ms=2.6, color=col, mew=0, label=lab, zorder=3)
        a.plot(0, 0, 'D', ms=3.6, color=LENS_COL[0], mew=0, zorder=4); a.plot(*h, '*', ms=8, color=REM, mec='white', mew=0.4, zorder=5)
        a.set_xlim(-48, 48); a.set_ylim(-48, 48); a.set_aspect('equal'); a.set_xticks([-30, 0, 30]); a.set_yticks([-30, 0, 30]); a.set_xlabel('field azimuth (deg)', labelpad=1); a.set_title(ttl, pad=3, loc='left'); a.tick_params(top=True, right=True)
        if k == 0:
            a.set_ylabel('field elevation (deg)', labelpad=0); a.legend(loc='lower right', fontsize=7, handletextpad=0.0, borderaxespad=0.15, labelspacing=0.2)
        else:
            a.set_yticklabels([])
    # (c) loops with shifted centres
    a = fig.add_axes([4.04 / W, y0 / H, 1.16 / W, ph / H])
    for psi, col, mk in ((2.70, IND, 'o'), (5.48, OR, '^')):
        h, cen, rr = _hstar(psi); a.errorbar(np.hypot(*(cen - h).T), rr, yerr=0.5, fmt=mk, ms=3.6, color=col, lw=0.7, mew=0, label=rf'$\psi={psi:.2f}$')
    a.plot([12, 40], [12, 40], color=INK, lw=0.7, zorder=1); a.set_xlim(12, 40); a.set_ylim(12, 40); a.set_xticks([20, 30, 40]); a.set_yticks([20, 30, 40])
    a.set_xlabel(r'loop centre to $H^*$ (deg)', labelpad=1); a.set_ylabel('opening radius (deg)', labelpad=1); a.legend(loc='upper left', fontsize=7, handletextpad=0.1, borderaxespad=0.2); a.set_title('(c)', pad=3, loc='left')
    # (d) opening radius against the climb phase
    a = fig.add_axes([5.66 / W, y0 / H, 1.26 / W, ph / H]); wrap = lambda p_: (p_ + 2 * np.pi) % (4 * np.pi) - 2 * np.pi
    B = np.array([[float(x[k_]) for k_ in ('branch', 'psi_unwrapped', 'distance_from_lens_deg')] for x in rd('core_cusp_branch.csv')])
    for br in (1, 2):
        b_ = B[B[:, 0] == br]; bw = wrap(b_[:, 1]); o = np.argsort(bw)
        for seg in np.split(o, np.nonzero(np.diff(bw[o]) > 0.1)[0] + 1):
            a.plot(bw[seg] / np.pi, b_[seg, 2], color=IND, lw=0.9, zorder=1)
    Q = rd('hstar_vs_psi_fit.csv')
    for seg, col, mk, lab in (('cusp', IND, 'o', 'falling'), ('fold', OR, '^', 'rising')):
        for good in (True, False):
            q = np.array([(float(r['psi4']), float(r['opening_radius_centred_deg'])) for r in Q if r['segment'] == seg and (float(r['point_model_max_residual_deg']) < 1.5) == good]).reshape(-1, 2)
            a.plot(q[:, 0] / np.pi, q[:, 1], mk, ms=3.6 if good else 3.0, mfc=col if good else 'white', mec=col, mew=0.7, label=lab if good else None, zorder=3)
    a.set_xlim(-2.1, 2.1); a.set_ylim(0, 60); a.set_xticks([-2, -1, 0, 1, 2]); a.set_yticks([0, 20, 40, 60]); a.set_xlabel(r'climb phase $\psi/\pi$', labelpad=1); a.set_ylabel('opening radius (deg)', labelpad=1)
    a.legend(loc='upper left', fontsize=7, handletextpad=0.1, borderaxespad=0.2, labelspacing=0.2); a.set_title('(d)', pad=3, loc='left')
    return fig


def fig5():
    """interacting colloids: clogs and the dipolar tolerance"""
    W, H = TEXTW, 2.30; fig = plt.figure(figsize=(W, H)); y0, ph, pw = 0.42, 1.56, 1.22; x0 = [0.50, 2.24, 3.98, 5.72]; OR = '#E69F00'
    ax = [fig.add_axes([x / W, y0 / H, pw / W, ph / H]) for x in x0]
    # (a) growth of the queue against the occupancy
    a = ax[0]; Rr = rd('clog_long_rates.csv'); f = np.array([float(r['f']) for r in Rr]); g = np.array([float(r['growth_per_loop']) for r in Rr]); ff = np.linspace(0.3, 1.0, 100); rj = 1 / 0.6
    a.plot(ff, ff * rj / (rj - ff), color=INK, lw=0.9, label='single file'); a.plot(f, g, 'o', ms=3.8, color=IND, mew=0, label='transport')
    a.set_xlim(0.3, 1.05); a.set_ylim(0, 2.8); a.set_xticks([0.4, 0.6, 0.8, 1.0]); a.set_yticks([0, 1, 2]); a.set_xlabel(r'occupancy $f$', labelpad=1); a.set_ylabel('stalled colloids per loop', labelpad=1)
    a.legend(loc='upper left', fontsize=7, handletextpad=0.3, borderaxespad=0.2, labelspacing=0.2); a.set_title('(a)', pad=3, loc='left')
    # (b) the queue against the loop radius, no dipoles
    a = ax[1]; Rr = rd('clog_vs_radius.csv'); r_ = np.array([float(x['loop_radius_deg']) for x in Rr]); g = np.array([float(x['growth_per_loop_after_30_Lambda0_f0.75']) for x in Rr])
    a.axhline(float(Rr[0]['single_file_RH']), color=INK, lw=0.9); a.axvline(32.8, color=GREY, lw=0.6, ls=(0, (4, 3))); a.plot(r_, g, 'o', ms=3.8, color=IND, mew=0)
    a.set_xlim(0, 45); a.set_ylim(-0.12, 2.8); a.set_xticks([0, 15, 30, 45]); a.set_yticks([0, 1, 2]); a.set_xlabel(r'loop radius $\varrho$ (deg)', labelpad=1); a.set_ylabel('stalled colloids per loop', labelpad=1)
    a.text(31.6, 2.65, r'$\varrho_c$', ha='right', va='top', fontsize=8, color=GREY); a.set_title('(b)', pad=3, loc='left')
    # (c) dipolar tolerance against the loop radius
    a = ax[2]; Lt = np.array([[float(x['radius_deg']), float(x['Lambda_c_min_along_loop'])] for x in rd('loop_design_linear_threshold.csv')]); a.plot(Lt[:, 0], Lt[:, 1], color=INK, lw=0.9, label='linear threshold')
    Ls = {}
    for x in rd('loop_design_lockstep.csv'):
        Ls.setdefault(float(x['radius_deg']), []).append((float(x['Lambda']), float(x['fraction_moving_exactly_one_step'])))
    for k, (rad, v) in enumerate(sorted(Ls.items())):
        ok = max(l for l, fr in v if fr == 1.0); bad = min(l for l, fr in v if fr < 1.0)
        a.plot([rad, rad], [ok, bad], color=IND, lw=2.2, solid_capstyle='butt', label='lockstep lost' if k == 0 else None)
    a.set_xlim(0, 60); a.set_ylim(0, 0.45); a.set_xticks([0, 20, 40, 60]); a.set_yticks([0, 0.2, 0.4]); a.set_xlabel(r'loop radius $\varrho$ (deg)', labelpad=1); a.set_ylabel(r'dipolar strength $\Lambda$', labelpad=1)
    a.legend(loc='lower center', fontsize=7, handletextpad=0.3, borderaxespad=0.2, labelspacing=0.2, handlelength=1.4); a.set_title('(c)', pad=3, loc='left')
    # (d) a sink with dipoles
    a = ax[3]; Rr = [x for x in rd('clog_dipolar_rates.csv') if x['lattice'] == 'dislocation' and float(x['f']) == 0.75]
    for rad, col, mk, lab in ((6, OR, '^', r'$\varrho=6^\circ$'), (30, IND, 'o', r'$\varrho=30^\circ$')):
        q = np.array([(float(x['Lambda']), float(x['growth_per_loop'])) for x in Rr if int(x['loop_radius_deg']) == rad and float(x['growth_per_loop']) > 0 and float(x['Lambda']) <= (0.08 if rad == 6 else 0.2)])
        a.plot(q[:, 0], q[:, 1], mk + '-', ms=3.8, color=col, mew=0, lw=0.7, label=lab)
    a.axhline(1.364, color=INK, lw=0.9); a.set_yscale('log'); a.set_xlim(-0.015, 0.225); a.set_ylim(0.008, 90); a.set_yticks([0.01, 0.1, 1, 10]); a.set_yticklabels(['0.01', '0.1', '1', '10']); a.set_xticks([0, 0.1, 0.2])
    a.set_xlabel(r'dipolar strength $\Lambda$', labelpad=1); a.set_ylabel('stalled colloids per loop', labelpad=1); a.legend(loc='upper right', fontsize=7, handletextpad=0.3, borderaxespad=0.2, labelspacing=0.2); a.set_title('(d)', pad=3, loc='left')
    return fig


def fig6():
    """grain boundaries: line sink, orientation filter, relaxed tilt boundaries"""
    W, H = TEXTW, 2.30; fig = plt.figure(figsize=(W, H)); y0, ph, pw = 0.42, 1.56, 1.72; x0 = [0.50, 2.80, 5.10]; OR = '#E69F00'
    ax = [fig.add_axes([x / W, y0 / H, pw / W, ph / H]) for x in x0]
    # (a) low-angle boundary: colloids within a of the four cores
    a = ax[0]; Rr = rd('grain_boundary_line_sink.csv'); n = np.array([int(r['loop']) for r in Rr]); c2 = np.array([int(r['D=a2']) for r in Rr]); c1 = np.array([int(r['D=a1 (parallel to b)']) for r in Rr])
    a.plot(n, c2[0] + 4 * n, color=INK, lw=0.9, label='four per loop'); a.plot(n, c2, 'o', ms=3.8, color=IND, mew=0, label=r'$\mathbf{D}=\mathbf{a}_2$'); a.plot(n, c1, '^', ms=3.8, color=GREY, mew=0, label=r'$\mathbf{D}\parallel\mathbf{b}$')
    a.set_xlim(-0.6, 12.6); a.set_ylim(0, 70); a.set_xticks([0, 4, 8, 12]); a.set_yticks([0, 20, 40, 60]); a.set_xlabel('loops', labelpad=1); a.set_ylabel('colloids at the cores', labelpad=1)
    a.legend(loc='upper left', fontsize=7, handletextpad=0.3, borderaxespad=0.2, labelspacing=0.2, handlelength=1.4); a.set_title('(a)', pad=3, loc='left')
    # (b) high-angle boundary: transmission of a 6 deg lens loop
    a = ax[1]; Rr = rd('grain_boundary_transmission.csv'); th = np.array([float(r['misorientation_deg']) for r in Rr]); tr = np.array([float(r['relative_to_theta0']) for r in Rr])
    a.axvline(6, color=GREY, lw=0.6, ls=(0, (4, 3))); a.plot(th, tr, 'o-', ms=3.8, color=IND, mew=0, lw=0.7); a.text(6.8, 0.93, r'$\theta=\varrho$', ha='left', va='center', fontsize=8, color=GREY)
    a.set_xlim(-1, 31); a.set_ylim(-0.05, 1.08); a.set_xticks([0, 10, 20, 30]); a.set_yticks([0, 0.5, 1]); a.set_xlabel(r'misorientation $\theta$ (deg)', labelpad=1); a.set_ylabel('relative transmission', labelpad=1); a.set_title('(b)', pad=3, loc='left')
    # (c) relaxed tilt boundaries: largest loop radius at which a boundary still holds a sink
    a = ax[2]; Rr = rd('boundary_structures.csv'); new = {}
    for r in rd('boundary_flux_large_loops.csv'):                      # radii 45 ... 56 deg (script 47) extend the scan of script 35
        for bb in ('1', '2'):
            if int(r[f'accumulating_sites_boundary_{bb}']) > 0:
                k = (r['m'], r['seed'], bb, {'0': 'largest_radius_with_sink_along', '60': 'largest_radius_with_sink_across'}[r['lens_azimuth_deg']])
                new[k] = max(new.get(k, 0), float(r['loop_radius_deg']))
    for r in Rr:
        for key in ('largest_radius_with_sink_along', 'largest_radius_with_sink_across'):
            r[key] = max(float(r[key]), new.get((r['m'], r['seed'], r['boundary'], key), 0))
    for key, col, mk, lab, off in (('largest_radius_with_sink_along', GREY, 'o', 'transport along', -0.55), ('largest_radius_with_sink_across', IND, 's', 'transport across', 0.55)):
        cnt = {}
        for r in Rr:
            cnt.setdefault((float(r['tilt_deg']), float(r[key])), []).append(1)
        first = True
        for (t, y), v in sorted(cnt.items()):
            k = len(v); xs = t + off + 0.5 * (np.arange(k) - (k - 1) / 2) * (1 if off > 0 else -1) * 0; ys = y + 1.7 * (np.arange(k) - (k - 1) / 2)
            a.plot(np.full(k, t + off), ys, mk, ms=2.6, color=col, mew=0, label=lab if first else None); first = False
    a.set_xlim(3, 31); a.set_ylim(9, 64); a.set_xticks([5, 10, 15, 20, 25, 30]); a.set_yticks([15, 25, 35, 45, 55]); a.set_xlabel('tilt angle (deg)', labelpad=1); a.set_ylabel(r'largest $\varrho$ with a sink (deg)', labelpad=1)
    a.legend(loc='upper left', fontsize=7, handletextpad=0.2, borderaxespad=0.1, labelspacing=0.2, ncols=2, columnspacing=0.8); a.set_title('(c)', pad=3, loc='left')
    return fig


def fig7():
    """transport on quenched polycrystals: the lens-counting rule and the loop radius"""
    W, H = TEXTW, 2.30; fig = plt.figure(figsize=(W, H)); y0, ph, pw = 0.42, 1.56, 1.22; x0 = [0.50, 2.24, 3.98, 5.72]; OR, PU = '#E69F00', '#882255'
    # (a) first step against the grain angle, three radii
    hh = ph / 3
    for i, rho in enumerate((68, 44, 28)):
        a = fig.add_axes([x0[0] / W, (y0 + i * hh) / H, pw / W, (hh - 0.035) / H]); d = np.loadtxt(DATA / f'kz_lens_rule_colloids_r{rho}.csv', delimiter=',', skiprows=1); d = d[d[:, 3] > 0.8]
        a.plot(d[:, 2], np.hypot(d[:, 4], d[:, 5]), '.', ms=1.6, color=IND, mew=0, alpha=0.5, rasterized=True)
        t = np.linspace(-30, 30, 1201); nl = sum((np.abs(t + 60 * k) < rho).astype(int) for k in (-1, 0, 1)); a.plot(t, np.array([0, 1, np.sqrt(3), 2])[nl], color=INK, lw=0.7)
        a.set_xlim(-31, 31); a.set_ylim(-0.25, 2.45); a.set_yticks([0, 1, 2]); a.set_xticks([-30, -15, 0, 15, 30]); a.text(0.97, 0.10 if rho > 30 else 0.80, rf'${rho}^\circ$', transform=a.transAxes, ha='right', va='bottom' if rho > 30 else 'top', fontsize=7)
        if i:
            a.set_xticklabels([])
        else:
            a.set_xlabel(r'grain angle $\theta$ (deg)', labelpad=1)
        if i == 1:
            a.set_ylabel(r'first step / $a$', labelpad=1)
        if i == 2:
            a.set_title('(a)', pad=3, loc='left')
    ax = [fig.add_axes([x / W, y0 / H, pw / W, ph / H]) for x in x0[1:]]
    Rr = rd('kz_scan_seeds.csv'); CASES = (('none', IND, 'o', 'none'), ('0.1', OR, 's', r'$\Lambda=0.1$'), ('0.3', PU, '^', r'$\Lambda=0.3$'))

    def series(lam, key):
        out = []
        for rho in sorted({float(r['loop_radius_deg']) for r in Rr if r['interactions'] == lam}):
            v = [float(r[key]) for r in Rr if r['interactions'] == lam and float(r['loop_radius_deg']) == rho]; out.append((rho, np.mean(v), min(v), max(v)))
        return np.array(out).reshape(-1, 4)
    # (b) drift
    a = ax[0]; rr = np.linspace(20, 72, 300); s = np.pi / 6; q = np.radians(rr)
    a.plot(rr, 6 / np.pi * np.sin(q), color=INK, lw=0.9, label=r'$(6/\pi)\sin\varrho$')
    for lam, col, mk, lab in CASES:
        v = series(lam, 'drift_over_a_per_loop_last10'); a.errorbar(v[:, 0], v[:, 1], yerr=[v[:, 1] - v[:, 2], v[:, 3] - v[:, 1]], fmt=mk, ms=3.2, color=col, mew=0, lw=0.7, capsize=0, label=lab)
    a.set_xlim(24, 72); a.set_ylim(0, 2.0); a.set_xticks([30, 45, 60]); a.set_yticks([0, 0.5, 1, 1.5, 2]); a.set_xlabel(r'loop radius $\varrho$ (deg)', labelpad=1); a.set_ylabel(r'drift per loop / $a$', labelpad=1)
    a.legend(loc='lower right', fontsize=7, handletextpad=0.3, borderaxespad=0.2, labelspacing=0.2, handlelength=1.2); a.set_title('(b)', pad=3, loc='left')
    # (c) stalled share per loop
    a = ax[1]
    for lam, col, mk, lab in CASES:
        v = series(lam, 'stalled_per_loop_last5'); fl = 3e-4; a.errorbar(v[:, 0], np.maximum(v[:, 1], fl), yerr=[np.maximum(v[:, 1], fl) - np.maximum(v[:, 2], fl), np.maximum(v[:, 3], fl) - np.maximum(v[:, 1], fl)], fmt=mk + '-', ms=3.2, color=col, mew=0, lw=0.7, capsize=0)
    a.set_yscale('log'); a.set_xlim(24, 72); a.set_ylim(2e-4, 1.5); a.set_xticks([30, 45, 60]); a.set_yticks([1e-3, 1e-2, 1e-1, 1]); a.set_yticklabels(['0.001', '0.01', '0.1', '1']); a.set_xlabel(r'loop radius $\varrho$ (deg)', labelpad=1); a.set_ylabel('stalled share per loop', labelpad=1); a.set_title('(c)', pad=3, loc='left')
    # (d) non-uniformity of the density after 20 loops
    a = ax[2]
    for lam, col, mk, lab in CASES:
        v = series(lam, 'density_cv_after_20_loops'); a.errorbar(v[:, 0], v[:, 1], yerr=[v[:, 1] - v[:, 2], v[:, 3] - v[:, 1]], fmt=mk + '-', ms=3.2, color=col, mew=0, lw=0.7, capsize=0)
    v0 = [float(r['density_cv_start']) for r in Rr]; a.axhline(np.mean(v0), color=GREY, lw=0.6, ls=(0, (4, 3)))
    a.set_xlim(24, 72); a.set_ylim(0, 0.8); a.set_xticks([30, 45, 60]); a.set_yticks([0, 0.2, 0.4, 0.6, 0.8]); a.set_xlabel(r'loop radius $\varrho$ (deg)', labelpad=1); a.set_ylabel('density variation', labelpad=1); a.set_title('(d)', pad=3, loc='left')
    return fig


if __name__ == '__main__':
    which = sys.argv[1:] or ['1', '2', '3', '4', '5', '6', '7']
    for k, (f, name) in {'1': (fig1, 'fig1_control_space'), '2': (fig2, 'fig2_pump_step'), '3': (fig3, 'fig3_dislocation'), '4': (fig4, 'fig4_core'), '5': (fig5, 'fig5_interactions'), '6': (fig6, 'fig6_boundaries'), '7': (fig7, 'fig7_polycrystal')}.items():
        if k in which:
            save(f(), name)
