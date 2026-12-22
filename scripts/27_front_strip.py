"""What sets the front criterion of 5.22?  The ordered edge behind a moving threshold, in a quasi-1D strip.

frt.sh.ramp_strip: a strip one hexagon cell wide, eps(x, t) = -s (x - x0 - v t), hexagons seeded behind the
threshold.  Slope s and speed v are set independently (the ramp rate at a fixed point is mu = s v).  For each
(g2, s, v): the steady position of the edge in eps units, eps_e = -s (x_e - x_th) (negative: the ordered region
leads the threshold), and whether order nucleates independently ahead of the edge (amplitude > 0.2 more than
20 ahead of it), which in 2D would start a new grain.
Hypothesis of 5.22: the edge leads (eps_e < 0, near the subcritical range eps_A = -g2^2/15) when the slope is steep,
and falls behind into the unstable band when the slope is shallower than s_c ~ g2^3, whatever v.  ~25 min on two cores.
"""
from _common import *
import numpy as np
import csv, sys
from concurrent.futures import ProcessPoolExecutor
from frt import sh

G2S = (0.6, 1.0)      # g2 = 1.5 was run too, but with eps_floor = -0.3 the hexagons survive the floor and fill the
                      # strip from the back (strip_g1.5_* in the cache); it needs a lower floor and is left out
SS = (0.0005, 0.001, 0.002, 0.004, 0.008, 0.016)
VS = (0.03, 0.1, 0.3, 1.0)
TRAVEL = 800.0


def one(job):
    g2, s, v = job
    f = CACHE / f'strip_g{g2}_s{s}_v{v}.npz'
    if f.exists() and '--rerun' not in sys.argv:
        d = dict(np.load(f))
    else:
        r, _ = sh.ramp_strip(g2=g2, s=s, v=v, travel=TRAVEL)
        np.savez_compressed(f, **r); d = r
    eps_e = -s * (d['x_e'] - d['x_th'])
    half = len(eps_e) // 2
    nucl = d['ahead_max'] > 0.2        # 0.05 is reached by the front's own tail; 0.2 is well above it
    t_nuc = float(d['t'][np.argmax(nucl)]) if nucl.any() else np.nan
    pre = eps_e[half:] if not nucl.any() else eps_e[half:max(half + 1, int(np.argmax(nucl)))]
    return job, float(np.median(pre)), bool(nucl.any()), t_nuc


if __name__ == '__main__':
    jobs = [(g2, s, v) for g2 in G2S for s in SS for v in VS]
    jobs.sort(key=lambda j: -1 / j[2])
    with ProcessPoolExecutor(max_workers=2) as ex:
        res = list(ex.map(one, jobs))
    rows = []
    for (g2, s, v), ee, nu, tn in sorted(res):
        rows.append([g2, s, v, s * v, round(ee, 4), int(nu), tn, round(-g2 ** 2 / 15, 4), round(-8 * g2 ** 2 / 135, 4)])
        print(rows[-1], flush=True)
    with open(DATA / 'front_strip.csv', 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['g2', 'slope_s', 'speed_v', 'mu_equiv', 'edge_eps_median', 'nucleated_ahead', 't_nucleation',
                    'eps_A_amplitude_eq', 'eps_Maxwell_amplitude_eq'])
        w.writerows(rows)

    fig, ax = plt.subplots(1, 2, figsize=(6.6, 2.6), sharey=True)
    cols = {0.03: '#1f5fa8', 0.1: '#00a087', 0.3: '#E08A1E', 1.0: '#C0392B'}
    for a_, g2 in zip(ax, G2S):
        for v in VS:
            r_ = [r for r in rows if r[0] == g2 and r[2] == v]
            xs = [r[1] for r in r_]; ys = [r[4] for r in r_]
            a_.plot(xs, ys, '-', color=cols[v], lw=0.9, label=f'v = {v}')
            for r in r_:
                a_.plot(r[1], r[4], 'o' if not r[5] else 'x', ms=3.5 if not r[5] else 5, color=cols[v],
                        mfc=cols[v] if not r[5] else 'none')
        a_.axhline(0, color='#6B6B6B', lw=0.6)
        a_.axhline(-g2 ** 2 / 15, color='#6B6B6B', lw=0.6, ls=':', label=r'$\varepsilon_A=-g_2^2/15$')
        a_.set_xscale('log'); a_.set_xlabel(r'slope $s$ of $\varepsilon$'); a_.set_title(fr'$g_2={g2}$', fontsize=8)
    ax[0].set_ylabel(r'edge position $\varepsilon_e$')
    ax[1].legend(fontsize=6, frameon=False, loc='center left', bbox_to_anchor=(1.02, 0.5))
    fig.tight_layout()
    for k, a_ in enumerate(ax):
        a_.text(-0.12 if k else -0.3, 1.06, 'ab'[k], transform=a_.transAxes, fontweight='bold', fontsize=10)
    fig.savefig(FIG / 'fig25_front_strip.png', dpi=400)
    plt.close(fig)
