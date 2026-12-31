"""Lens-counting rule on Kibble-Zurek polycrystals (runs of script 42), for the paper (Sec. VIII).

Rule: a grain rotated by theta has its lenses at azimuths theta + 60 n on the symmetric latitude (the equator for the
induced pattern).  A circular loop of radius rho centred on azimuth 0 encloses the lenses with |theta + 60 n| < rho, and
each enclosed lens gives one lattice vector, a (-sin, cos)(theta + 60 n), per loop.  So the step per loop is
0 (no lens), a (one), sqrt(3) a (two), 2 a (three).  Over grains of all orientations the lenses are uniform in azimuth,
one per 60 deg, so the mean drift is (3 a / pi) * integral of cos(gamma) over (-rho, rho) = (6 a / pi) sin(rho):
a constant 3 a / pi^2 per radian of field path, whatever the radius (rho < 90 deg).
Checks, from the runs without interactions (first loop, before clogs form) and all runs (late drift):
  data/kz_lens_rule_per_grain.csv  per radius and number of enclosed lenses: colloids, share that follows the rule, median step
  data/kz_lens_rule_colloids_r{28,44,68}.csv  seed 0: position, grain angle and first step of every colloid
  data/kz_lens_rule_drift.csv      per run: measured late drift, rule with the measured grain angles, rule with uniform angles
Usage: python 43_kz_scan_per_grain.py
"""
from _common import *
import numpy as np, csv, importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location('s42', Path(__file__).with_name('42_kz_scan_seeds.py'))
s42 = importlib.util.module_from_spec(spec); spec.loader.exec_module(s42)
s38 = s42.modules(); s31 = s38.s31; a = s31.a


def rule(theta_deg, rho):
    """predicted step vectors (units of a) and number of enclosed lenses"""
    th = np.asarray(theta_deg, float); v = np.zeros((len(th), 2)); n = np.zeros(len(th), int)
    for k in (-1, 0, 1):
        g = th + 60 * k; ins = np.abs(g) < rho
        v[ins] += np.column_stack([-np.sin(np.radians(g[ins])), np.cos(np.radians(g[ins]))]); n += ins
    return v, n


def uniform(rho):
    return 6 / np.pi * np.sin(np.radians(rho))


if __name__ == '__main__':
    TH = {}
    rows, drows = [], []
    for job in s42.JOBS:
        if not s31.fname(job).exists():
            continue
        rho, lam, s, nl = job
        W, D = s31.load(job)
        if s not in TH:
            TH[s] = np.load(s42.field_file(s))['u']
        th, coh = s31.grain_theta(TH[s], W[0])
        v, n = rule(th, rho)
        late = (D[-1] - D[nl // 2]).mean(0) / a / (nl - nl // 2)
        drows.append([rho, lam, s, round(float(np.hypot(*late)), 4), round(float(np.hypot(*v.mean(0))), 4), round(float(uniform(rho)), 4)])
        if lam == 'none':
            st = (D[1] - D[0]) / a; err = np.hypot(*(st - v).T); mag = np.hypot(*st.T)
            good = coh > 0.8                                   # colloids well inside a grain
            if s == 0 and rho in (28, 44, 68):
                np.savetxt(DATA / f'kz_lens_rule_colloids_r{rho}.csv', np.column_stack([W[0] / a, th, coh, st]), fmt='%.4f', delimiter=',',
                           header='x_over_a,y_over_a,grain_angle_deg,psi6_coherence,first_step_x_over_a,first_step_y_over_a', comments='')
            for k in range(4):
                m = good & (n == k)
                if m.sum():
                    rows.append([rho, s, k, int(m.sum()), round(float(m.sum() / good.sum()), 4), round(float((err[m] < 0.3).mean()), 4), round(float(np.median(mag[m])), 4)])
    with open(DATA / 'kz_lens_rule_per_grain.csv', 'w', newline='') as fh:
        w = csv.writer(fh); w.writerow(['loop_radius_deg', 'kz_seed', 'lenses_enclosed', 'colloids', 'share_of_colloids', 'share_within_0.3a_of_rule_first_loop', 'median_first_step_over_a'])
        w.writerows(rows)
    with open(DATA / 'kz_lens_rule_drift.csv', 'w', newline='') as fh:
        w = csv.writer(fh); w.writerow(['loop_radius_deg', 'interactions', 'kz_seed', 'late_drift_over_a', 'rule_with_measured_grain_angles', 'rule_with_uniform_angles'])
        w.writerows(drows)
    for r in rows:
        print(*r)
    print()
    R = np.array(rows, float)
    for k in range(4):
        m = R[:, 2] == k
        print(f'{k} lenses: colloids {int(R[m, 3].sum())}, share following the rule {np.sum(R[m, 3] * R[m, 5]) / R[m, 3].sum():.4f}, median first step {R[m, 6].min():.3f} to {R[m, 6].max():.3f}')
    print(f'all: share following the rule {np.sum(R[:, 3] * R[:, 5]) / R[:, 3].sum():.4f};  no-lens share at 28 deg {R[(R[:, 0] == 28) & (R[:, 2] == 0), 4].round(4).tolist()}')
    Dn = np.array([r[3:] for r in drows if r[1] == 'none' and r[0] >= 32], float)
    print(f'late drift / rule with measured angles, no interactions, rho >= 32: {np.min(Dn[:, 0] / Dn[:, 1]):.3f} to {np.max(Dn[:, 0] / Dn[:, 1]):.3f};  rule measured / uniform, all radii: '
          f'{min(r[4] / r[5] for r in drows):.3f} to {max(r[4] / r[5] for r in drows):.3f}')
    for r in drows:
        print(*r)
