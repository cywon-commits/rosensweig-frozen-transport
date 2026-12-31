"""Checks numbers quoted in main.tex against closed forms and the data files.  Usage: python check_numbers.py
Each line prints the quoted value, the value recomputed here, and OK or DIFF.  Not every number of the paper is covered:
the list is the closed-form values and Sec. VIII (see CHANGES.md for what was taken from the notes without recomputation)."""
import csv, math
from pathlib import Path
import numpy as np
from scipy.optimize import brentq

DATA = Path(__file__).resolve().parents[1] / 'data'
bad = 0


def chk(name, quoted, value, tol):
    global bad
    ok = abs(quoted - value) <= tol; bad += not ok
    print(f'{"OK  " if ok else "DIFF"} {name}: quoted {quoted:g}, computed {value:.5g}')


def rows(f):
    return list(csv.DictReader(open(DATA / f)))


r3 = math.sqrt(3)
# closed forms
s = brentq(lambda s: (1 - s * s) ** 2 - 16 * s, 0, 0.5); gc = math.degrees(math.atan(s / r3))
chk('lens half-width (deg), Eq. gammac', 2.051, gc, 5e-4)
chk('1/(16 sqrt3) rad in deg, "close to"', 2.07, math.degrees(1 / (16 * r3)), 0.01)
chk('six lenses cover of the equator (%)', 7, 100 * 12 * gc / 360, 0.5)
chk('eta* = sqrt3/27', 0.064, r3 / 27, 5e-4)
chk('vertex atan 2 (deg)', 63.43, math.degrees(math.atan(2)), 5e-3)
chk('Rankine-Hugoniot rate at f = 0.75, sigma = 0.6a', 1.36, 0.75 * (1 / 0.6) / (1 / 0.6 - 0.75), 5e-3)
chk('elevation coefficient 1/((sqrt3-1) G a)', 0.19, 1 / ((r3 - 1) * 4 * math.pi / r3), 5e-3)
chk('(6/pi) sin 40 deg', 1.23, 6 / math.pi * math.sin(math.radians(40)), 5e-3)
chk('(6/pi) sin 60 deg', 1.65, 6 / math.pi * math.sin(math.radians(60)), 5e-3)
chk('(1+kappa) rho bound sqrt(7/3)', 1.5275, math.sqrt(7 / 3), 1e-3)
for m, tilt in ((3, 27.8), (16, 6.0)):
    chk(f'tilt angle for m = {m} (deg)', tilt, 2 * math.degrees(math.atan(r3 / (2 * m + 1))), 0.05)
# Sec. VIII A-C
R = rows('grain_boundary_line_sink.csv'); c = [int(r['D=a2']) for r in R]; p = [int(r['D=a1 (parallel to b)']) for r in R]
chk('line sink: start', 15, c[0], 0); chk('line sink: after 12 loops', 63, c[12], 0); chk('line sink: all increments 4', 4, max(np.diff(c[:13])), 0); chk('line sink: min increment', 4, min(np.diff(c[:13])), 0)
chk('D parallel b: min', 12, min(p), 0); chk('D parallel b: max', 20, max(p), 0)
R = rows('grain_boundary_transmission.csv'); T = {float(r['misorientation_deg']): float(r['relative_to_theta0']) for r in R}
for th, q in ((2, 0.93), (3, 0.73), (4, 0.55), (5, 0.43)):
    chk(f'transmission at {th} deg', q, T[th], 6e-3)
chk('transmission: max for theta >= 6', 0, max(v for k, v in T.items() if k >= 6), 0)
R = rows('boundary_structures.csv'); al = [float(r['largest_radius_with_sink_along']) for r in R]; ac = [float(r['largest_radius_with_sink_across']) for r in R]
chk('tilt boundaries', 28, len(R), 0); chk('along: largest radius with a sink, max', 30, max(al), 0); chk('along: min', 15, min(al), 0)
chk('across: open from 30 deg', 23, sum(v <= 25 for v in ac), 0); chk('across: closed up to 45 deg', 5, sum(v >= 45 for v in ac), 0)
# Sec. VIII D
P = rows('kz_scan_seeds_patterns.csv'); df = [float(r['defect_fraction']) for r in P]; xi = [float(r['xi6']) / (4 * math.pi / r3) for r in P]
chk('defect fraction min (%)', 17, 100 * min(df), 0.6); chk('defect fraction max (%)', 18, 100 * max(df), 0.6); chk('xi6 / a min', 3.0, min(xi), 0.05); chk('xi6 / a max', 3.6, max(xi), 0.05)
G = np.array([[float(v) for v in r.values()] for r in rows('kz_lens_rule_per_grain.csv')])
chk('share following the rule (%)', 94, 100 * np.sum(G[:, 3] * G[:, 5]) / G[:, 3].sum(), 0.5)
for k, lo, hi in ((1, 1.00, 1.01), (2, 1.66, 1.74), (3, 1.95, 2.00)):
    m = G[:, 2] == k; chk(f'median step, {k} lens(es), min', lo, G[m, 6].min(), 6e-3); chk(f'median step, {k} lens(es), max', hi, G[m, 6].max(), 6e-3)
m = (G[:, 0] == 28) & (G[:, 2] == 0); chk('no-lens share at 28 deg, min (%)', 5, 100 * G[m, 4].min(), 0.5); chk('no-lens share at 28 deg, max (%)', 7, 100 * G[m, 4].max(), 0.5)
D = rows('kz_lens_rule_drift.csv')


def ratio(lam, sel, den):
    q = [float(r['late_drift_over_a']) / float(r[den]) for r in D if r['interactions'] == lam and sel(float(r['loop_radius_deg']))]
    return min(q), max(q)


for lam, sel, lo, hi, name in (('none', lambda x: x >= 32, 0.90, 1.02, 'none, >= 32'), ('0.1', lambda x: x >= 32, 0.96, 1.01, 'Lambda 0.1, >= 32'),
                               ('none', lambda x: x == 28, 0.31, 0.49, 'none, 28'), ('0.1', lambda x: x == 28, 0.84, 0.86, 'Lambda 0.1, 28')):
    a, b = ratio(lam, sel, 'rule_with_measured_grain_angles'); chk(f'drift / rule ({name}) min', lo, a, 6e-3); chk(f'drift / rule ({name}) max', hi, b, 6e-3)
q = [float(r['rule_with_measured_grain_angles']) / float(r['rule_with_uniform_angles']) for r in D]
chk('rule measured / uniform min', 0.96, min(q), 6e-3); chk('rule measured / uniform max', 1.05, max(q), 6e-3)
for rho, v in ((40, 0.70), (60, 0.80)):
    q = [float(r['late_drift_over_a']) / float(r['rule_with_uniform_angles']) for r in D if r['interactions'] == '0.3' and float(r['loop_radius_deg']) == rho]
    chk(f'Lambda 0.3: mean drift / (6/pi) sin rho at {rho}', v, float(np.mean(q)), 6e-3)
S = rows('kz_scan_seeds.csv')


def rng(lam, rho, key):
    v = [float(r[key]) for r in S if r['interactions'] == lam and float(r['loop_radius_deg']) == rho]
    return min(v), max(v)


for lam, rho, key, lo, hi in (('none', 28, 'permanently_stalled', 0.45, 0.57), ('none', 32, 'stalled_per_loop_last5', 0.07, 0.14), ('none', 40, 'stalled_per_loop_last5', 0.015, 0.027),
                              ('0.1', 32, 'stalled_per_loop_last5', 0.05, 0.08)):
    a, b = rng(lam, rho, key); chk(f'{key} ({lam}, {rho}) min', lo, a, 6e-3 if lo > 0.03 else 6e-4); chk(f'{key} ({lam}, {rho}) max', hi, b, 6e-3 if hi > 0.03 else 6e-4)
chk('none: stalled per loop from 48 deg, max (< 0.005)', 0.0043, max(float(r['stalled_per_loop_last5']) for r in S if r['interactions'] == 'none' and float(r['loop_radius_deg']) >= 48), 1e-4)
chk('Lambda 0.1: permanently stalled from 32 deg, max', 0, max(float(r['permanently_stalled']) for r in S if r['interactions'] == '0.1' and float(r['loop_radius_deg']) >= 32), 0)
chk('Lambda 0.1: stalled per loop at 40 deg, mean (about 0.009)', 0.009, float(np.mean(rng('0.1', 40, 'stalled_per_loop_last5'))), 6e-4)
chk('Lambda 0.1: stalled per loop at 64 deg, max (< 0.001)', 0.0007, rng('0.1', 64, 'stalled_per_loop_last5')[1], 1e-4)
v = [float(r['stalled_per_loop_last5']) for r in S if r['interactions'] == '0.3']
chk('Lambda 0.3: stalled per loop min (%)', 4, 100 * min(v), 0.5); chk('Lambda 0.3: stalled per loop max (%)', 15, 100 * max(v), 0.5)
chk('Lambda 0.3: permanently stalled, max', 0, max(float(r['permanently_stalled']) for r in S if r['interactions'] == '0.3'), 0)
# Sec. VIII E
B = rows('boundary_flux_large_loops.csv'); far = [r for r in B if abs(float(r['loop_radius_deg']) - float(r['second_lens_enters_at_deg'])) > 2]
dev = lambda r: sorted(abs(abs(float(r[k])) - float(r['rule_gain_per_period_per_loop'])) for k in ('gain_boundary_1', 'gain_boundary_2'))
chk('boundary runs', 392, len(B), 0); chk('runs with no lens within 2 deg of the loop', 304, len(far), 0)
chk('gain = integer at one boundary', 304, sum(dev(r)[0] < 1e-9 for r in far), 0); chk('gain = integer at both boundaries', 285, sum(dev(r)[1] < 1e-9 for r in far), 0)
chk('largest step error in grains (a)', 0.03, max(max(float(r['step_error_A']), float(r['step_error_B'])) for r in far), 5e-3)
for rho in (50, 56):
    chk(f'boundaries with accumulating sinks at {rho} deg (runs)', 0, sum(int(r['accumulating_sites_boundary_1']) + int(r['accumulating_sites_boundary_2']) > 0 for r in B if int(r['loop_radius_deg']) == rho), 0)
for m, lo, hi in ((3, 0.5, None), (16, None, 2)):
    ph = math.atan(r3 / (2 * m + 1)); g = (m - 1) * math.sin(ph) * 2 / r3
    chk(f'gain per a, m = {m}, across (x2 along)', lo if lo else hi / 2, g, 0.1)
# Sec. VIII C (second crossing loop) and Eq. sigma
L2 = rows('boundary_second_lens_loop.csv')
sym = [r for r in L2 if max(float(r['core_correlation_mirror']), float(r['core_correlation_glide'])) >= 0.989]
chk('symmetric boundaries (correlation >= 0.989)', 5, len(sym), 0)
chk('symmetric boundaries: largest difference of the two loops (deg)', 5, max(abs(float(r['largest_radius_with_sink_lens60']) - float(r['largest_radius_with_sink_lens120'])) for r in sym), 0)
for rho, q in ((30, 0.30), (60, 0.51)):
    nu = rho / 30 if rho <= 30 else rho / 15 - 1
    chk(f'sigma / a at {rho} deg', q, math.sqrt(nu - 36 / math.pi ** 2 * math.sin(math.radians(rho)) ** 2), 6e-3)
X = {int(float(r['loop_radius_deg'])): r for r in rows('kz_excess_vs_jump.csv')}
for rho, q in ((32, 0.063), (56, 0.079), (68, 0.065)):
    chk(f'excess per colloid in the first loop at {rho} deg', q, float(X[rho]['excess_per_colloid_first_loop_mean']), 6e-4)
gp = np.array([float(r['mean_positive_jump_over_a']) for r in X.values()]); ex = np.array([float(r['excess_per_colloid_first_loop_mean']) for r in X.values()]); c = np.sum(gp * ex) / np.sum(gp ** 2)
chk('excess / (c <g+>) min', 0.87, float((ex / (c * gp)).min()), 6e-3); chk('excess / (c <g+>) max', 1.22, float((ex / (c * gp)).max()), 6e-3)
# model wall (Sec. VIII C)
MW = rows('two_array_boundary_model.csv'); lr = np.array([int(r['largest_radius_with_sink']) for r in MW])
chk('model wall arrangements', 160, len(MW), 0); chk('no sink from 20 deg', 75, int(np.sum(lr == 0)), 0); chk('open between 20 and 35 deg', 66, int(np.sum((lr > 0) & (lr <= 35))), 0)
chk('sink up to 40 or 45 deg', 19, int(np.sum(lr >= 40)), 0); chk('re-entrant', 4, sum(int(r['reentrant']) for r in MW), 0)
# relaxed boundaries read by the model wall (Sec. VIII C)
PR = rows('boundary_core_model_prediction.csv'); RC = rows('boundary_row_core_vs_opening.csv'); CC = rows('boundary_core_coordinates.csv')
chk('read: radii in agreement', 226, sum(int(r['radii_in_agreement_of_6']) for r in PR), 0); chk('read: radii', 336, 6 * len(PR), 0)
chk('rule "open at 25 deg": radii in agreement', 267, sum(sum((int(ch) > 0) == (rho <= 25) for ch, rho in zip(r['relaxed_sinks_at_20_45'], (20, 25, 30, 35, 40, 45))) for r in PR), 0)
lateR = np.array([int(r['relaxed_largest_radius_with_sink']) >= 40 for r in RC]); gR = (np.array([float(r['glide']) for r in RC]) + 0.25) % 0.5 - 0.25; cR = np.array([float(r['climb']) for r in RC])
boxR = (np.abs(gR) <= 0.09) & (cR >= 0.08) & (cR <= 0.27)
chk('late cases', 12, int(lateR.sum()), 0); chk('late cases in the region', 8, int((boxR & lateR).sum()), 0); chk('early cases in the region', 0, int((boxR & ~lateR).sum()), 0); chk('early cases', 44, int((~lateR).sum()), 0)
chk('model: largest radius with a sink in the late cases', 25, max(int(r['model_largest_radius_with_sink']) for r, l in zip(RC, lateR) if l), 0)
grpR = np.array([int(r['m']) * 10 + int(r['seed']) for r in RC]); DmR = np.hypot(2 * np.abs((gR[:, None] - gR[None] + 0.25) % 0.5 - 0.25), np.abs((cR[:, None] - cR[None] + 0.5) % 1 - 0.5))
nnR = np.argmin(np.where(grpR[:, None] != grpR[None], DmR, np.inf), axis=1)
chk('nearest neighbour: late recovered', 9, int((lateR[nnR] & lateR).sum()), 0); chk('nearest neighbour: early recovered', 39, int((~lateR[nnR] & ~lateR).sum()), 0)
cz = np.array([[float(r['core1_to_zero_over_a']), float(r['core2_to_zero_over_a'])] for r in CC])
chk('core to zero, min', 0.1, float(cz.min()), 0.01); chk('core to zero, max', 1.1, float(cz.max()), 0.01); chk('core to zero, median', 0.3, float(np.median(cz)), 0.03)
chk('fit correlation min', 0.955, min(float(r['fit_correlation_3a']) for r in CC), 6e-4); chk('fit correlation max', 0.982, max(float(r['fit_correlation_3a']) for r in CC), 6e-4)
chk('coordinate change with window, median', 0.03, float(np.median([float(r[k]) for r in CC for k in ('glide_change_with_window', 'climb_change_with_window')])), 0.006)
chk('coordinate change with window, max', 0.17, max(float(r[k]) for r in CC for k in ('glide_change_with_window', 'climb_change_with_window')), 0.006)
mw60 = [r for r in MW if r['lens_azimuth_deg'] == '60' and abs((float(r['glide_1']) + 0.25) % 0.5 - 0.25 + 0.033) < 2e-3 and abs(float(r['climb_1']) - 0.435) < 2e-3]
chk('model map: arrangements at glide -0.03, climb 0.44', 10, len(mw60), 0); chk('of these with a sink to 40-45 deg', 7, sum(int(r['largest_radius_with_sink']) >= 40 for r in mw60), 0)
print('\n' + ('all checks passed' if not bad else f'{bad} differences'))
