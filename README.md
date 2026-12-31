# rosensweig-frozen-transport

Topological colloid transport above a **frozen (cured) Rosensweig spike lattice** — a theory study.

A ferrofluid Rosensweig lattice that is solidified in its field becomes a self-assembled periodic
magnetic pattern. Paramagnetic colloids above it can be moved by slow loops of a uniform external
field. This repository holds a first-harmonic model of that system, the symmetry analysis, and the
scripts that reproduce every figure and table.

**Plan of paper III and the current status of each numbered result:**
[`paper/plan.md`](paper/plan.md) (Korean).

Companion repositories: [`rosensweig-lattice-dynamics`](https://github.com/cywon-commits/rosensweig-lattice-dynamics) (paper I, phonons of the liquid spike lattice) and
[`rosensweig-wave-crystal`](https://github.com/cywon-commits/rosensweig-wave-crystal) (paper II, wave crystal and Θ topology), and
[`hexagon-single-crystal-threshold`](https://github.com/cywon-commits/hexagon-single-crystal-threshold) (paper IV, when a hexagonal pattern grown from one point is a single crystal; split off from this repository on 2026-12-28).

## Main results

1. **Remanent vs induced pattern are different topological classes.** With the colloid energy
   $U\propto-\sum_i\mathrm{Re}[w_i\mu_i e^{-i\mathbf G_i\cdot\mathbf r}]$ (drive $w_i$, pattern $\mu_i$),
   a purely induced (superparamagnetic) pattern makes $U$ exactly even in $\mathbf H_0$:
   the control space is $RP^2$ instead of $S^2$. Since $\pi_1(RP^2)=\mathbb Z_2$ cannot map onto the
   torsion-free displacement group, singular objects in control space are topologically forced.
2. **Where the singular objects sit.** Remanent pattern: a wide bistable cap around the south pole
   (B/C sublattice degeneracy lifted only at third order, $\propto\cos3\gamma$). Induced pattern: three
   point-like lenses on the equator at $\gamma=60°k$, half-width $\gamma_c=2.05°$ from
   $(1-s^2)^2=16s,\ \tan\gamma_c=s/\sqrt3$. Mixed pattern: lenses on the latitude
   $\cos\beta^*=-1/[(1+\kappa)\rho]$ (exact).
3. **Integer step at $\rho\kappa=\chi_\perp H_0/M_r=1$.** A vertical-plane field rotation moves the
   colloid by one lattice vector (remanent) or two (induced, one per half turn). The step happens where the
   pattern magnetization vanishes at the south pole — a "gap closing" of the landscape — so the drive
   amplitude alone switches the class of a partially remanent pattern.
4. **Smooth pump (induced pattern, paramagnetic colloid).** A small field loop around one lens moves the
   colloid by one nearest-neighbour vector without crossing any bistable region.
5. **Dislocations are quantized sinks / sources.** With Burgers vector $\mathbf b$ and transport
   vector $\mathbf D$, particles collected at the core per loop $=(\mathbf b\times\mathbf D)\cdot\hat z/A_c$
   (full occupancy); transparent for $\mathbf D\parallel\mathbf b$. The three lens loops therefore read
   out the Burgers vector of every dislocation in a frozen polycrystal.
6. **Robustness.** Unchanged with the $|\mathbf h|^2$ term (pattern/drive field up to 0.6) and with a
   second height harmonic up to $\eta\approx0.15$ (see result 11 for larger $\eta$). Diamagnetic colloids swap the
   degenerate-phase sets ($\Phi\to\Phi+\pi$): the lenses disappear and the induced case becomes hysteretic.

7. **Excluded volume turns the sink into a clog.** The core holds only 4–5 colloids; afterwards a
   compressed single-file queue (density $\rho_j=a/\sigma$ per site) grows upstream at the
   Rankine–Hugoniot rate $f\rho_j/(\rho_j-f)$ per loop (fitted 2.50 vs 2.50, 1.49 vs 1.54 at $f=1$).
   At $f=0.5$ part of the excess slips into vacancies of the neighbouring rows.
8. **Grain boundaries.** A low-angle boundary (dislocation array) is a line sink: +1 per dislocation per
   loop, transparent for $\mathbf D\parallel\mathbf b$. A high-angle boundary is an orientation filter:
   a lens loop of radius $r_L$ stops transport into grains misoriented by $\theta\gtrsim r_L$.

9. **Induced dipoles.** By the $\sigma_vT$ symmetry the lens-loop transport is perpendicular to the
   in-plane moments. A fully occupied pinned lattice feels no net dipolar force, so lockstep transport
   survives up to $\Lambda=U_{dd}(a)/U_0\approx0.1$ (linear threshold 0.080–0.132 along the loop);
   beyond, a finite-$q$ instability pairs the colloids head-to-tail along $\hat{\mathbf H}_\parallel$
   and transport stops. For an induced pattern $\Lambda\simeq\chi_bV/(4\pi a^3\varepsilon)$ does not depend
   on the drive amplitude. A dislocation sink nucleates the collapse already at $\Lambda=0.1$.

10. **Loop design.** Every circle of radius $\rho<60°-\gamma_c$ around a lens is in the same class.
    The magic angle $\rho=54.7°$ makes the loop-averaged dipolar interaction vanish, but in the adiabatic
    regime the pinning stiffness controls stability: $k_{min}\simeq U_0G^2\delta$, with $\delta$ the angle
    to the nearest lens. The best loop lies midway between lenses ($\rho\approx30°$), raising the dipolar
    tolerance from $\Lambda^*\approx0.1$ to $\approx0.3$.

11. **Harmonics and the orientation filter.** The lens half-width is non-monotonic in the second-harmonic
    weight $\eta$ (2.1° at 0, ~0 near 0.065, ~4° at 0.15), then a non-pitchfork bistable band grows and
    merges into an equatorial ring near $\eta\approx0.25$. The best loop radius stays at 30° for every
    $\eta$; moderate harmonics raise its threshold to ~0.41. A grain misoriented by $\theta$ passes for
    $\theta<\min(\rho,60°-\rho)$, is blocked for $\rho<\theta$ ($\rho\le30°$) and is redirected
    (sum of two nearest-neighbour vectors) for $60°-\rho<\theta$ ($\rho>30°$): the filter counts enclosed lens centres.
12. **Why the lens is a puncture.** At the lens direction the trap at the inversion centre is an *exactly
    flat channel* along the transport direction $\mathbf D$ for any $\eta$ (first two shells): its Hessian is
    $[[1,\kappa],[\kappa,0]]$ with channel–transverse coupling $\kappa=(\sqrt3-27\eta)/8$. This gives the
    lens half-width in closed form, $w\simeq(27\eta-\sqrt3)^2/[48(\sqrt3-3\eta)]$ rad, zero at
    $\eta^*=\sqrt3/27\approx0.064$ (within 0.1° of the numerics for $\eta\le0.14$); a third shell $2\mathbf G$
    corrugates the channel. The filter edge stays at $\theta_c=\rho$ even for wide non-pitchfork lenses
    ($w=16°$–$20°$, shift ≤1°): harmonics change the dipolar tolerance, not the orientation resolution
    (refined in 13).
13. **Third harmonic: lens → point → fence, and what decides the filter.** On the channel line a Fourier
    component and its mirror image add with phase $e^{2\pi i k_x}$, so only integer-$k_x$ components survive;
    the first is $2\mathbf G$, a corrugation of period $a/2$ with curvature $\varepsilon=-3e_3$. The Hessian
    $[[1-9e_3,\kappa],[\kappa,-3e_3]]$ gives $w=|{\det}_0|/{\det}'$ with ${\det}_0=-3e_3(1-9e_3)-\kappa^2$,
    ${\det}'=\tfrac34(\sqrt3-3\eta)-6\sqrt3e_3$. Sharp cone tips ($e_3>0$) widen the lens; below
    $e_3^*=(3-\sqrt{9+108\kappa^2})/54$ ($-0.014$ at $\eta=0$) the singular object becomes a fence: both channel
    centres are mirror-degenerate minima on the meridian $\gamma=0$. Loops that enclose it still pump smoothly.
    Pass/block is decided by the sign of the azimuth where the colloid's branch ends in a jump (mirror
    meridian); circular loops therefore put the edge at $\theta_c\approx\rho-t^2/2\rho$ ($t$: meridional reach of the jump),
    up to 4° inside $\rho$ for sharp cones. Thermal noise blurs it by ~1° at $k_BT\approx1\%$ of the trap energy range.
14. **Fed clogs stay single file (no dipoles; see 16).** With a fed inflow and 140 loops, the queue at a sink grows at the single-file
    Rankine–Hugoniot rate $f\rho_j/(\rho_j-f)$ (within 8%) for every $f$ from 0.4 to 1, with no stalled particles off its column:
    side merging into neighbouring rows does not occur (the queue presses along the soft channel; escape needs the
    stiff transverse direction), so there is no threshold occupancy. The shortfall at $f=0.5$ in result 6 was supply
    running out in the unfed domain.
15. **Meridian loop: a cone-shape-proof orientation filter.** A spherical-rectangle loop whose legs cross the
    equator along meridians fixes the azimuth of the deciding jump, so $\theta_c=\rho$ exactly (0.25° resolution, 5 cone
    shapes × 3 radii) once the leg half-length exceeds the jump's meridional reach ($B>t$). The circle–meridian gap
    $\approx t^2/2\rho$ reads the cone-tip harmonic from transport alone.
16. **Dipoles at a fed clog: capture or leak.** For a 6° loop, $\Lambda\le0.03$ leaves the single file; at
    $\Lambda=0.06$ the clog captures neighbours and grows as a wedge ($N\propto t^{1.8}$), while the same strip without
    the dislocation does not stall at all (bulk collapse only at 0.1). For a 30° loop, $0.1\le\Lambda\le0.2$ makes the
    sink leak: particles hop sideways into vacancies at the core and no clog forms; at $f=1$ the clog returns.
17. **Kibble–Zurek, literature.** Stripe and hexagon Swift–Hohenberg ramps support the mean-field
    $\rho\propto\tau_Q^{-1/2}$; a hexagonal Bénard–Marangoni experiment deviated. No KZ study of the Rosensweig
    instability was found; notes 5.14 gives the planned ramp-plus-transport calculation.
18. **Meridian loop keeps the dipolar tolerance.** With $B\ge\rho$ its linear threshold equals the circle's
    (0.281 at 20°, 0.304 at 30°) and lock-step breaks in the same $\Lambda$ window.
19. *(moved to [`hexagon-single-crystal-threshold`](https://github.com/cywon-commits/hexagon-single-crystal-threshold))* Hexagonal KZ defects are grain boundaries.
20. **Transport on real KZ patterns.** The 30° loop pumps every grain (perfect control 100 %); about 1.7 % of the
    colloids stop per grain-boundary crossing, independent of ramp rate, so $\Phi(L)\simeq e^{-0.017L/\xi_6}$ and the
    ramp rate enters only through $\xi_6\propto\mu^{-0.17}$. *Corrected in result 24: the per-crossing loss is 5–9 %, not 1.7 %.*
21. **The leaky sink, mapped.** For the 30° loop at $\Lambda$ = 0.1–0.15 no clog forms up to $f\approx0.75$ (three
    seeds), partly at $f=0.9$, and the single file returns at $f=1$. The 30° loop already leaks partly at
    $\Lambda=0$ (growth below the single-file rate), unlike the 6° loop; dipoles complete the leak.
22. *(moved to [`hexagon-single-crystal-threshold`](https://github.com/cywon-commits/hexagon-single-crystal-threshold))* A slow threshold front makes a single crystal.
23. **Why the 30° loop leaks without dipoles.** Not sideways: its barriers into the neighbouring rows are higher than
    the 6° loop's (1.50 vs 0.62), and both sinks collect exactly one non-interacting particle per loop. The held
    particle sits 0.14a from the core and a forward push of 0.06 frees it into the row beyond (6° loop: 0.28), so
    the queue's own pressure opens the sink forward. Dipoles add the sideways route into vacancies (result 16).
24. **The operating point holds on real KZ patterns.** Interacting colloids (soft core, induced dipoles) at 75 %
    trap filling, 30° loop, on the $\mu=3\times10^{-5}$ and $10^{-3}$ patterns: non-interacting colloids pile up at
    grain boundaries without limit (30–40 % stalled after 30 loops; 5–9 % loss per crossing); exclusion alone caps it
    (13–15 %, 3–7 % permanent); at $\Lambda$ = 0.1–0.15 nobody stays stuck (0–0.4 % over the last 10 loops) and the net
    displacement stays at 0.88–0.91 of ideal: grain boundaries become delay lines, not sinks. Perfect hexagons: no stall.
25. *(moved to [`hexagon-single-crystal-threshold`](https://github.com/cywon-commits/hexagon-single-crystal-threshold))* The front criterion is a gradient, not a speed.
26. **Loop radius opens the sink.** Without interactions, arrivals stack at the core for loop radii up to 30° but
    merge into a neighbouring row for 35° and 40° (the integer $(\mathbf b\times\mathbf D)/A_c$ stays one per loop).
    With exclusion, the fed clog at $\Lambda=0$, $f=0.75$ grows 1.47–1.51/loop for 6–20°, 0.97 at 30°, 0.74 at 35°,
    and 0.02 at 40°.
27. **The operating point is reproducible.** Three KZ seeds and $f$ = 0.5–0.9 at $\Lambda=0.1$: permanent stalls
    ≤ 0.12 %, net displacement 0.86–0.94. Stalls last 1.3–1.4 loops on average (90 % ≤ 2) and start about once per
    10–13 loops; rate × duration equals the throughput loss (0.111 vs 0.111).
28. **What opens the sink is the core position, not a zero of one wave.** The loop's zeros of the three wave
    amplitudes (their winding changes at 30°) do not predict the arrival mode: off-centre loops with the same zeros
    behave as centred ones. Sliding the dislocation core along $\mathbf b$ does: for $\mathbf b=\mathbf a_1$ the
    merged fraction of eight core positions is 0, 1/8, 3/8, 5/8, 5/8, 7/8, 1 at 6, 12, 20, 25, 30, 35, 40°. The mirror
    $x\to-x$ maps $\mathbf b=\mathbf a_1$ at position $x$ to $\mathbf a_1-\mathbf a_2$ at $1/2-x$ (8/8 checked), so the
    earlier "two Burgers vectors differ" is a core-position effect (fed clog at 30°: 0.97 vs 0.83/loop).
29. *(moved to [`hexagon-single-crystal-threshold`](https://github.com/cywon-commits/hexagon-single-crystal-threshold))* Front defects come from the start, not from a lagging edge.
30. **A 40° loop on a polycrystal.** Per grain, the first-loop step is $a$ along the grain for $|\theta|<20°$ and
    $1.70a$ rotated by about 30° for $|\theta|>20°$ (symmetry prediction: $\sqrt3a$, 30°). Over a KZ pattern
    ($\mu=10^{-3}$, $f=0.75$) permanent stalls drop from 32 % (30° loop) to 5.7 % without interactions, 0.5 % with a
    soft core and 0 with $\Lambda=0.1$; throughput rises from 0.84–0.89 to 1.10–1.19 a/loop (uniform-θ prediction
    1.23). The price is the orientation filter.
31. **Where a core sits.** A core has a glide coordinate $x$ and a climb phase $\psi$. Symmetry gives
    $E(x,\psi)=E(1/3-x,\psi)$, so cores sit on the line $x=1/6$ (≡ 2/3): 132/132 relaxed Swift–Hohenberg cores within
    0.05 and 1388 isolated dislocations of ramped patterns centred on it (mean offset 0.001 ± 0.002). $\psi$ is not
    fixed by symmetry and moves with $\varepsilon$ (2.7 → 5.5 rad between 0.1 and 0.3). On the relaxed patterns every
    isolated sink is already open for the 30° loop; permanent stalls come from grain boundaries (5 of 827 at isolated pairs).
32. **The core has its own puncture.** Two fold lines of the core-held trap meet at a point $H^*$ of control space; the
    sink opens when the loop encloses $H^*$. Ten opening radii of centred and ±8°-shifted loops equal the distance to
    $H^*$ within 0.55°. This replaces the wave-zero hypothesis of 28: right form, wrong point.
33. **Dipolar tolerance of the 40° loop on a polycrystal.** No collapse of the weakest grains (predicted at
    $|\theta|\approx20°$, not seen): the stall rate is independent of grain angle and the drift falls smoothly from
    1.22 a ($\Lambda=0.15$) to 0.86 a (0.3), always above the 30° loop (0.52 a at 0.3). Reproduced on three KZ seeds.
34. *(moved to [`hexagon-single-crystal-threshold`](https://github.com/cywon-commits/hexagon-single-crystal-threshold))* Unseeded fronts: a probability set by speed.
35. **What $H^*$ is.** A corner of the region where the core-held trap exists, of two kinds: a cusp (solved directly:
    28.0° from the lens against a measured 28.5 ± 0.5°) or the crossing of two fold lines. Followed in the climb phase
    $\psi$, the cusp comes out of the lens itself and moves outward by 6–7° per radian; along it the opening radius
    agrees with the cusp equations within 0.8° above 17°. On the fold segments $\arg\kappa(H^*)-\psi=2.09\pm0.24$ with
    the row coordinate $\kappa=c_2+\bar c_3\bar c_1/|c_1|$ (zero at the lens). For 11 of 24 phases there is no point,
    only a smooth fold line. A closed form exists only for weak cores (trap at $a/\pi$, checked), not for the sinks.
36. **How fast the cusp leaves the lens.** Climbing the core by $\psi$ shifts the three wave phases at the core by
    $(-\tfrac12,1,-\tfrac12)\psi$; a field elevation step shifts them by $(-2,4,4)\,\delta e$ near the lens. Waves 1 and 2
    are therefore compensated together by $\delta e=\delta\psi/4$, wave 3 is not. With two waves the cusp obeys an exact
    one-variable reduction (checked to $10^{-15}$) and moves at 0.253 rad/rad; the third wave lowers this monotonically
    to 0.168 at full weight (0.13-0.19 along the track). The correction from the third wave is numerical only.
37. **Grain boundaries in control space.** Relaxed symmetric tilt bicrystals (6-28 deg, 28 boundaries): closer
    dislocations do not close a boundary. With transport along the boundary every boundary is sink-free from a
    35 deg loop; with transport across it 23 of 28 are open from 30 deg, but 5 hold one accumulating sink per
    period at every radius up to 45 deg, which no isolated core does. The same tilt (21.8 deg) is closed in one
    structure and open in another; the variable that separates them was not found.
38. **What a closed boundary is.** A boundary has several sites per period, each a sink over its own range of
    loop radius. In two structures a second site turns into a sink near 38 deg; where the first site is still
    closed then (21.8 deg) no radius opens the boundary, where it has opened (27.8 deg) a window 32-36 deg is left.
    A third (15.2 deg) has one site whose singular point lies at 47 deg. Neither the boundary's symmetry
    (mirror, glide, none) nor its energy separates closed from open; a 16 times slower drive changes nothing.
39. **Loop radius on KZ polycrystals.** No optimum below 40 deg: stalls fall and drift rises monotonically up to
    56 deg (drift 1.19 a per loop at 40 deg, 1.59 a at 56 deg, soft core and Lambda = 0.1). Above 30 deg a growing share
    of grains has two lenses inside the loop and steps by sqrt(3) a. The earlier operating point of 40 deg came from
    comparing 30 and 40 deg only.
40. **Limits of large loops.** No breakdown up to 68 deg (Lambda = 0.1) or at Lambda = 0.3 up to 60 deg, where the
    drift is 1.6 times that of the 40 deg loop. Per unit length of the field path (drift / sin rho) the gain is flat
    within 4 % from 32 to 68 deg at Lambda = 0.1: large loops buy reliability and dipolar tolerance, not speed.
    At weak dipoles the density becomes less uniform beyond 44 deg; at Lambda = 0.3 it stays uniform.
41. *(moved to [`hexagon-single-crystal-threshold`](https://github.com/cywon-commits/hexagon-single-crystal-threshold))* Hexagon front speed and the threshold speed of the ramp.
42. *(moved to [`hexagon-single-crystal-threshold`](https://github.com/cywon-commits/hexagon-single-crystal-threshold))* What decides the nucleus.
43. *(moved to [`hexagon-single-crystal-threshold`](https://github.com/cywon-commits/hexagon-single-crystal-threshold))* The linear problem.
44. *(moved to [`hexagon-single-crystal-threshold`](https://github.com/cywon-commits/hexagon-single-crystal-threshold))* The constant, with a controlled source.
45. *(moved to [`hexagon-single-crystal-threshold`](https://github.com/cywon-commits/hexagon-single-crystal-threshold))* The variable is $R\varepsilon_0$.
46. *(moved to [`hexagon-single-crystal-threshold`](https://github.com/cywon-commits/hexagon-single-crystal-threshold))* Ramp test.
47. *(moved to [`hexagon-single-crystal-threshold`](https://github.com/cywon-commits/hexagon-single-crystal-threshold))* Not a Fresnel distance.
48. *(moved to [`hexagon-single-crystal-threshold`](https://github.com/cywon-commits/hexagon-single-crystal-threshold))* Why the ramp constant is smaller.
49. *(moved to [`hexagon-single-crystal-threshold`](https://github.com/cywon-commits/hexagon-single-crystal-threshold))* Form of the threshold law.
50. *(moved to [`hexagon-single-crystal-threshold`](https://github.com/cywon-commits/hexagon-single-crystal-threshold))* Planted nuclei.
51. *(moved to [`hexagon-single-crystal-threshold`](https://github.com/cywon-commits/hexagon-single-crystal-threshold))* $k$ enters through the non-resonant harmonics.
52. *(moved to [`hexagon-single-crystal-threshold`](https://github.com/cywon-commits/hexagon-single-crystal-threshold))* Why about 12 $\xi$ (attempt, not a derivation).
53. **Counting lenses on a polycrystal.** A circle of radius $\varrho$ moves a grain of orientation $\theta$ by the sum of the
    lattice vectors of the lenses it encloses, $|\theta+60°n|<\varrho$: steps 0, $a$, $\sqrt3a$, $2a$. For uniform orientations the mean
    drift is $(6a/\pi)\sin\varrho$, i.e. $3a/\pi^2$ per unit length of the field path at every radius (this is the flat gain of 40).
    Three KZ patterns remade with the corrected time step, 28–68 deg (`scripts/42_kz_scan_seeds.py`, `43_kz_scan_per_grain.py`):
    94 % of the colloids inside grains follow the rule in the first loop; late drift / rule = 0.90–1.02 (no interactions) and
    0.96–1.01 ($\Lambda=0.1$) for $\varrho\ge32°$, 0.70–0.80 at $\Lambda=0.3$. At 28 deg only 5–7 % of the colloids sit in grains without a
    lens, yet the drift is 0.31–0.49 of the rule: blocked grains act as walls. `data/kz_radius_scan.csv` and `big_loops.csv` (39, 40)
    used the patterns made before the correction; seed 0 agrees with the new runs within a few per cent.

The derivations are in [`notes/theory.md`](notes/theory.md) and, from result 31 on, [`notes/theory_cores_fronts.md`](notes/theory_cores_fronts.md) (Korean).

## Layout

```
src/frt/model.py       first-harmonic pattern, minima search, dislocation (Pattern), |h|^2 + 2nd harmonic energy
src/frt/transport.py   field loops (circle, cone, great circle, meridian rectangle), adiabatic overdamped transport
src/frt/lens.py        closed-form lens latitude and half-width
scripts/01_control_space_maps.py   fig1  (~45 s)
scripts/02_rho_transition.py       fig2, data/transport_vs_rho.csv, great_circle_sectors.csv, lens_geometry.csv (~10 min)
scripts/03_induced_pump.py         fig3, data/lens_loops.csv (~20 s)
scripts/39_loehr_fence_check.py    data/loehr_fence_check.csv: remanent limit vs Loehr 2016, Eqs. (7)-(9) (~10 s)
scripts/40_paper_fig12_data.py     data/paper_borders.csv, paper_minima_count.csv: fold borders of the cap and the lenses (~2.5 min)
scripts/41_paper_trajectories.py   data/paper_trajectories.csv: lens loops and vertical-plane rotations (~15 s)
scripts/42_kz_scan_seeds.py        data/kz_scan_seeds.csv: loop radius 28-68 deg on three KZ patterns, none / Lambda 0.1 / 0.3 (fields | run | table; ~1 h 50 min on two cores)
scripts/43_kz_scan_per_grain.py    data/kz_lens_rule_*.csv: lens-counting rule per grain and mean drift (~15 s)
scripts/44_kz_stall_vs_lens_distance.py   data/kz_stall_vs_lens_distance.csv: missed steps inside grains against the distance to the nearest lens (~4 min)
scripts/45_vacancies_dipolar_tolerance.py data/vacancies_dipolar_tolerance.csv: perfect lattice with vacancies under dipoles (~4 min)
scripts/46_soft_arc_passage.py            data/soft_arc_passage.csv: a grain under a large loop that passes close to a lens (~8 min)
scripts/47_boundary_flux_large_loops.py   data/boundary_flux_large_loops.csv: gain of tilt boundaries against the jump of the transport vector; loops of 45-56 deg (relax | run | table; ~17 min)
scripts/48_boundary_second_lens_loop.py   data/boundary_second_lens_loop.csv: tilt boundaries under the loop around the lens at 120 deg (run | table; ~12 min)
scripts/49_two_array_boundary_model.py    data/two_array_boundary_model*.csv, two_array_fit_m4.csv: tilt wall as two arrays of dislocations (test | run ~50 min | table | fit ~8 min)
scripts/50_boundary_core_coordinates.py   data/boundary_core_*.csv, boundary_row_core_vs_opening.csv: model wall read from the 28 relaxed boundaries, run there, and core coordinates against late opening (validate | table ~4 min | mirror ~4 min | predict ~20 min | relate)
paper/check_numbers.py             numbers quoted in the manuscript against closed forms and data (~1 s)
paper/figures/make_figures.py      figures of the paper from data/
scripts/04_dislocation_sink.py     fig4, data/dislocation_core_counts.csv (~4 min)
scripts/05_robustness.py           data/robustness.csv (~3 min)
scripts/06_exclusion_clog.py       fig5, data/exclusion_clog*.csv (~6 min; needs script 04's cache)
scripts/07_grain_boundaries.py     fig6, data/grain_boundary_*.csv (~4 min)
scripts/08_dipolar.py              data/dipolar_*.csv, then fig7 via 08b (~20 min)
scripts/08b_plot_dipolar.py        redraw fig7 from the saved data (seconds)
scripts/09_loop_design.py          fig8, data/loop_design_*.csv (~6 min)
scripts/10_harmonics_filter.py     fig9, data/lens_width_vs_eta.csv, loop_threshold_vs_eta.csv, orientation_filter.csv (~3 min)
scripts/11_channel_filter_edge.py  fig10, data/lens_width_closed_form.csv, filter_edges_vs_eta.csv (~2 min; needs script 10's output)
scripts/12_third_shell.py          fig11, data/third_shell_width.csv, third_shell_filter_edges.csv, jump_rule.csv, filter_edge_thermal.csv (~5 min)
scripts/13_clog_long.py            fig12, data/clog_long_summary.csv, clog_long_rates.csv (~8 min; C integrator src/c/clog.c, needs gcc)
scripts/14_clog_dipolar.py         fig13, data/clog_dipolar_summary.csv, clog_dipolar_rates.csv (~1.5 h on two cores)
scripts/15_meridian_loop.py        fig14, data/meridian_loop_edges.csv, meridian_loop_B_and_calibration.csv (~8 min; needs script 12)
scripts/16_meridian_dipolar.py     data/meridian_dipolar_threshold.csv, meridian_dipolar_lockstep.csv (~2 min)
scripts/17_sh_kibble_zurek.py      fig15, data/sh_kz_defects.csv, sh_kz_orientation_length.csv, sh_kz_exponents.csv (~15 min)
scripts/18_transport_on_kz.py      fig16, data/transport_on_kz.csv (~6 min; needs script 17's fields)
scripts/19_leaky_sink.py           fig17, data/leaky_sink.csv (~1 h; reuses script 14's set-up)
scripts/21_leak_mechanism.py       fig19, data/leak_barriers.csv, leak_core_noninteracting.csv, leak_release_force.csv (~4 min)
scripts/22_kz_operating_point.py   fig20, data/kz_operating_point.csv (~1.2 h on two cores; C integrator src/c/gridclog.c; needs script 17's fields)
scripts/24_sink_vs_radius.py       fig22, data/sink_release_vs_radius.csv, clog_vs_radius.csv (~20 min; --plot redraws)
scripts/25_operating_point_robust.py fig23, data/operating_point_robust.csv (~50 min on two cores; needs script 22's runs)
scripts/26_sink_zero_geometry.py   fig24, data/sink_zero_winding.csv, sink_zero_arrivals.csv, sink_core_position.csv (--rerun recomputes cached arrivals)
scripts/26b_merging_core_clog.py   data/merging_core_clog.csv (fed clog for b = a1-a2; C integrator src/c/clog.c)
scripts/28_loop40_polycrystal.py   fig26, data/loop40_per_grain.csv, loop40_polycrystal.csv (needs scripts 17, 22, 25)
scripts/29_core_equilibrium.py     fig27, data/core_phase_*.csv, core_modes_sh.csv (relax | kz | modes | all; ~30 min)
scripts/29b_stall_sites.py         prints where permanent stalls sit (needs script 28)
scripts/30_core_fence.py           fig28, data/core_fence_jumps.csv, core_opening_*.csv (--rerun ~20 min; src/c/core_arrivals.c)
scripts/30b_mirror_line_map.py     data/core_modes_mirror_line.csv
scripts/31_loop40_dipolar.py       fig29, data/loop40_dipolar.csv (run: ~70 min; src/c/gridclog_fast.c; needs 31b, 28, 25)
scripts/31b_grain_threshold.py     data/loop_threshold_vs_grain.csv
scripts/33_core_cusp.py            fig31, data/core_cusp_branch.csv, hstar_vs_psi_fit.csv (needs sympy; ~2 min after 33b)
scripts/33b_hstar_vs_psi.py        data/hstar_vs_psi.csv (~25 min; src/c/core_arrivals.c)
scripts/33c_weak_core_cusp.py      prints the check of the weak-core cusp formula
scripts/34_cusp_two_wave.py        fig32, data/cusp_rate_vs_wave3.csv (needs sympy; ~3 min after 33)
scripts/35_boundary_control_space.py  relax | run | (none: data/boundary_sinks.csv, fig33)  SH tilt bicrystals; ~22 min
scripts/35b_core_classes.py        data/core_classes.csv (isolated core under loops around each lens; ~12 min)
scripts/36_boundary_structures.py  table | track | windows | (none: fig34)  energy, symmetry and trap following at the boundaries; ~12 min
scripts/37_kz_radius_scan.py       run | extra | (none: data/kz_radius_scan.csv, fig35)  loop radius 28-56 deg on KZ patterns; ~75 min
scripts/38_big_loops.py            run | (none: data/big_loops.csv, fig36)  loops up to 68 deg, Lambda up to 0.3; ~45 min after 37
src/frt/harmonics.py   second and third height harmonics, lens-width estimators
src/frt/sh.py          Swift-Hohenberg ramps (uniform; threshold fronts: ramp_front with optional seed, ramp_planar, ramp_strip), cone peaks, Delaunay 5/7 defects (defects_rect for strips), psi6 orientation length
src/c/clog.c           C version of the excluded-volume (+ induced-dipole) drive at a dislocation, with inflow/outflow
src/c/gridclog.c       the same drive on a gridded pattern potential in a periodic box (real KZ patterns)
src/frt/interact.py    excluded volume, dislocation arrays, two-grain pattern
src/frt/dipolar.py     induced dipolar interaction between colloids
figures/   committed figures
data/      small result tables (CSV)
cache/     regenerable intermediates (git-ignored)
```

## Reproduce

```bash
pip install -r requirements.txt
python scripts/01_control_space_maps.py   # each script is independent and deterministic
```

**Correction of 2026-12-28.** The time-step coefficient of `src/frt/sh.py` and script 29 was computed in single precision; in 512² boxes a few modes on the
critical ring did not grow. It is fixed. Checked with the corrected code: the relaxed bicrystals and dislocation cores keep their cones (median shift
about 1 % of the lattice constant or less), and the uniform ramps at $g_2=1$ keep their defect fractions within the scatter between seeds. The transport runs on ramped
patterns were not repeated, except the loop-radius scan (result 53, `scripts/42_kz_scan_seeds.py`).

## Conventions

$|\mathbf G_i|=1$, lattice constant $a=4\pi/\sqrt3$, $\mathbf a_1=2\pi(1,1/\sqrt3)$, $\mathbf a_2=2\pi(0,2/\sqrt3)$.
$\rho=\chi H_0/M_r$, $\kappa=\chi_\perp/\chi_\parallel$; the drive direction is $(\beta,\gamma)$ (polar, azimuth).
Dislocation phases $\theta_i=\mathbf G_i\cdot\mathbf r+(\mathbf G_i\cdot\mathbf b/2\pi)\varphi$, core amplitude $\tanh(r/\xi)$.

## Limits

First-harmonic, linear-response model; colloid interactions are a soft excluded volume and induced
point dipoles along the drive (no field from neighbouring colloids acting back on the pattern); the stray field is evaluated in the
local plane-wave form near the dislocation core. The remanent limit reproduces the fence of
Loehr et al., *Nat. Commun.* 7, 11745 (2016): 12 segments, vertices alternating every 30° at 69.03° (cusp) and
63.43° (atan 2) from the pole, and their Eqs. (7)–(9) agree with our fold line within 0.02° on 13 azimuths
(`scripts/39_loehr_fence_check.py`, `data/loehr_fence_check.csv`). Their text (published version, Methods)
quotes the two vertices as π/3 and 0.381π; their own Eq. (8) and our closed conditions give atan 2 = 0.3524π and
0.3835π. We compare with Eq. (8).
