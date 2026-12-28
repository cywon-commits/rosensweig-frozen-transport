# rosensweig-frozen-transport

Topological colloid transport above a **frozen (cured) Rosensweig spike lattice** — a theory study.

A ferrofluid Rosensweig lattice that is solidified in its field becomes a self-assembled periodic
magnetic pattern. Paramagnetic colloids above it can be moved by slow loops of a uniform external
field. This repository holds a first-harmonic model of that system, the symmetry analysis, and the
scripts that reproduce every figure and table.

**Paper plan and the current status of each numbered result (which are withdrawn or superseded):**
[`paper/plan.md`](paper/plan.md) (Korean).

Companion repositories: [`rosensweig-lattice-dynamics`](https://github.com/cywon-commits/rosensweig-lattice-dynamics) (paper I, phonons of the liquid spike lattice) and
[`rosensweig-wave-crystal`](https://github.com/cywon-commits/rosensweig-wave-crystal) (paper II, wave crystal and Θ topology).

## Main results

1. **Hard vs soft pattern are different topological classes.** With the colloid energy
   $U\propto-\sum_i\mathrm{Re}[w_i\mu_i e^{-i\mathbf G_i\cdot\mathbf r}]$ (drive $w_i$, pattern $\mu_i$),
   a purely induced (superparamagnetic, soft) pattern makes $U$ exactly even in $\mathbf H_0$:
   the control space is $RP^2$ instead of $S^2$. Since $\pi_1(RP^2)=\mathbb Z_2$ cannot map onto the
   torsion-free displacement group, singular objects in control space are topologically forced.
2. **Where the singular objects sit.** Hard (remanent) pattern: a wide bistable cap around the south pole
   (B/C sublattice degeneracy lifted only at third order, $\propto\cos3\gamma$). Soft pattern: three
   point-like lenses on the equator at $\gamma=60°k$, half-width $\gamma_c=2.05°$ from
   $(1-s^2)^2=16s,\ \tan\gamma_c=s/\sqrt3$. Mixed pattern: lenses on the latitude
   $\cos\beta^*=-1/[(1+\kappa)\rho]$ (exact).
3. **Integer step at $\rho\kappa=\chi_\perp H_0/M_r=1$.** A vertical-plane field rotation moves the
   colloid by one lattice vector (hard) or two (soft, one per half turn). The step happens where the
   pattern magnetization vanishes at the south pole — a "gap closing" of the landscape — so the drive
   amplitude alone switches the class of a partially remanent pattern.
4. **Smooth pump (soft pattern, paramagnetic colloid).** A small field loop around one lens moves the
   colloid by one nearest-neighbour vector without crossing any bistable region.
5. **Dislocations are quantized sinks / sources.** With Burgers vector $\mathbf b$ and transport
   vector $\mathbf D$, particles collected at the core per loop $=(\mathbf b\times\mathbf D)\cdot\hat z/A_c$
   (full occupancy); transparent for $\mathbf D\parallel\mathbf b$. The three lens loops therefore read
   out the Burgers vector of every dislocation in a frozen polycrystal.
6. **Robustness.** Unchanged with the $|\mathbf h|^2$ term (pattern/drive field up to 0.6) and with a
   second height harmonic up to $\eta\approx0.15$ (see result 11 for larger $\eta$). Diamagnetic colloids swap the
   degenerate-phase sets ($\Phi\to\Phi+\pi$): the lenses disappear and the soft case becomes hysteretic.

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
   and transport stops. For a soft pattern $\Lambda\simeq\chi_bV/(4\pi a^3\varepsilon)$ does not depend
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
19. **Hexagonal KZ defects are grain boundaries.** Ramped hexagonal Swift–Hohenberg ($g_2$ = 0.6–1.5, 512²):
    $\hat\varepsilon\propto\mu^{0.54}$ (KZ ½ with its log), but the 5/7 density goes as $\mu^{0.16-0.18}$ with
    $\rho\,\xi_6\approx0.09$ constant: defects sit on grain-boundary lines, $\rho\propto1/\xi_6$, not $\xi^{-2}$.
    $g_2$ changes the amount, not the exponent.
20. **Transport on real KZ patterns.** The 30° loop pumps every grain (perfect control 100 %); about 1.7 % of the
    colloids stop per grain-boundary crossing, independent of ramp rate, so $\Phi(L)\simeq e^{-0.017L/\xi_6}$ and the
    ramp rate enters only through $\xi_6\propto\mu^{-0.17}$. *Corrected in result 24: the per-crossing loss is 5–9 %, not 1.7 %.*
21. **The leaky sink, mapped.** For the 30° loop at $\Lambda$ = 0.1–0.15 no clog forms up to $f\approx0.75$ (three
    seeds), partly at $f=0.9$, and the single file returns at $f=1$. The 30° loop already leaks partly at
    $\Lambda=0$ (growth below the single-file rate), unlike the 6° loop; dipoles complete the leak.
22. **A slow threshold front makes a single crystal.** Growing the $\varepsilon=0$ front from one point at speed $v$
    (same $g_2=1$, $\mu=10^{-3}$, 512²): $v\le0.2$ gives no 5/7 cone at all (3500 cones, one orientation); defects
    appear between 0.2 and 0.5, at 1.3–3 times $\hat\xi/\hat t=0.16$ of the uniform ramp, and stay below the uniform
    density (half of it at $v=2$).
23. **Why the 30° loop leaks without dipoles.** Not sideways: its barriers into the neighbouring rows are higher than
    the 6° loop's (1.50 vs 0.62), and both sinks collect exactly one non-interacting particle per loop. The held
    particle sits 0.14a from the core and a forward push of 0.06 frees it into the row beyond (6° loop: 0.28), so
    the queue's own pressure opens the sink forward. Dipoles add the sideways route into vacancies (result 16).
24. **The operating point holds on real KZ patterns.** Interacting colloids (soft core, induced dipoles) at 75 %
    trap filling, 30° loop, on the $\mu=3\times10^{-5}$ and $10^{-3}$ patterns: non-interacting colloids pile up at
    grain boundaries without limit (30–40 % stalled after 30 loops; 5–9 % loss per crossing); exclusion alone caps it
    (13–15 %, 3–7 % permanent); at $\Lambda$ = 0.1–0.15 nobody stays stuck (0–0.4 % over the last 10 loops) and the net
    displacement stays at 0.88–0.91 of ideal: grain boundaries become delay lines, not sinks. Perfect hexagons: no stall.
25. *(Withdrawn, see 34: an accident of two noise seeds.)* **The front criterion is a gradient, not a speed.** Repeating result 22 at $\mu=10^{-4}$ and $3\times10^{-4}$:
    the onset speed scales as $\mu^{0.7-1.0}$, not as $\hat\xi/\hat t\propto\mu^{1/4}$ (the 5.19 prediction fails).
    The three ramps collapse on the spatial slope of $\varepsilon$ behind the front: single crystals whenever the
    slope is steep enough, $\mu/v\gtrsim0.004$ per unit length (about 0.025 per wavelength), whatever $\mu$.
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
29. **Front defects come from the start, not from a lagging edge.** In a quasi-1D strip the hexagon edge runs ahead
    of the $\varepsilon=0$ line for every $v\le0.3$ and lags only at $v=1$; nothing nucleates ahead of it. A planar
    front grown from a single-crystal seed stays defect-free up to $v=0.3$ (both noise seeds), while fronts grown
    from noise pick up defects already at $v$ = 0.1–0.2. Circular fronts started from noise hold 15–20 defects within
    $r<40$ for $v\ge0.5$; with a seeded centre, 0–2. Practical reading: seed the point where curing starts.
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
34. **Unseeded fronts: a probability set by speed.** With 24 noise seeds per point, the chance of a single-crystal nucleus
    collapses on the front speed $v$ (one half at $v\approx0.15$–0.19 for $\mu=10^{-4}$–$10^{-3}$), not on $\mu/v$. Boundaries
    formed in the nucleus are copied outward unchanged by slow fronts (0 of 15 healed), so seed or slow the start only.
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
41. **Hexagon front speed and the threshold speed of the ramp.** With equal amplitudes the hexagon amplitude
    equations give a direction-independent pushed front, $v_f=(-g_2+3\sqrt{g_2^2+15\varepsilon})/\sqrt{15}$; planar
    Swift-Hohenberg fronts agree within 3-16 % at $\varepsilon=0$ for $g_2=0.5$-$1.5$. The threshold speed of the
    unseeded ramp (0.14 at $g_2=1$) is not this speed: it is four times smaller and not monotonic in $g_2$. It is
    independent of the ramp rate over a decade, which excludes every mechanism based on linear noise amplification
    (those must scale as $\mu^{1/4}$). Its origin is still open.
    (Result 42 withdraws the last two sentences.)
42. **What decides the nucleus.** With the same noise seeds the verdict is the same for $g_2=0.7$-$1$ (90-93 of 96
    runs): it is fixed by the noise field before the pattern is nonlinear. Stronger noise gives more single
    crystals. Both follow from the ratio of the supercritical disc at nucleation to the linear coherence length,
    $R_u/\xi=v\varepsilon_j^{3/2}/2\mu$ (half of the runs are single at 4-9). The dependence on the ramp rate is
    not determined: results vary between seed sets, and the earlier claim of independence is withdrawn.
43. **The linear problem.** In the cone $\varepsilon=\mu(t-r/v)$ the noise-grown field is not local noise but a
    wave fed from the first spot, with envelope $\exp[-\tfrac23(r/\ell)^{3/2}]$, $\ell=(4v/\mu)^{1/3}$ (measured
    slope 0.72-0.91 of $\tfrac12\sqrt{\mu r/v}$). At the edge of the supercritical disc the exponent is
    $\tfrac23R_u/\xi$: the variable of result 42 is the decay exponent of this mode. Its wavevector points along
    the radius ($\langle\cos2\alpha\rangle>0.9$ beyond 2.5 a), which one lattice cannot follow: foreign grains have
    radial wavevectors and sit between the lattice directions of the nucleus. The threshold constant (4-9) is
    not derived.
44. **The constant, with a controlled source.** One isotropic spot in a noise-free static disc
    $\varepsilon_0(1-r/R)$ is enough to give polycrystals. For $\varepsilon_0=0.2$ and 0.3 ($g_2=1$) half of the
    runs are single at $R=7.7\xi$ and $7.0\xi$, as in the ramp. The constant is not universal: it moves with
    $g_2$ (4.9-9.5 $\xi$ for 1.3-0.7) and the preparation, and at $\varepsilon_0=0.1$ nearly all runs are single
    up to $11.5\xi$. A hexagon spot with up to 0.3 of isotropic admixture always gives a single crystal.
45. **The variable is $R\varepsilon_0$.** Over $\varepsilon_0=0.1$-$0.3$ (512 box for 0.1) the verdict follows
    $R\varepsilon_0^{p}$ with $p=1.0$ (0.9-1.1): half of the runs are single at $R=C\,k\xi^2=4C/\varepsilon_0$,
    $C=1.76$-$1.93$ for $g_2=1$ (1.2-1.4 for 1.3, 1.8-2.5 for 0.7). This corrects results 43-44 ($R/\xi$).
    $g_2$ does not enter the inner formation (order at $0.6R$) but the outer part and the healing. For the ramp
    it gives $v_c\approx4C\mu/\varepsilon_j^2$, independent of $\mu$ up to a logarithm (0.16-0.27; not yet tested).
46. **Ramp test.** With independent seeds in a 512 box the threshold speed is 0.110, 0.126, 0.112 for
    $\mu=10^{-3}$, $3\times10^{-4}$, $10^{-4}$ (intervals of about $\pm$35%): independent of the ramp rate, restoring
    the claim withdrawn in result 42. The static-disc constant does not carry over: half of the runs are single
    at $v\varepsilon_j^2/4\mu=0.8$-$1.2$, not 1.8, and the remaining drift is not explained.
47. **Not a Fresnel distance.** At fixed $\varepsilon_0=0.2$ the source radius (rms angular harmonic of the linear
    field) changes 2.8-fold between preparations and the half radius stays at 4.3-5.9 a: the exponent is 0.1-0.2,
    not 2. $R_{1/2}\varepsilon_0/4=1.5$-$2.1$ holds for all ten preparations, without a derivation.
48. **Why the ramp constant is smaller.** At $\mu=10^{-3}$, one spot and noise give the same constant (1.72 and 1.61
    in a static disc, 1.19 and 1.24 in a growing one), and noise after nucleation changes none of 144 verdicts.
    The growth of the disc lowers it; freezing the disc at nucleation restores part (1.40; paired 11 to 0).
49. **Form of the threshold law.** The three-wave amplitude equations contain no $k$ and allow only
    $R\sqrt{\varepsilon_0}=F(\varepsilon_0/g_2^2)$; the data exclude this. With a $g_2$-dependent ceiling the power of
    $k$ is 0.97 (0.81-1.22), so $R_{1/2}=k\xi^2h(\varepsilon_0/g_2^2)$ with
    $h$ weak ($\sim e^{0.19}$) (an effective form; results 50-51 replace the reading as a diffraction length). The disc radius acts only after nucleation (4a to 8a: 1 of 24
    single, 8a to 4a: 18), and erasing the field beyond 2.5 a at nucleation changes little: the seed of the
    polycrystal is inside the nucleus, not in the outer waves (corrects results 43-45).
50. **Planted nuclei.** Halving two of the three waves or turning one by 20 degrees changes nothing; a perfect but
    narrow hexagon still gives a polycrystal in a large disc. At fixed width the half radius goes as
    $1/\varepsilon_0$ and grows about linearly with the width: it is not a diffraction length $kw^2$. The wavenumber
    selected by the front is excluded too (cubic dispersion changed from -1 to 2 times, no effect).
51. **$k$ enters through the non-resonant harmonics.** With the waves at $|k|=0,\sqrt3,2$ damped, the verdicts for
    $g_2=0.7$-$1.4$ fall on one curve, $R_{1/2}\sqrt{\varepsilon_0}=F(\varepsilon_0/g_2^2)$ with $F=3.95, 3.47, 3.15\,a$ at
    0.1, 0.2, 0.4, and the low ceiling at $g_2>1$ disappears. The harmonics shorten the radius by
    $1-0.2g_2^2/k^4$. The $1/\varepsilon_0$ of result 45 is an effective exponent; without harmonics it is $-0.66$.
52. **Why about 12 $\xi$ (attempt, not a derivation).** If a foreign grain forms once the local growth during the wait
    for the lattice front, $\Lambda=\max\varepsilon(r)\int(1/v_f-1/4\sqrt\varepsilon)dr$, reaches a fixed value, the smooth
    discs $1-x$, $1-x^2$, $1-x^4$ at $\varepsilon_0=0.1$-$0.4$ all give $\Lambda=0.52$-$0.68$. Discs with sharp edges do not
    (0.9-1.0), the front positions measured directly do not support the picture, and $\Lambda$ is not derived.
    A weak outer shelf ($0.25\varepsilon_0$) of any width tested is harmless.

The derivations are in [`notes/theory.md`](notes/theory.md) and, from result 31 on, [`notes/theory_cores_fronts.md`](notes/theory_cores_fronts.md) (Korean).

## Layout

```
src/frt/model.py       first-harmonic pattern, minima search, dislocation (Pattern), |h|^2 + 2nd harmonic energy
src/frt/transport.py   field loops (circle, cone, great circle, meridian rectangle), adiabatic overdamped transport
src/frt/lens.py        closed-form lens latitude and half-width
scripts/01_control_space_maps.py   fig1  (~45 s)
scripts/02_rho_transition.py       fig2, data/transport_vs_rho.csv, great_circle_sectors.csv, lens_geometry.csv (~10 min)
scripts/03_soft_pump.py            fig3, data/lens_loops.csv (~20 s)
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
scripts/20_front_ramp.py           fig18, data/front_ramp.csv (~20 min on two cores; compares with script 17)
scripts/21_leak_mechanism.py       fig19, data/leak_barriers.csv, leak_core_noninteracting.csv, leak_release_force.csv (~4 min)
scripts/22_kz_operating_point.py   fig20, data/kz_operating_point.csv (~1.2 h on two cores; C integrator src/c/gridclog.c; needs script 17's fields)
scripts/23_front_vs_mu.py          fig21, data/front_vs_mu.csv, front_vs_mu_summary.csv (~45 min on two cores; reuses script 20's cache)
scripts/24_sink_vs_radius.py       fig22, data/sink_release_vs_radius.csv, clog_vs_radius.csv (~20 min; --plot redraws)
scripts/25_operating_point_robust.py fig23, data/operating_point_robust.csv (~50 min on two cores; needs script 22's runs)
scripts/26_sink_zero_geometry.py   fig24, data/sink_zero_winding.csv, sink_zero_arrivals.csv, sink_core_position.csv (--rerun recomputes cached arrivals)
scripts/26b_merging_core_clog.py   data/merging_core_clog.csv (fed clog for b = a1-a2; C integrator src/c/clog.c)
scripts/27_front_strip.py          fig25, data/front_strip.csv (quasi-1D strip fronts)
scripts/27b_planar_front.py        data/planar_front.csv (planar fronts: seeded, from noise)
scripts/27c_seeded_circular_front.py fig25b, data/seeded_circular_front.csv (needs 27b's table and script 20's cache)
scripts/28_loop40_polycrystal.py   fig26, data/loop40_per_grain.csv, loop40_polycrystal.csv (needs scripts 17, 22, 25)
scripts/29_core_equilibrium.py     fig27, data/core_phase_*.csv, core_modes_sh.csv (relax | kz | modes | all; ~30 min)
scripts/29b_stall_sites.py         prints where permanent stalls sit (needs script 28)
scripts/30_core_fence.py           fig28, data/core_fence_jumps.csv, core_opening_*.csv (--rerun ~20 min; src/c/core_arrivals.c)
scripts/30b_mirror_line_map.py     data/core_modes_mirror_line.csv
scripts/31_loop40_dipolar.py       fig29, data/loop40_dipolar.csv (run: ~70 min; src/c/gridclog_fast.c; needs 31b, 28, 25)
scripts/31b_grain_threshold.py     data/loop_threshold_vs_grain.csv
scripts/32_front_nucleus.py        fig30, data/front_nucleus*.csv (run, survey: ~1.5 h)
scripts/33_core_cusp.py            fig31, data/core_cusp_branch.csv, hstar_vs_psi_fit.csv (needs sympy; ~2 min after 33b)
scripts/33b_hstar_vs_psi.py        data/hstar_vs_psi.csv (~25 min; src/c/core_arrivals.c)
scripts/33c_weak_core_cusp.py      prints the check of the weak-core cusp formula
scripts/34_cusp_two_wave.py        fig32, data/cusp_rate_vs_wave3.csv (needs sympy; ~3 min after 33)
scripts/35_boundary_control_space.py  relax | run | (none: data/boundary_sinks.csv, fig33)  SH tilt bicrystals; ~22 min
scripts/35b_core_classes.py        data/core_classes.csv (isolated core under loops around each lens; ~12 min)
scripts/36_boundary_structures.py  table | track | windows | (none: fig34)  energy, symmetry and trap following at the boundaries; ~12 min
scripts/37_kz_radius_scan.py       run | extra | (none: data/kz_radius_scan.csv, fig35)  loop radius 28-56 deg on KZ patterns; ~75 min
scripts/38_big_loops.py            run | (none: data/big_loops.csv, fig36)  loops up to 68 deg, Lambda up to 0.3; ~45 min after 37
scripts/39_hexagon_front_speed.py  run  data/hexagon_front_speed.csv (planar hexagon fronts; ~2 min)
scripts/40_nucleus_threshold.py    run | (none: data/nucleus_threshold*.csv, fig37)  unseeded ramp nuclei, 576 runs; ~22 min
scripts/41_nucleus_mechanism.py    run | big | big512 | (none: data/nucleus_mechanism.csv, fig38)  g2 and noise scans, larger boxes; ~15 min + ~1.5 h
scripts/42_linear_spreading.py     run | (none: data/linear_spreading.csv, fig39)  linear mode of the cone, radial wavevector, foreign grains; ~2 min
scripts/43_spot_in_disc.py         run | weak | (none: data/spot_in_disc.csv, fig40)  one spot in a static disc, no noise; ~20 min each
scripts/44_spot_map.py             run | big | (none: data/spot_map.csv, fig41)  (eps0, g2) map with the order in time; ~30 min + ~20 min
scripts/45_ramp_fresnel_test.py    run | (none: data/ramp_fresnel_test.csv, fig42)  unseeded ramp at three ramp rates, 512 box; ~75 min
scripts/46_source_radius.py        run | (none: data/source_radius.csv)  source radius of the linear field for ten preparations; ~1 min
scripts/47_disc_to_ramp.py         run | (none: data/disc_to_ramp.csv, fig43; needs 44, 45, 46)  static disc to ramp, one change at a time; ~25 min
scripts/48_threshold_law.py        const | uni | cut | swap | (none: data/threshold_law.csv, fig44; needs 44, 47)  scaling test and what decides the verdict; ~45 min
scripts/49_seeded_asymmetry.py     run | width  planted nuclei with a controlled asymmetry and width; ~50 min
scripts/50_wavenumber_selection.py run  cubic dispersion changed near the ring; ~10 min
scripts/51_harmonics_off.py        run | eps | (none: tables and fig45 for 49-51; data/harmonics_off.csv, planted_nuclei.csv, wavenumber_selection.csv; needs 48)  ~40 min
scripts/52_front_lag.py            run | shelf | (none: data/disc_shapes.csv, fig46)  disc shapes and the front-lag rule, harmonics damped; ~25 min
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

## Conventions

$|\mathbf G_i|=1$, lattice constant $a=4\pi/\sqrt3$, $\mathbf a_1=2\pi(1,1/\sqrt3)$, $\mathbf a_2=2\pi(0,2/\sqrt3)$.
$\rho=\chi H_0/M_r$, $\kappa=\chi_\perp/\chi_\parallel$; the drive direction is $(\beta,\gamma)$ (polar, azimuth).
Dislocation phases $\theta_i=\mathbf G_i\cdot\mathbf r+(\mathbf G_i\cdot\mathbf b/2\pi)\varphi$, core amplitude $\tanh(r/\xi)$.

## Limits

First-harmonic, linear-response model; colloid interactions are a soft excluded volume and induced
point dipoles along the drive (no field from neighbouring colloids acting back on the pattern); the stray field is evaluated in the
local plane-wave form near the dislocation core. The exact correspondence of the hard limit with the
hexagonal-pattern results of Loehr et al., *Nat. Commun.* 7, 11745 (2016) has not yet been checked
against the paper.
