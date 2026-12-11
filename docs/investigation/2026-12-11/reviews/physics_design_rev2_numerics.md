> **A review agent's report on Revision 2 of the physics design (2026-12-11), kept as evidence.**
> Lens: the physics, the mathematics and the numbers. The report is the agent's own text. Nobody corrected it; where it is wrong, the design's
> Appendix A says so. The answers to each finding are in `../physics_design.md` (Revision 3, Appendix A).
> Paths are shortened: `<repo>` is the worktree's root, `<scratch>` was the session's temporary folder
> (it does not exist any more), `<cargo registry>` is the local crate cache.
> The reviewer's scripts (F1 to F8) and notes (F24) are in `numerics_scripts/`. Its run outputs (F9 to F23) were
> made again with the spike's own program; `docs/design/spikes/physics-rapier/RESULTS.md` names each file.

# Review 3 (physics, mathematics, numbers): physics design Revision 2 and the rapier spike

## 0. Status

- I hand back on the coordinator's word. Each item that I did not finish has the mark UNFINISHED.
- The harness refused the `Write` of `report.md` ("Subagents should return findings as text, not write report files"). This message is the full report. My notes, scripts and run outputs are in the scratch folder (section 5 gives each full path as F1 to F25).
- The worktree did not change: `git status --short` gives the same 5 lines as at the start.
- Files under review:
  - Design: `<repo>/docs/investigation/2026-12-11/physics_design.md` ("design", with line numbers).
  - Spike: `<repo>/docs/design/spikes/physics-rapier/src/main.rs` ("main.rs").
  - Results: `<repo>/docs/design/spikes/physics-rapier/results_clustering_off.txt` ("OFF file") and `.../results_clustering_on.txt` ("ON file").
  - Engine: `<cargo registry>/rapier3d-f64-0.36.1/` ("engine").
- What I ran: my own recomputation (Python, C); the spike's `clamps`, `lone`, `k6` (equal to the OFF file digit for digit) and `k2` in four new processes (all hashes equal to the files); a scratch copy of the spike with three new sub-commands (`x4`, `x7`, `x7t`).

## 1. Findings

### BLOCKER

**B1. Design §4.2 (lines 183–194), Q2 (837–838), G-ORBIT (690), G-SEAM (660, 700): the level term is not a law, and "an orbit is Kepler's" is false.**
The coordinator has the main fact (the lawful field is the point mass plus one quadrupole, J2 = −m/3). I confirm it: m = Ω²R³/GM = 3.8013 × 10⁻⁴, J2 = −1.2671 × 10⁻⁴. My additions (runs F3, F4):
- The design's term is only the sideways part of that quadrupole. That field has a curl. Measured (RK4, 1 s step; the control with no term holds energy to 3 × 10⁻¹⁴): a hull on an orbit round the home planet with perigee 400 km, e 0.1, i 45°, argument of perigee 45° gains +173.1 J/kg of Kepler energy each turn (+173.1, +346.3, +519.6, +693.0, +866.6 at perigees 1 to 5; linear over 20 turns). Its semi-major axis grows 49.1 m each turn. With the argument 135° it loses 173.2 J/kg each turn. First-order estimate (3π/4)·Ω²R⁵·e²·sin²i·sin 2ω/p³ = 175.3 J/kg.
- The full quadrupole holds the total energy to 1.7 × 10⁻¹⁴.
- "An orbit is Kepler's" is false in each form. Circular orbit, 400 km, i 45°: the node moves +0.0428° each turn (+0.0606°·cos i) with the design's term and with the full form; today's fold gives +0.0581°. Place after one Kepler period against the Kepler circle: i 45°: 6.45 km (design's term), 9.64 km (full form), 8.75 km (today's fold); i 90°: 10.7, 3.6, 14.5 km; i 0°: 0, 14.3, 0 km. From a circular start the radius changes by 1.52 km in one turn.
- "At 400 km: 78 % of the fold stays" (line 192) is against the ground's fold. Against today's fold at 400 km, 73.8 % stays. The cure removes 26 % there.
- No spike result tests the term. L1 (`lone`, main.rs 2462–2523) runs in the inertial frame with no term. K6 uses the whole centrifugal with no fold (`Law::acc`, main.rs 2169–2216). An equatorial G-ORBIT is blind: the design's term is zero on the equator.
- G-SEAM: the term's rest at the bound is 3.73 × 10⁻⁶ m/s² at 45° (design's form) and up to 7.46 × 10⁻⁶ at the pole (full form). That is 1.55 and 3.1 times the registered 2.4 × 10⁻⁶. Line 194 ("agrees … to the registered tide") is false by that factor.
- With the full form the weight on the ground changes by −Ω²R·P2(sin φ): 0.019 % less at the equator, 0.038 % more at the poles. Line 191 ("Nothing on the ground changes") needs new words.
- Lines 183–185: on a real oblate planet J2 is positive, and its sideways part points to the equator, as the centrifugal's does. The oblate shape makes that surface level (Clairaut: f = (3/2)·J2 + m/2). The quadrupole does not cancel the centrifugal there.
Correction: state the level term as the full quadrupole, U = (Ω²R⁵/3)·P2(s)/r³, a = Ω²R·(R/r)⁴·[ s·ẑ − ((5s² − 1)/2)·r̂ ], s = r̂·ẑ. Replace "an orbit is Kepler's" with "an orbit is that of a body with J2 = −m/3". G-ORBIT needs the closed form with J2, an inclined and eccentric case, and the energy with U. G-SEAM needs the tide plus 7.5 × 10⁻⁶ m/s², or the star system states the same quadrupole.

### MAJOR

**M1. Design §5.3 (331–356), K6 (main.rs 2232–2344), G-HANDOVER (698): the hand-over conversion is exact only for a constant acceleration.**
Evidence (run F5; my replica gives the spike's K6 rows digit for digit: 1.070e-4 m, 8.715e-4 m, 3.326e-2 m with the conversion; 0.2452, 0.2833, 0.1336 m without):
- Inside the engine the velocity lags by δv = ((n−1)/(2n))·dt·(a_in − a_now). Measured equals predicted for n = 1, 2, 4, 8 substeps: 0, 1.587e-5, 2.380e-5, 2.777e-5 m/s.
- The engine leg is first order in the tick for the pull alone: 1.070e-4, 5.356e-5, 2.683e-5 m at dt, dt/2, dt/4. Our own step is second order: 1.522e-3, 3.804e-4, 9.506e-5 m.
- The gap grows with the time in the engine (pull alone, free fall): 0.107 mm (10 s), 1.46 mm (30 s), 41 mm (100 s), 1.15 m (300 s). "0.87 mm after 10 s" is one case at one duration.
- "The hand-over adds less than the step's own error" (line 341) holds in 1 of 3 K6 cases (0.87 against 1.52 mm). Pull alone: 0.107 mm against 1.6 × 10⁻⁴ mm. Stress case: 33 mm against 8.6 mm.
- "1.5 mm off the exact law": K6's reference is the same split step at 1/64 tick, not an exact law.
- A push that changes inside the engine: a hull that hovers and then cuts its engine (Δa 9.8 m/s²) is 0.0736 m/s and 0.589 m off after 8 s when the push is sampled at tick ends, and 0.0245 m/s off when held for the tick. That equals the size of the REGISTERED alternative that line 350 rejects.
- The conversion is invalid with another substep count, when the engine's motion clamp acts (engine `substep.rs` 583–610), and with contact (line 343 says the last).
- K6's Kick rows are exact to rounding (2.1e-8, 2.8e-9, 2.9e-12 m).
Correction: G-HANDOVER states the bound |δv| ≤ ((n−1)/(2n))·dt·|Δa| and a time horizon. Write "against the same step at 1/64 tick". The Kick rows show an entry that keeps our step for a body that touches nothing.

**M2 (new). K4 on the slab (main.rs 379–495), §6.2, G-COULOMB (694): the engine's friction force points 4° to 6° away from the line of motion for a body whose footprint is not square and is turned to its motion. K4 cannot see it.** `incline` puts the box's axes on the fall line and reads only the along-slope speed.
Evidence (runs F19, F20, F21; command in section 5):
- Slab, default friction model, box 6 × 4 × 2 m, 5 t, turned 30° about the plane's normal: sideways drift in 10 s of 1.64 m at 42°, 4.12 m at 45°, 9.53 m at 60°. That is 5.1°, 4.5°, 2.5° off the fall line. The box does not turn (0.00°).
- Turned 2°: 0.34 m at 45°. Turned 20°: 3.12 m. Turned 45°: 4.59 m.
- Hull 20 × 8 × 30 m, 200 t, turned 30°: 3.25 m at 45°, 7.57 m at 60°. Turned 45°: 3.64 m and 8.75 m.
- Crate (square footprint): 0.000 m at each turn.
- Clustering on and off give the same digits. 4 inner iterations and 8 substeps change nothing (4.125 m, 4.122 m). `FrictionModel::Coulomb` is worse (11.7 m at 45°, and the box turns 10°).
- The along-slope acceleration stays within 0.14 % and the hold angle stays 40.36°. So K4 and G-COULOMB pass.
- The law: Coulomb friction on a body that slides without spin acts opposite to its velocity. The centre of pressure moves μ·h along the motion only. The law gives no sideways force for any footprint.
- Size: the force direction is off by ε = δ·tan θ/μ = 5.2° (box), 4.2° (hull). That is a sideways part of 9 % and 7 % of μ·N. G-COULOMB accepts 2.5 % of μ.
- Example: a hull that skids on level ground at 30 m/s, turned 30° to its motion, gets 0.61 m/s² sideways and leaves its line by about 4 m in a 54 m skid.
- Consistent with: the solver gives the friction impulse the direction of (effective mass × sliding velocity). With w = 1 + m·h²/I for each footprint axis, ε = ψ − atan(tan ψ·w_long/w_short) gives 4.87° (box) and 3.91° (hull) at 30°, and drifts of 4.57 m (box turned 45°; measured 4.59 m) and 3.63 m (hull turned 45°; measured 3.64 m). At 20° and 30° the estimate is 7 % to 14 % under the measured drift. UNFINISHED: I did not read the engine's constraint code for it. A full check reads the tangent solve and runs a level plane with a start speed.
Correction: G-COULOMB states the body's heading and footprint and adds a direction tolerance, or the design registers the 4° to 6°. K4 needs a turned, non-square case.

**M3. K4 on a mesh (main.rs 498–563), §6.2's trade (401–415): additions to the coordinator's fact (3).** The coordinator reads 0.5 to 2.2 % low. I read 0.7 to 2.2 % low at 1 m cells and 0.3 to 2.25 % over my whole set. We agree. My `x4` gives the spike's own case digit for digit (crate 0.84023, 0.84067, 0.84409; 65.248 mm). New, clustering off (run F17):
- The deficit grows as the cell shrinks under the crate: μ 0.8447–0.8472 (2 m cells), 0.8402–0.8441 (1 m), 0.8363–0.8370 (0.5 m), 0.8309–0.8337 (0.25 m). The worst is 2.25 % low. G-COULOMB's 2.5 % has a margin of 0.25 points.
- Grid turned 0°, 15°, 30°, 45°, 90°, 135° at 1 m cells: crate 0.8338–0.8441, box 6 × 4 m 0.8313–0.8429, hull 0.8313–0.8378.
- At 40.0° the law says "holds". The crate slides 4 to 635 mm in 60 s by grid direction on 1 m cells, 32.7 m on 0.5 m cells, 73.3 m on 0.25 m cells. The box 6 × 4 m slides 3 to 8 m on 1 m cells.
- A body that is aligned with the fall line leaves it on the mesh: the crate 2.4 to 2.8 m at 45° and 3.6 m at 60° in 10 s; the box up to 9.2 m; the hull 4.3 m (45°) and 10.0 m (60°). On the slab: 0.000 m. With clustering on: under 0.03 m (crate, box), under 0.8 m (hull). The trade of §6.2 does not list this cost.
- Clustering on (run F18): crate and box within 0.3 % of 0.85. The hull on a grid turned 45° reads 0.8464 and 0.8446 (0.64 % low, outside "within 0.5 %") and slides 1.93 m in 10 s at 40.0°.
- One row of F18 is not valid (hull turned 20°, 60°: the hull left my 62 m strip). I do not use it.
- UNFINISHED: the spike and I measured friction only on flat regular meshes. The recipe's real ground has no friction reading. The mechanism of the deficit and of the drift is not traced.
Correction: write the range with the cell size; add the drift to the trade; widen the tolerance or state the cell that it holds for.

**M4. Design §3.3 (125–129), Q5 (843–844): "the rounding does not disturb an orbit" rests on one turn.**
Evidence (runs F6, F7, F8: my C replica gives the spike's 7.3 mm unrounded and 16.7 mm rounded for the spike's own start):
- Spike's rule (1 µm and 1 nm/s, `f64::round`, main.rs 209–243), 12 start angles, median / worst place error: 1 turn 10.1 / 16.7 mm; 4 turns 76 / 110 mm; 16 turns 0.78 / 1.08 m; 64 turns 11.8 / 13.0 m; 256 turns 180 / 198 m. Unrounded: 7.3 mm, 29 mm, 117 mm, 0.47 m, 1.87 m.
- The energy grows +8.6 × 10⁻¹¹ each turn with the same sign for each start (+0.58 mm of semi-major axis each turn).
- Cause: at 6.8 × 10¹² cells an f64 holds 10 bits under the cell. An exact tie occurs once in about 1 700 to 2 100 roundings. `round` moves each tie away from zero, so outward. Arithmetic from the tie rate gives 9.6 × 10⁻¹¹ each turn.
- Ties to even (`rint`): energy within ±1.2 × 10⁻⁹ after 256 turns, place 7 to 10 m.
- The told row's µm/s grid gives 1.2 m after 1 turn and 3.2 km after 256 turns. This supports the nm/s proposal.
Correction: round ties to even. G-ORBIT runs N turns with a tolerance that grows with N. Q5 says "over one turn".

**M5. G-ENTRY note (design 710–713): "There gravity changes the peak by less than 1 %" is false.**
Evidence (run F4; flat ground, one scale height 7 160 m, 7 000 m/s, 45°): without gravity the peak is 890.1 m/s² (the closed form holds). With gravity 9.818 m/s² from 120 km: +5.65 % (150 kg/m²) and +6.76 % (2 000 kg/m²). From 80 km: +3.36 % and +4.37 %. The body gains 2·g·Δh of v² before the peak.
Correction: the expected value uses v² + 2·g·Δh, or the tolerance is 7 %, or the gate states the start height.

**M6. K3-G, G-RESTORE (699), Q4 (841–842), §6.4 (464–473): "0 mm at rest" is true by construction. The cost shows at the wake.**
- `world_forces` (main.rs 175–191) gives no force to a sleeping body. The engine's gravity is zero. `RigidBody::sleep()` sets the velocity to zero (engine `rigid_body.rs` 915–918). The bench calls it after step 0 (main.rs 846–857) because the engine wakes 10 of 10. So the row cannot fail.
- At the wake the stack dips 2.53 mm and ends 0.3603 mm off (OFF file 284). The detail run ends 0.6109 mm off (OFF file 389) against the design's "within 0.36 mm" (472).
- Under a crate's hit the rebuilt set ends 3.03 mm off against the control's 2.64 mm.
Correction: G-RESTORE gates the dip and the end offset after a wake, against a world that no rebuild touched.

**M7. K5 (design 756, 778): PASS against its own rule is not shown.**
- The rule is "the same rest quality within a factor of two". The cold settle is 0.3476 mm in the realm's frame and 2.5244 mm at a local origin (7 times). The resting speed is 1.4 × 10⁻⁸ against 7 × 10⁻¹⁶ m/s.
- Line 778 says that the control shows the same two numbers, "so … not a frame effect". The control differs by the same 7 times between the frames. It shows only that the rebuild is not the cause.
- Both readings are small in absolute terms, and the realm's frame is the better one. The decision does not change.
Correction: state the rule in absolute terms (a settle bound and a speed bound for each frame).

### MINOR

1. **K7d (main.rs 2001–2101), §6.7 (532–544).** The "through" test needs rock over the centre and 0.5 m plus the bound radius over it: 18.97 m for a hull. The "ends in rock" test does not run for a launch that leaves the block (15 or 16 of 16 hull launches from 1 000 m/s). Lowest speed 250 m/s. My stricter measure CONFIRMS the conclusion (run F22, clustering off; depth of the deepest of 27 box points under the ground at each tick's end; each launch has a sample): ball 0.13 m, crate 0.19 m (0.47 m with a 60 rad/s spin), walker 0.12 m (at 5 m/s), hull 1.39 m (95 m/s) and 1.21 m (50 m/s), 0.85 m at 7 000 m/s. The spike's own test reads 0 in each case. The bullet switch changes no digit. The hull ends at 0.000 m (run F23). The deepest cases are under the engine's own "fast" speed (it sweeps a body that moves more than half its least half-extent in a tick: ball 6.25, walker 10, crate 12.5, hull 100 m/s; engine `rigid_body_components.rs` 1126–1145). Limits of my measure: the depth is on the radial line (too large on a steep facet), 27 points can miss the deepest one, tick ends only. UNFINISHED: the steep block with caves; clustering on.
2. **K8, G-SCALE (701, 780).** "0.83 µs" is in neither file (OFF file 126, 130: 0.79 Kick, 0.92 Force). With one walker awake the step grows with the sleepers: 2.29, 2.58, 4.46, 10.42 µs for 1, 100, 600, 2 400 crates. The bench's own scan adds 5.0 µs at 2 400. "Cost no tick time" is too strong; the size is small.
3. **§6.6 (498–508).** "5.8 to 11.7 ms": the files read 6.3 and 12.1 ms (OFF), 5.5 and 12.1 ms (ON). "125 to 222 µs": 125 and 236 (OFF), 123 and 233 (ON). "30 to 65 µs": 30 and 68 (OFF), 30 and 69 (ON).
4. **§6.2 (401–415).** "2.9 µs": files 3.0 and 3.1. "13 µs": 12.8 and 14.2. "0.832": the lowest reading is 0.8325.
5. **§15 K3 (776).** "stays under 4.5 mm": OFF file 306 reads 4.5223 mm (local origin, B). "12 to 23 mm" (457) spans both frames (12.36 realm, 23.22 local origin).
6. **§6.4 (478–480).** "A new pose on a sleeping body also wakes it" shows only in the ON file (line 350: awake, 52.0 mm). The OFF file's row stays asleep. Cause: `set_position` does nothing for an equal pose (engine `rigid_body.rs` 1180–1199). "About five ticks": the hull 5 ticks (51.5 mm), the crate 10 ticks or more (201.3 mm). Both equal free fall, g·h²·M(M+1)/2.
7. **§6.4 (460–462).** "Moves less than one fine cell (0.98 mm) in the rule's time": 1 mm/s for 1 s is 1.000 mm, more than 0.977 mm.
8. **§4.1 (104, 161–163).** Tide 2.4 × 10⁻⁶: with the charter's year (34 727 239 s) 2n²r is 1.97 × 10⁻⁶ (2.07 × 10⁻⁶ at periapsis). 2.4 × 10⁻⁶ fits the Sun at 1 AU. "0.3 % high against a uniform sphere" at 10 km: 0.47 % against a uniform sphere; 0.31 % against the surface value.
9. **§4.2 (181).** "3 600 times": 3 677 with 2.4 × 10⁻⁶; 4 475 with 1.97 × 10⁻⁶.
10. **§5.1 (291–293).** At k·v·dt = 1.5 the explicit step gives the factor −0.5. The velocity turns round and halves. Growth needs more than 2. "Numerical explosion" is too strong.
11. **§13 G-FALL (688).** The example uses the stated radius (g_eff 9.8143, 4.514 s). At the ground's own radius (note 1, §4.1) the pull is 9.908, g_eff 9.9045, t 4.494 s. Equal readings at dt and dt/2 show nothing about the order: the kick-drift-kick step is exact in a uniform field.
12. **§13 G-CORIOLIS (689).** The form lacks cos φ. It holds on the equator only (7.28 mm for 100 m).
13. **§13 G-TERMINAL (692).** 49.8 m/s needs C_d·A = 0.60 m². The row gives only "0.60 m²".
14. **§13 G-ENTRY note (712).** "13.5 g" at 5° needs 7 690 m/s (the orbit speed at the ladder's radius plus 400 km gives 13.48 g). With the row's 7 000 m/s it is 11.2 g. The note states no speed.
15. **Spike constants.** `R_HOME` = 6 371 200 m (main.rs 63) against the design's 6 370 747 m. The comment at main.rs 2478 says "parabola"; the code is linear. In K4, "39.0" means "at or under the scan's first angle".
16. **§15 K7 (779).** "1.6 mm at most" (K7c) holds in the OFF file only; the ON file reads 14.2 mm.
17. **§6.5 (484–486).** An f64 holds 1 µm only to 9.0 × 10⁹ m. At the home planet's orbit (1.57 × 10¹¹ m) its step is 3.05 × 10⁻⁵ m. G-IDENTICAL names the star system at step 1.
18. **§6.4 (468–470).** The 29 mm and 31 mm dips under a 0.3 m drop are the tick's travel before the engine finds the contact (2.43 m/s × 0.02 s = 49 mm at most). Control and rebuilt runs show it alike.

## 2. Every named test, one line

| Test | Verdict |
|---|---|
| clamps | Closed forms right (400 m/s; (π/4)/dt = 39.27 rad/s). Rerun equal. No defect found. |
| L1 `lone` | G-FALL and G-ORBIT forms right. Rerun equal. Half tick 1.8 mm against 7.3 mm: second order. It does not test §4.2's term (B1). One turn only for rounding (M4). |
| K6 | Rerun equal. Replica agrees. The reference is not an exact law; first order in the engine (M1). |
| K4 slab | Closed forms right. Passes for an aligned box only (M2). Not rerun; my slab control gives 0.85000. |
| K4 mesh | Replicated digit for digit by `x4`. One grid, one direction (M3). |
| K5 | Fails its own factor-of-two rule on two readings; both small (M7). Read only. |
| K8 | One number not in the files; cost grows with the count (MINOR 2). UNFINISHED: read only. |
| K7a | Three ranges not in the files (MINOR 3). Other numbers agree. UNFINISHED: read only. |
| K7b | 0.011 and 0.048 m/s, 1.6 to 1.9 m/s agree with the files. No defect found in the reading. UNFINISHED: read only. |
| K7c | Holds in the OFF file only (MINOR 16). UNFINISHED: read only. |
| K7d | Weak criterion; conclusion confirmed by `x7` (MINOR 1). |
| K7e | 0.13 m/s, ±5 mm, under 2 × 10⁻⁵ m/s, 2.1 to 2.6 ms agree with the files. UNFINISHED: read only. |
| K2 | Four new processes: all hashes equal the files. UNFINISHED: no second machine. |
| K1 | 47 crates, 11 new names, glam 0.33.12: agree (F25). A clean build of my copy took 22.7 s. |
| K3 A, B, C | File numbers agree with "12 to 23 mm" (both frames). C: free fall for 5 to 10 ticks (MINOR 6). Read only. |
| K3 A′, D, E | 0.3476, 0.3516, 0.3486 mm: agree with "0.352 / 0.349 mm". Read only. |
| K3 F | 0.0040 mm: agree. The "one fine cell" sentence is false (MINOR 7). Read only. |
| K3 G | True by construction (M6). |
| K3 G2 | 28.95 mm against the control's 30.98 mm: agree; the end offset is 15 % more than the control's. Read only. |
| K3 detail runs | 0.6109 mm against "within 0.36 mm"; the wake by a new pose shows in the ON file only (M6, MINOR 6). Read only. |

## 3. Figures that I recomputed

| Figure (design's place) | Design | Mine | Agree |
|---|---|---|---|
| G·M = g·R² | g·R² | 3.984774 × 10¹⁴ m³/s² | yes |
| Ω from 259 597 s | — | 2.420361 × 10⁻⁵ rad/s | yes |
| Drive unit in cells (§3.3) | 2 × 10⁻⁸ m/s | 0.02 cell (µm/s), 20 cells (nm/s) | yes |
| Pull at the ladder's radius (§4.1) | 9.908 m/s², 0.92 %, 29 077 m | 9.90824, 0.919 %, 29 077 | yes |
| Star's tide at the bound | 2.4 × 10⁻⁶ | 1.97 × 10⁻⁶ (charter's year); 2.39 × 10⁻⁶ (Sun, 1 AU) | no |
| Pull at 10 km depth | 0.3 % high against a uniform sphere | 0.47 % (0.31 % against the surface) | no |
| Sideways centrifugal at 45° | 1.87 mm/s² | 1.8660 | yes |
| ½Ω²r at the bound | 8.8 × 10⁻³ | 8.8244 × 10⁻³ | yes |
| Pull at the bound | 0.439 | 0.43903 | yes |
| Step as a share of the pull | 2.0 % | 2.010 % | yes |
| Step against the tide | 3 600 | 3 677 | near |
| Bend in 100 s | 44 m | 44.12 m | yes |
| (R/r)⁴ at 400 km | 78 % | 78.38 % of the ground's fold; 73.8 % of today's fold there | wording |
| (R/r)⁴ at the bound | 0.2 % | 0.19996 % | yes |
| Rest at the bound against the tide | "to the registered tide" | 3.73 × 10⁻⁶ = 1.55 × the tide | no |
| Orbit under the level term | Kepler's | node +0.0428° a turn; +173 J/kg a turn (e 0.1) | no |
| Lapse rate (§4.3) | 6.29 K/km | 6.2915 | yes |
| Tropopause | 16.3 km, 185 K | 16.319 km, 185.33 K | yes |
| Densities | 1.186, 0.182 kg/m³ | 1.18579, 0.18171 | yes |
| Scale height aloft | 5.6 km | 5 605 m | yes |
| Hold angle (§4.7) | 40.4° | 40.3645° | yes |
| Slide at 42° | 0.37 m/s² | 0.36776 | yes |
| Fall in one tick (§5.1) | 0.098 m | 0.09818 | yes |
| k·v·dt | 1.5 | 1.5; factor −0.5, no growth | wording |
| Engine's velocity error (§5.3) | 0.0245 m/s, 0.245 m | 0.02454, 0.24545 | yes |
| K6 gaps | 0.11, 0.87, 1.5 mm | 0.1070, 0.8715, 1.522 mm | yes |
| "Less than the step's own error" | holds | 1 of 3 cases | no |
| Spin clamp (§6.2) | 39.27 rad/s | 39.2699 | yes |
| Mesh friction deficit | 0.7 to 2.1 % | 0.70 to 2.05 % from the file; to 2.25 % in my set | yes, wider |
| "Slides at 40.0°" | crate | crate 65 mm in 60 s, then stops; box 6.4 m; hull 48 mm in 10 s | partly |
| Fine cell (§6.4) | 0.98 mm | 0.9766 mm | yes |
| 1 mm/s for 1 s against the cell | less | 1.000 mm, more | no |
| Free fall at a rebuild | 51 mm, 201 mm | 51.5445, 201.269 (M = 20, 40 substeps) | yes |
| f64 step at 6.4 × 10⁶ m (§6.5) | 10⁻⁹ m | 9.31 × 10⁻¹⁰ | yes |
| Travel in a tick (§6.7) | 5 m at 250 m/s | 5.0 m | yes |
| §9 (628–631) | 7 × 10⁻⁵, 3 × 10⁻⁴ | 6.777 × 10⁻⁵, 3.082 × 10⁻⁴ | yes |
| G-FALL | 9.8143, 4.514 s | 9.814268, 4.51425 (stated radius); 9.9045, 4.494 s (ground's radius) | yes, but note 1 |
| G-CORIOLIS | (2/3)Ω√(2h³/g) | needs cos φ; 7.28 mm for 100 m | no |
| G-ORBIT | 5 545 s, 7 672 m/s | 5 545.40, 7 671.56 | yes |
| G-TERMINAL | 49.8 m/s | 49.834 (C_d·A 0.60 m²); 54 m/s at 1.70 km | yes |
| G-ENTRY | 890 m/s² at 4 246 m/s | 890.11 at 4 245.7 | yes |
| G-ENTRY, gravity | under 1 % | +3.4 to +6.8 % | no |
| G-ENTRY at 5° | 13.5 g | 11.2 g at 7 000 m/s; 13.5 g at 7 690 m/s | unclear |
| G-COULOMB at 45° | 1.04 m/s² | 1.0414 | yes |
| Rounded orbit, one turn | 16.7 against 7.3 mm | 16.7 and 7.3 mm; 180 m against 1.87 m after 256 turns | yes, one turn only |
| K2 hashes | equal in a second process | equal in 4 processes | yes |
| K1 | 47, 11, glam 0.33.12 | 47, 11, 0.33.12 | yes |

## 4. What I did not check, and why

- UNFINISHED: `k3`, `k4` (the spike's own command), `k8`, `k7a`, `k7b`, `k7c`, `k7e` were not rerun. I read their numbers in the two files. A full check runs `all` in both configurations (about 72 s each) and compares each line.
- UNFINISHED: `x7` on the steep block with caves, and with clustering on.
- UNFINISHED: friction on the recipe's real ground (no flat regular mesh). A full check slides the crate and the hull on the gentle block in several directions.
- UNFINISHED: the mechanism of the mesh friction deficit and of the sideways drift on a mesh (M3), and the engine's code for the slab drift (M2; the arithmetic agrees).
- UNFINISHED: K2 on a second machine.
- The home star's mass: not found in what I read. I checked the tide through the charter's year.
- Timing numbers: readings on a loaded machine (load average 5 to 9). I compared them with the files only.
- K1's 24 s build: one reading of my own (22.7 s).
- A force rule that also corrects the engine's velocity update (M1): not tested.

## 5. Scratch files and commands

Folder: `<scratch>/review_numerics/` (S below is this folder).

- F1 `S/recompute.py`, F2 `S/recompute_out.txt`: Part 1 (`python3 recompute.py`).
- F3 `S/orbit.py`, F4 `S/orbit2.py`: level term orbits; entry with gravity (`python3 orbit.py`, `python3 orbit2.py`).
- F5 `S/k6_replica.py`: the hand-over replica (`python3 k6_replica.py`).
- F6 `S/round_orbit.c`, F7 `S/round_probe.c`, F8 `S/round_even.c` (binaries beside them): rounding over 1 to 256 turns.
- F9 `S/run_clamps_off.txt`, F10 `S/run_lone_off.txt`, F11 `S/run_k6_off.txt`: `SPIKE_CLUSTERING=off ./target/release/spike-physics-rapier clamps|lone|k6` in the spike's own folder.
- F12 `S/run_k2_off_p1.txt`, F13 `S/run_k2_off_p2.txt`, F14 `S/run_k2_on_p1.txt`, F15 `S/run_k2_on_p2.txt`: `k2` in four processes.
- F16 `S/spike_copy/` (`src/main.rs` with `x4`, `x7`, `x7t` after the line "THE REVIEWER'S VARIANTS"; built with `cargo build --release --locked --offline`).
- F17 `S/run_x4_off.txt` (`SPIKE_CLUSTERING=off ./target/release/spike-physics-rapier x4`), F18 `S/run_x4_on.txt` (the same with no variable). Both come from the first build, before I added the turn and rate columns.
- F19 `S/run_x4_slab_off.txt` (`SPIKE_CLUSTERING=off X4_ONLY="slab" … x4`), F20 `S/run_x4_slab_on.txt`, F21 `S/run_x4_coulomb_off.txt` (`X4_ONLY="Coulomb"`).
- F22 `S/run_x7_off.txt` (`SPIKE_CLUSTERING=off … x7`), F23 `S/run_x7t_off.txt` (`… x7t`).
- F24 `S/notes.txt`: working notes, parts 1 to 5.
- F25 `S/k1_tree.txt`, `S/k1_names.txt`, `S/ws_names.txt`: K1.