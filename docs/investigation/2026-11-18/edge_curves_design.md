# B238's G4 and G5: an edge bent between its two triple junctions (design, ruling B260)

A short design for the two B238 items that change a plate edge's SHAPE: the ridge–transform staircase (G4) and the trench arc
(G5). G1–G3 (the rotations, the nearest real edge, the kind read continuously) are built and benched
(`DEFERRED.md` D-TERRAIN-22). The sources are the study `docs/investigation/2026-11-11/plate_boundary_shape_sources.md` and
its read at source `docs/investigation/2026-11-18/plate_boundary_sources_read.md`.

**Marks.** [S] read at source; [2] secondary; [A] arithmetic or code reading; ESTIMATE not measured.

## 1. The one machinery: an edge curve between fixed vertices

Both items replace the straight arc of an edge `(a, b)` between its two Voronoi vertices `v₀, v₁` with a curve `γ` from `v₀` to
`v₁`. Three rules make the partition consistent with no new straight line (B233):

1. **The vertices stay.** `γ` starts at `v₀` and ends at `v₁`, so the third plate's edges still meet it at the junction.
2. **The kite holds the curve.** Membership flips only inside the KITE `(s_a, v₀, s_b, v₁)`: the two triangles the edge
   shares with its two sites. Between the bisector arc and `γ`, a point belongs to the other plate. Outside the kite every
   point keeps its Voronoi plate. The kite's sides carry no step as long as `γ` stays inside it: on both sides the plate is
   the same. MEASURED FIRST: how often a curve leaves its kite, and by how much. A curve that leaves would be cut at the
   kite's side, which is a straight line, so it is a defect to cure, never accepted.
3. **Distances are to the curve.** Each point's boundary distance is to `γ`'s nearest piece. A piece's kind and rate come
   from the motion there: a ridge segment is pure opening, a transform is pure sliding. So the margins' widths and the
   profiles follow the pieces through G3 with no new rule: transforms raise no ridge, and a rifted margin's ramp follows the
   staircase as promontories and embayments.

## 2. G4, the ridge–transform staircase

- **The frame.** Use the pair's relative pole `E = (ω_b − ω_a)/|ω_b − ω_a|`. Transforms lie on its small circles (constant
  colatitude `θ`). Ridge segments lie on its meridians (constant longitude `λ`), at right angles to the motion: Morgan 1968;
  Lachenbruch & Thompson 1972 [2].
- **The spacing (Sandwell 1986 [S-abs]).** The spacing is `W = 6.28 Myr · v`, where `v = |ω_rel|·sin θ·V` is the local
  spreading rate and `V` is the speed a whole drift share stands for (`belts::PLATE_SPEED_PER_SHARE_MM_YR`).
  - The spacing grows with `sin θ`, so the bins are UNIFORM in the Mercator coordinate `y = ln tan(θ/2)`, of size
    `Δy = 6.28 Myr · V · |ω_rel| / R` [A]. One bin is one ridge segment.
  - The phase `y₀` is the edge's identity draw.
  - Each bin's ends are jittered within `±h·Δy`. Here `h = (10/6.28 − 1)/2 = 0.296`, so the longest segment is Sandwell's
    observed maximum ratio, 10 Myr against the mean 6.28 (a NAMED scatter bounded by the source's own maximum).
- **The segment's place.** Bin `k`'s ridge sits at the meridian where the bisector crosses the bin's middle colatitude. The
  first and the last bins run from the vertices, so rule 1 holds.
- **Where there is no staircase.** It is limited to the stretches that open at a full rate between Dick, Lin & Schouten 2003's
  ~12 mm/yr [S-abs] and Naar & Hey 1989's ~145 mm/yr [S-abs]. Outside that range the edge stays its arc: ultraslow ridges
  link at any angle, and faster offsets are microplates and overlapping centres. Between 12 and 20 mm/yr transforms do occur
  (the Southwest Indian Ridge, Ren 2022 [S-full]), so the staircase stands there.
- **OPEN: the rate's convention.** Is Sandwell's `v` the full rate or the half? His abstract does not say, and no citing paper
  read states it.
  - Toward full, weakly [A]: the East Pacific Rise's 1 050 km segment would read W/v ≈ 14 Myr on the half rate, above his
    observed maximum of 10.
  - Toward half: his model turns distance into age at `W/4v`, which reads naturally as the half rate.
  - The two differ by a factor of two in every ridge segment's length. At 50 mm/yr full, W is 314 km on the full rate and
    157 km on the half.

## 3. G5, the trench arc

- **No law.** No published law gives an arc's map radius ([S], §3 of the read). Schellart 2010's `R ∝ (η_slab/η_mantle)^(1/3)`
  reads a viscosity ratio the game does not hold.
- **The MARKED interim (B238 item G5).** Draw each convergent edge's radius from Jarrard 1986's Table 1 [S-full, 37 radii]:
  log-normal by the convergence rate.
  - Below 5 cm/yr: geometric mean 8.2°, log₁₀ SD 0.46.
  - At 5 cm/yr and above: geometric mean 23.4°, log₁₀ SD 0.41.
  - A NAMED Earth scatter of an unrecoverable history (the slab's rollback), drawn once per edge.
- **The bulge** is toward the incoming (subducting) plate, as Jarrard writes: "virtually all arc curvatures are convex with
  respect to the underthrusting plate".
- **Arcs only on old floor, straight on young.** Mahadevan, Bendick & Liang 2010 [S-full]: arcs occur where the subducting
  plate is older than ~50 Ma, straight trenches where it is younger. The game holds each plate's age share. Read it as the
  floor's age only if that is lawful; otherwise every convergent edge arcs (Question 3).
- **Geometry.** The arc is the small circle through `v₀` and `v₁` of the drawn radius. If the radius is shorter than half the
  chord, no such circle exists; the edge then stays its arc for that stretch (a slab edge, Govers & Wortel [M]), which is
  geometry and not a clamp.

## 4. Price (ESTIMATE)

| Step | Cost |
|---|---|
| The edge-curve machinery (the kite, membership, distance to a piece, the junction tests) in `land::edges` | 1–2 days |
| G4's staircase and G5's arc on it | 1 day |
| The first land's readings (curves leaving their kite, the staircase's angle histogram against Δv, coasts on great circles) and maps | half a day of machine time |
| One home-planet solve and one desert-world solve, and the renders | about 5 h of machine time |

## 5. Questions for the owner

1. **Sandwell's rate (G4): full or half?** **Recommended: full, until his data section is read.** The evidence is weak. The
   rate is named as a reading, and the doubled spacing is one constant if the paper says half.
2. **The arcs' interim (G5): Jarrard's radii, log-normal by rate, MARKED?** **Recommended: yes.** It is the one measured set,
   and B238 asked for it after the full texts, which are now read.
3. **Arcs only where the subducting floor is old (Mahadevan 2010)?** **Recommended: not now.** The plate's age share is a
   belts-window word, not the floor's age. Every convergent edge arcs until the floor's age is a law.
