# Review A — the forest by law (revision 1) against the binding rules and laws (2026-11-26)

Read-only adversarial review of `forest_by_law_design.md` (cited `D:line`) and `forest_sources.md` (`S:line`), against CLAUDE.md
(HR1–HR6, SL1–SL10), `owner_decisions_2026-09-22_believability.md` (`B:line`), `owner_decisions_2026-09-07_voxels.md` (`V:line`),
`owner_decisions_2026-08-27_seed_and_secrecy.md`, and the code the design reuses. **Verdict: three BLOCKING findings (the "where"
is client-only code; the far fold is not exact; the crossed planes are impostors), six SHOULD, three NOTES.** Arithmetic marked [A].

## BLOCKING

**1. The placement's "where" is client-only code, so the server cannot compute the same trees (SL10, V1 items 2/3/5, V4 (c)).**
D:15-17 reuses `client::ecotone`; D:30-33 promises "the planet's shard will compute the same for collision". But
`crates/client/src/ecotone.rs:1-6` says "Client-only: no wire, no store, no world change". Its default `Mode::Placed` is chosen by
an environment variable (`:77-90`), its placing threshold is an `f32` quantile (`:236-249`), its ranks sit in a 32-tile cache
(`:209-221`), and it samples differently by rung and by what is held (`:19-24`, `:891-901`: the 16 m tiles, else the 128 m, else
the node row once). The snow that would exclude trees (D:43-44) is partly `client::snow_deposit`, "the client's own look — nothing
crosses, no host reads it" (`snow_deposit.rs:21`). A server port of any of this is forbidden (V1 item 2). Kept as written, a
drawn tree and a collided tree disagree, and a client's bench switch moves the static shape.
*Fix:* one function in `vd-terrain` (the one generator), such as `forest::trees_of(cell)`, in `Gf`/recipe arithmetic (no `f32`, no
libm; `gf.rs:1-25`). It reads only the seed, the charter, the climate record and the held 16 m tile. The per-point cover law and
the placed exposure move into `vd-terrain`, and the client's texel path calls them. Snow exclusion uses
`vd_terrain::surface::SnowLine` (plus the slope's sun only if that moves too). No run switch reads it. Add a no-drift gate in T0:
server-built and client-built tree lists compared byte for byte (V1 item 3).

**2. The far fold is not exact: "the nadir share = c" and "the same expected colour at every distance" both fail (B227 B:4757-4759,
B16, W16, B23).**
- (a) `c` is not crown area. It is fAPAR, "the share of the ground the leaves cover … Beer's gap at k = 0.5 seen from above"
  (DEFERRED.md:13080-13082). `λ = c/CA` (D:47) tiles crown DISCS. The crowns' own gaps τ̄ (kept in S:168) disappear from D:107's
  `P_v(0) = 1 − c`, so the meshes draw a leaf cover of `c·(1 − τ̄)` less overlaps.
- (b) Overlaps. `fine::points` keeps about 0.98 points a cell with a core `r = cell/√π` (`points.rs:7-8`). With `s² = CA` that
  core equals the crown radius, so two crowns may stand one radius apart and share 39 % of a crown [A]. At the home planet's
  c 0.86 decile, the union lies between the Poisson 0.57 [A] and 0.84, not at c. With D:78-79's "κ = 1" core `κ(r_i + r_j)`,
  Matérn II's ceiling `λ ≤ 1/(πd²)` caps crown cover at **25 %** [A], under the cover law's land mean of 0.67
  (DEFERRED.md:13083). That is a hidden CAP (B23 B:648-656). It also needs a 5×5 neighbourhood the 3×3 rule does not read.
- (c) The tilt `P_v(0)^(A(θ)/A(0))` (D:107-108) is the Boolean-Poisson form, and it is NONLINEAR. A coarser texel's term of the
  mean λ is not the mean of the finer texels' terms. Example [A]: a 15 m cone of radius 4 m seen at 70° gives k ≈ 3.8. A texel
  half forest (c 0.8) and half meadow folds to a visible ground of 0.50, but the term of the mean gives 0.14. Every forest edge
  and treeline would change brightness at every rung swap. That is exactly what B16 forbids.
- (d) The cone model is not the asset (alpha-tested needles, the pack's own crown), so the handover band's two sides differ even
  in the mean.
*Fix:* make the far term the FOLD OF THE PLACED TREES, literally. The builder folds the real tree list into the detail map.
Coverage and lit colour come from each variant's own mesh, from a table baked offline over a fixed set of view and sun angles.
A coarser texel is the mean of the finer texels' component shares at those angles (linear, so exact), interpolated in angle.
Choose λ so that the expected placed leaf cover equals c, with the overlap and τ̄ measured and printed as readings. Judge the band
by B27's seam law (two still sides, four frames a pair) and B31's half-level tolerance.

**3. The crossed-plane far mesh is an impostor, refused by V10 (V:405-408).** The ruling reads: "No impostors. A far tree drawn as
a flat card is not believable … middle, the asset's own coarser MESH detail levels, instanced; far, the CANOPY FOLD". D:103-104
draws "the pack's crossed-plane mesh below ~8 px", and D:117 keeps it to about 1.5 km.
*Fix:* use LOD0–3 meshes down to the hand-over into the fold. Alternatively, put an amendment of V10 to the owner as renders of
both options (B246 B:4993).

## SHOULD

**4. A tree must not depend on the rung or on which tiles are held (W16, B16, B86).** D:89-92 computes trees "with its detail map"
and rebuilds them when a piece built coarse is rebuilt fine. Trees placed on a 128 m or node fallback would differ from the final
set and from the server's colliders, so they would pop when the 16 m tile lands.
*Fix:*
- A tree exists only where its 16 m tile is held, and the hand-over distance lies inside that level's served reach.
- Exactly one piece draws each tree: the piece whose footprint holds its point.
- Seat each tree on the DRAWN surface at its rung (one rung coarser, B124; morphing; thinned, B127). Seated on the solved height
  alone, trees float or sink as the rungs morph.
- The pieces' cull bounds include the trees' heights (the B55 class of far-cull pops).
- State which held data the far term reads at each rung: the 16 m cells, the 128 m far copies, and the far shares
  (`far_fold.rs:1-15`). Show that each is the fold of the finer.

**5. Hidden numbers and invented rules (B23, B38 item 4 B:1084, T9).**
- **g.** The recommended sizes from `e^(−m·D/g)` (D:62-65) need g, which is [M] 0.15 cm/yr (S:91), and a lower cutoff in D (a
  knob). The tail passes the tallest variant. T1 cannot be built until g is read.
- **±12 %** (D:57-59) is the art's range. At its ends it CAPS the law's height: Klein's line passes 45 m at 334 mm (S:58-60),
  against the pack's 19.6 m. Name it as an interim, print the share of trees outside it, and put taller and smaller variants on
  the buy list (B273).
- **H_ref** (D:76) is undefined. If it varies by stand, two point lattices meet along a line (B233). If it is one constant, it
  is a knob. The chance `λs²` must stay ≤ 1 or it caps the density. Use one named ladder level for the body, with `λs² ≤ 1`
  proven for the smallest crown.
- **"Forest/Standalone by the stand's closure"** (D:58) is an unstated threshold, so the variants switch along a contour of c.
  Decide per tree from its own neighbours instead.
- **8 px, 2 px and the band** (D:103-110) go into the client's one tuning struct (`client/src/tuning.rs`), each value measured
  under B27/B31, not chosen.
- **"The drier and the more often burnt goes to pine"** (D:71-72) is our own exclusion [A]. It reads fire, which the game does
  not hold, and it contradicts the old-growth interim (D:64). Use held fields only (the drought word on the bucket), or name it.

**6. Rulings the design omits.**
- B176 Q2 (B:4096): the needles' hue by the star's photon spectrum (Kiang 2007).
- B177 (B:4127-4128): the firs are "drawn by our own laws (wind, snow)". Snow on the crowns, by the snow law, is missing.
- B178 Q1 (B:4133): trees only where the body's life word says land plants. Today's gate, air AND a sea, is a named interim
  (DEFERRED.md:13087).
- B178 Q7: the Asset Store EULA goes in THIRD_PARTY_NOTICES, and the assets ship packed.
- B23 item 3 / B35 item 3: T1/T2 renders on the home planet and two more bodies (a lifeless body draws none).
- B246: Q1, Q4, Q5 and Q6 put to the owner as in-game renders of each option.

**7. V4 (c)/(d) and V6's record are KEPT and owed (V:134, V:189).** The record is "one object on one cell", with the tree's shape
byte and its growth stage in a side row. V4 (d) owes the skeleton→modules middle path. The design draws whole variants and
defers collision without saying how a tree is named.
*Fix:* state the tree's identity (level, cell, candidate) and its 1 m cell. Present the variant choice as V4 (d)'s interim. Derive
the collider (a trunk from D and H) from the same words on the game track (B176 Q11). Register it.

**8. The far form must fold the edits, and the frozen patch must hold the trees (V4 step 7, V6 C-4/R-15 V:198/V:220, F1).** A
canopy term built from λ shows a player's clear-cut as forest from afar. A re-solve (a new climate record or FINE_VERSION) moves
trees under built ground.
*Fix:* fold the trees as they stand (seed plus diffs) through the canopy fold family, and include trees in the frozen patch. Name
both hooks now.

**9. Q6's canopy shell (D:111-113)** would sit on the far rungs and be missing on the near ones: a shape change at the swap (B16,
W16). Unless it is the trees' own fold, it is also the canopy medium B227 refused (`ground_split_design.md:32-38`, B:4763).
*Fix:* if adopted, it morphs from nought across the trees' own hand-over band, exists only where placed trees stand, is never
collided on, and stays inside B55's band and the pieces' bounds.

## NOTES

**10. Seed and secrecy (S1, S5).** Trees are visible static shape, so they are public by construction. They pass S5.4 only while a
tree pays nothing by its seed. Any value in wood, a rare species or an old giant's yield must read live state (S5.2). Regrowth
after felling is a live-state diff (V1 item 6). Register this for the block and edit system.

**11. SL6.** Nothing new crosses if finding 1's fix holds. The far term past the 16 m reach may need the trees' fold (cover by
size) as a plane in the far shares. That would be an SL6 ask with its size (B165), not "none asked" (D:33).

**12. Tests and time.**
- HR5 coverage for the new `vd-terrain` code is owed at the base freeze (B102, B177 item 2). Name the targeted tests (B273).
- The sway is look-only and never reaches the collider (as the waves, B106).
- The placement reads annual fields only: `CoverClimate::cover` uses `green`, which is fAPAR-max (`substance.rs:1156-1163`).
  The seasonal wind drives the sway only. State both.
- Register every named interim in DEFERRED with WHAT, WHERE and WHEN: old growth, g, κ, the variant heights as stand heights
  (D:53-54), the fir playing spruce (Q2), the beach pine and the life gate.
