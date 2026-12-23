# The clouds' far/near switch in the descent (2026-12-19/20, ruling B416: "Cloud switch")

The descent film (`film156`, `orbit156`) and the forced-near descent (`orbit155c9`, `VD_CLOUDS_DEBUG=9`): between ~1 600 and
900 km the far field's bright decks over the sea give way to the near field's broken cumulus — the cover the eye sees changes.

★ **READ THE LAST SECTION FIRST (2026-12-22): items 2 and 6 below were WRONG.** The near clouds could cover no more than some 0.37
of the sea and 0.42 of the land, whatever the climate asked for, and each was lit as if it held the mean column's water; that is the
switch's cause, and it is cured. No law of the clouds' form was needed for it: the thickness law (ruling B417) was a second look
for the clouds near the eye. THE OWNER CHOSE TODAY'S CLOUDS WITH THE CURES (ruling B426, 2026-12-22: "today, cured"); the thickness
law stays a bench switch, not worked on further.

## Measured (hovers on the descent's own line, the clouds' clock held at 1 035.6 s, `client-v22-rb97`…`rb99`)

The pictures (scratch folder `clouds157/`): `hover_pairs.jpg` (2 500 / 1 600 / 1 100 km, the default against the near field
alone), `cover_view.jpg` (1 600 km: the picture, the cover in grey `VD_CLOUDS_DEBUG=4`, the near field alone; and 400 km),
`near_far_400.jpg`, `mip0_deck.jpg`. Brightness is the display's green level over a patch, its excess over clear sea.

1. **The cover is the parent field's two states.** At 1 600 km whole regions read 0.70–0.74 grey (white) or ~0 (black), sharp
   edged — overcast decks and clear sea at the climate's mean.
2. **The near field CAN draw any cover** (the visible cover read back, `VD_CLOUDS_VISIBLE_LOG=1`): its columns' visible share
   (τ ≥ 1 from above) at coverage 0.19 / 0.32 / 0.44 / 0.51 / 0.57 / 0.63 is 0.01 / 0.14 / 0.53 / 0.77 / 0.97 / 1.00 over the
   sea (land alike) — no erosion ceiling. ★ WRONG (2026-12-22): these numbers are right, but the march asked for a coverage of at
   most 0.40, so it never drew more than 0.37 of the sea's columns (0.42 of the land's).
3. **Where its clouds are resolved and sparse the far field agrees** (400 km over land, `VD_CLOUDS_DEBUG=15` — the far field
   alone — against the default's near march): the patches' mean within one level (107.0 / 105.9, 107.1 / 107.0, 100.9 / 101.1).
4. **Over the decks the far field is 1.6–2 × brighter** (the excess over the sea, near / far): 0.60 and 0.57 at 1 100 km, 0.58 and
   0.50 at 1 600 km — the same at both heights, so not the near march's distance alone. (MEASURED AGAIN on 2026-12-22 with the
   clouds' light cured, one login each, the parts of the picture where the cover is at least 0.8 of its highest: 0.48 before the
   cure and 0.49 after it at 1 600 km, 0.57 and 0.57 at 1 100 km; at the weather's finest level 0.69 and 0.74. The shadows that went
   out for minutes had no part in this switch.)
5. **Two causes measured, both small.** (a) The plane-parallel albedo bias: the near field's visible columns give Cahalan et al.
   1994's effective thickness `χ = e^⟨ln τ⟩/⟨τ⟩` = 0.69–0.76 (sea) / 0.64–0.75 (land) at visible covers 0.3–0.8, 0.86–0.99 at full
   coverage; built into the far field (the share table's second channel, `cover_chi`): near / far 0.58 → 0.61, 0.50 → 0.54.
   (b) The weather's level: the near march at the weather's finest level (`VD_CLOUDS_DEBUG=16`) 0.58 → 0.65, 0.50 → 0.70.
6. **The rest is the near field's FORM.** ★ WRONG as the switch's cause (2026-12-22): the dark gaps were the cover that the march could
   not ask for: with its right cover and its right light the same near field draws the closed deck that the far one draws (the last
   section). As written on 2026-12-19: at every distance and level the near field draws a deck's cover as a field of separate
   cumulus cells with dark gaps between (`mip0_deck.jpg`); the far field draws the cover's mean as a closed bright deck — which
   is what an overcast region of the climate's cover is (a stratocumulus deck, Earth's from orbit). The near field has no
   stratiform form: the low sheets parked with the two-layer climate (rulings B149, B157, B159, B173) are this switch's carrier.

## What the cure needs (for the owner's ruling; written on items 2 and 6 before their correction)

(a) **The near field draws sheets where the cover closes** — a morphology law by the cover (closed cells and decks at high
cover, open cells and cumulus below), so its mean look is the far field's at the hand-over; the decks then stay at every height.
Research first (the cloud-regime literature: open/closed mesoscale cells, Wood & Hartmann 2006; the transition by cover and the
inversion's strength), then a bench with pairs from orbit, 60 km and the ground.
(b) **The far field draws what the near field draws** (its mean reflectance read from the near march) — the switch would not
show, but the decks would vanish from orbit everywhere (the planet's cloud look from space dims ~40 % over overcast regions).

Bench code in the working tree: the visible cover's read back and log (`VD_CLOUDS_VISIBLE_LOG=1`, the counts' stride 4 with the
columns' τ and ln τ sums), the views 15 (far alone) and 16 (near alone at the finest weather level), and `χ` applied in the far
field (a lawful change of ~3–4 levels on the decks; the default until ruled otherwise).

## The thickness law's first bench (ruling B417, 2026-12-20; `VD_CLOUDS_FORM=1`, `client-v22-rb100`)

The research note `cloud_form_sources.md` (candidates A–C; A + B recommended) → candidate A built alone behind the switch:
the low and middle layers one column from the parcel's base; its cloud `h = h̄ + σ_h·g` thick (Considine et al. 1997 / Wood &
Hartmann 2006), `g` the weather's own deviate (the randomized probability transform over its histogram bin, the shape noise
the uniform variate — the weather holds exactly nought on ~ a fifth of its texels), `a = Φ⁻¹(1 − C)`, `σ_h = (D − h₁)/(λ − a)`,
`h̄ = h₁ − σ_h·a`, `h₁` the adiabatic depth where τ from above reaches one; full adiabatic water; no eraser. The visible cover's
and the far profile's tables are measured on it (the visible pass now takes the switch).

1. **THE COVER DRAWN**: visible share 0.058 / 0.188 / 0.385 / 0.513 / 0.651 / 0.733 at covers 0.06 / 0.19 / 0.38 / 0.51 / 0.63 /
   0.70 (★ "today's medium the same by its share table" stood here and was WRONG: today's medium drew 0.05 / 0.15 / 0.26 / 0.32 / 0.36 /
   0.37 of them); past ~0.76 it runs over (0.81 at 0.76, 0.98 at 0.83) — the coverage
   table's coarseness at the weather's empty end, which the bench reads its distribution from (a weather histogram table owed).
2. **THE SWITCH CURED IN BRIGHTNESS**: near / far over the decks 1.00 and 0.95 at 1 600 km, 1.00 and 0.96 at 1 100 km (today
   0.58 and 0.50); a deck stays a deck from orbit through the hand-over, its edges sharpening as the near field takes over
   (`form_handover.jpg`, `form_1600.jpg`, `form_1600_deck.jpg`). (True of this bench, whose clouds held the whole adiabatic water.
   Since B420's share the near clouds were lit as if they still held all of it, and the near field was 1.79 × the far one; found and
   cured on 2026-12-22, the last section.)
3. **NOT YET BELIEVABLE NEAR**: at 60 km over the deck (`deck60_pair.jpg`) the form draws one featureless white sheet — every
   column carries the full adiabatic water through the column's depth (a visible column's mean τ ≈ 90 against ≈ 8 in today's
   medium, whose weather "fullness" stood for a sub-adiabatic factor), so each column reflects nearly all the light and nothing
   textures the top. OWED for it, by the note's own list: the tops' undulation (σ_top, a marked Earth reading), the cells' scale
   (B: 35–40 × the layer's depth), and the water's ENTRAINMENT DILUTION (the climate's own entraining parcel, Neggers et al.
   2002, already computes the cumulus' condensate against the adiabat — today's clouds stand in for it with the weather).
4. **A DEFECT FOUND BESIDE IT (today's default)**: at 60 km over the sea the cumulus field holds thin straight dark cracks
   (`deck60_lines.jpg`) — B233; carrier unmeasured (a shadow cascade's edge or the cover map's).

## The straight cracks in the default cumulus — CURED (ruling B418 item 1, 2026-12-20)

At 60 km over the sea the cumulus field held thin straight dark lines crossing at an angle (`deck60_lines.jpg`). Carrier
narrowed by views at the same pose (`crack_views.jpg`, `crack_views2.jpg`): not the clouds' shadows on the ground (view 10 shows
none); in the clouds' own drawing, along the climate grid's rows and columns. CAUSE: the climate textures (the cover, the wind,
the land's share, the clouds' floor, `full_bilinear` for the column and the air) were read by `textureGather` — the HARDWARE's
quad, chosen at its own sub-texel precision — and weighted by the shader's `fract(uv·size − 0.5)` (2026-12-17's full-precision
reading for the rain's edges): in a thin band at every texel boundary the two disagreed and the four texels were weighted as their
neighbours'. CURE: `full_bilinear` chooses the quad itself (`floor(uv·size − 0.5)`), loads the four texels (`textureLoad`, the
sampler's addressing kept: across repeats, down clamps) and weights them in full precision; every climate read goes through it.
`crack_fix.jpg`: the same pose and clouds' clock, the cracks gone, the field otherwise the same (`client-v22-rb101`).

## The thickness law completed on the bench (ruling B418 "Complete the law", B420; 2026-12-21)

**The water the clouds keep (B420).** The climate record's version 13 carries each cell's adiabatic fraction per season (the
entraining parcel's liquid water path over its undiluted twin's; a capped layer's one); the client reads it beside the floor
(`cloud_adiabatic_at`): lowest 0, median 0.25, highest 1 over the floor's texels; the extinction `f^(2/3)` of the adiabatic's,
in the near field (`sample_media`) and the far (`far_chi`). The record's own column under the form: depth median 585 m (takram's
interim 1 450 m), bases' spread 40 m, tops' spread 14 m.

**Three bench defects found on the way (`client-v22-rb102`).**
1. *The form's columns were cut flat at the parcels' reach.* The march, the shadow map and the eye's rain take a sample only
   inside `layers_reach` — the parcels' lowest base to their highest top, ~650 m over the floor at the record's medians — while
   the form let a column stand to twice its depth (~1 170 m): every thicker column ended flat at the reach (in B418's first bench,
   on takram's 1 450 m with no tops' spread, at 1 450 m — part of the featureless sheet). CURE: the form's own reach
   (`form_reach`), every column's base and top inside it; `h` at most twice its parcel's depth (the bench's bound, MARKED: it trims
   2–3 % of the columns at covers 0.3–0.72).
2. *The column's deviate was not standard.* The weather's probability was read once from its turned and globe-blended draw
   (whose distribution is not the texture's), the tie's variate was the shape noise's raw value (not uniform), and the weather's
   function came from bisecting the coverage table (half floats, coarse covers at the weather's empty end — the overshoot past
   ~0.76). CURE: THE DEVIATES' TABLE (`clouds_cover.wesl`'s `cover_deviates`, binding 66/67): the weather texture's and the shape
   noise's own distribution functions at every level, from the histograms the cover pass already counts; each read becomes its
   own standard deviate, the deviates blended as the globe and the drift blend the reads (which keeps a standard deviate through
   every turn); the ties spread by two independent uniforms `Φ(g_s)` from the shape noise's own turned deviates.
3. *The deck had no regime.* Every column stood on its parcel's base. CURE: THE REGIME FROM THE RECORD (no new data): a cell is
   capped where its tops' spread is nought and its water adiabatic whole — only `cloud_heights`' capped branch writes both —
   per season, between the season pair and the cells (`season_capped`, the floor texture's third channel): under a capped layer
   the column hangs from its parcel's top (a deck varies at its base under a flat top, Wood & Hartmann 2006), where the parcels
   lift it stands on its base; the share between in a blend of the two intervals (no edge).

**The pictures of the three cures (`client-v22-rb103`; `deck60_b418c.jpg`, `deckground_b420.jpg`).** At 60 km the deck closes
with faint relief where it breaks, still a near-featureless white sheet over its closed part; from the ground the diluted water's
deck shows WOOD-GRAIN LINES — the weather texture's probability transform steps the column's thickness at each of its 8-bit bins
(a read spread across its bin by the tie's variate jumps one bin's share where the weather crosses a bin's edge), and its exact
nought on ~ a fifth of its texels is a point mass no continuous transform spreads; the drawn visible cover still ran over past
~0.6 (0.82 at 0.76, 0.90 at 0.83, 0.97 at 0.89; the texels' counts against the filtered reads). Two regime readings (`rb103`):
the floor's texels 22 % capped, 53 % lifted; 34 % keep under a hundredth of their adiabatic water (the climate's entraining
parcel never saturating: those cells' clouds have almost no depth either — the form draws almost nothing there, near and far,
whatever the cover says; registered, measured again on the cells' pictures).

**The cells and the thermals (candidate B, `client-v22-rb105`, `rb106`).** The column's deviate is no longer the weather's: the
shape noise sized to the mesoscale cells (its dominant Worley cell, an eighth of its 3 333 m period, at `λ₁ = 37.5·z_i`, `z_i`
the layer's top over the ground — Wood & Hartmann's 35–40, MARKED), at the two power-of-two scales round `λ₁` blended by its
logarithm (`parcel_field`'s seam-free rule), each read its own standard deviate through the noise's filtered distribution
(`cover_deviates`, the shape's rows alone), turned with the shape's two draws; the thermals' band the parcels' own deviate `ξ`
(B162), its share of the variance `(z_i/λ₁)^(2H)` by the parent's `H = 1/3` (8 %). Continuous: no tie, no bin's step. THE
CAPPED DECK'S TOP undulates by 3 % of `z_i` with `ξ` (Brooks's lidar 6–14 m over 507–983 m, Boers et al.'s 30–40 m over ~900 m;
MARKED, the middle of their 1–5 %), the base hanging from it. Owed: the cells' draws are renewed at the shape's own turnover
(3.3 km), faster than a 37 km cell lives.

**The thin water's columns (`client-v22-rb107`).** At 1 600 km, the season held, the form (`rb103`) lost most of the cover
today's default draws (the sea's decks) and its remaining deck ended in straight right-angled steps (`hov1600_rb103.jpg`). CAUSE:
where the climate's entraining parcel keeps almost no water (a third of the floor's texels), the depth `h₁` at which a column's
optical depth from above reaches one passes the bench's bound of twice the parcel's depth, so no column there was visible — the
cover lost, and its edge the fraction's iso-line between the climate's cells (a bilinear field's straight segments). CURE, the
law's own boundary: only the visible columns are drawn (`g ≥ a`, B150 item 3: a thinner column is no cloud) and each at least
`h₁` deep (`form_least_depth`); where the parcel's depth is under `h₁`, `σ_h → 0` and every visible column stands `h₁` deep —
the cover kept, at the least cloud that is one; the form's reach and the far field take the same least depth; the per-sample
sub-visible test is not the form's (it judged one sample, not its column). OWED to the owner: the climate's cover and its
entraining parcel disagree over those cells (the parcel keeps no water where the cover says cloud).

**The thin water's two causes, measured (`client-v22-rb108`, rb109; 2026-12-21).** `rb107`'s pictures from 1 600 km were
`rb103`'s again: the sea's decks lost and the straight-edged hole (~650 km, one climate cell) still cut. The bench's view 23 (the
ground coloured by the fraction, magenta where capped) showed the sea at f < 0.01 everywhere in the view and the hole NOT on such
cells, but on the lifted land cells beside the capped ones (f 0.1–0.7). TWO DEFECTS. (1) THE FORM'S WATER: `sample_media` read a
column's water at its height as a share of twice the parcel's depth, so a column deeper than `2D` (each one where `D < h₁`) held
the water of `2D` alone, far under an optical depth of one — the lifted cells cut away, their edge the capped share's straight
iso-line between cells. Cured: the water by the column's own height over its base (`form_rise`), the detail's fraction by its own
depth `h`. (2) THE CLIMATE'S PARCEL: the fraction was the MEAN parcel's, which starts just saturated at the condensation level and
— probed on the warm sea cells of the tests — mixes dry within its first 25 m step (ε = η/(τ·w) ≈ 6·10⁻³ m⁻¹ against the
environment's drier air) and keeps nothing: f 0.000 on five sea cells of six, 0.033 on the sixth. The clouds are the cover's
parcels (B162's tail), not the mean one: the tail's mean excess `λ·σ_q` (`tail_mean`, `λ = φ(a)/C`) gives f 0.37 / 0.35 / 0.22 /
0.29 on the same cells — Brenguier et al.'s 0.2–0.6 for cumulus — and 0.01 where the buoyancy flux nearly vanishes (no thermals
to stand a cumulus: OWED, the clouds there are not the parcel law's). (3) Beside them: a parcel saturated at the ground (its
condensation level nought) took Deardorff's `(g/T·F·z)^(1/3)` at `z = 0` to not-a-number and never ended its rise (45.7 km, the
tops' spread too); now nought there, and no rise passes the tropopause (`TROPOPAUSE_PA`, Robinson & Catling's 0.1 bar). The
record's version 14 (the bytes' layout unchanged; a version-13 record recomputes through the wind job).

**The cures' pictures and a third defect (rb109, rb110; 2026-12-21).** With the record (version 14) the fraction's median rose
0.25 → 0.41 and the texels under a hundredth 34 → 19 %; the land at the 1 600 km stand 0.03–0.1 (it was under 0.01), the far
sea still under 0.01 (the weak-flux cells, OWED). From 1 600 km the near field alone (view 9) and the far field alone (view 15)
draw the same clouds on the same places, and the straight-edged deck is gone; neither draws the default's clouds over the far
sea (its f under 0.01: `h₁` past the column, the far field's `f^(2/3)` ≈ 0.05). A CAPTURE FAULT, not the cure: the session's
first run flew while the server recomputed the record (~337 s) and its client never took one — the veil it drew over the land is
the clouds with no record (MEASURED: no fraction line in its log; `client-v22-rb108`, built for version 13, refuses version 14
alike). The session script now prints `RECORD <run> yes|NO` from each client's log. (3) THE WATER THROUGH THE DETAIL: the
form put its water share `f^(2/3)` into the shape's density, so takram's detail remap (`2d` against its erosion `m/2`) doubled a
thin cloud's share where the detail was low and erased it where high, and left a whole one (`d = 1`) untouched — the flat decks.
Cured (rb110): the share scales the extinction after the shape; the column test and the top are one threshold on the deviate,
`a + max(0, x − h₁)/σ_h` (`x` the sample's height over its base, or its depth under a capped top); the detail is the deviate's
own: the eddies finer than the thermals' two octaves (from `z_i/4` down, `TURBULENCE_PER_DEPTH`) as a band of the same spectrum
(`H = 1/3`, its share taken from `ξ`'s), resolved by the sample's footprint as the shape is, its unseen part the threshold's
spread (`Φ((g − t)/s)`, the cover kept); a capped column's water its mean thickness where cloud (the inverse Mills ratio).

**A straight edge from 1 600 km — THE GROUND'S OWN, NO SHADOW (view 10, 2026-12-21; its cause found 2026-12-22).** With the clouds
removed and their shadows kept, the ground from the 1 600 km stand changes its tone at a straight line through the land, in the
default (`hov1600shadef`) as under the form (`hov1600tau13`). This note first read it as cloud shadows that end in a line. It is the
8 km world's BELT TRIANGLE AT A PLATE JUNCTION (rulings B261, B264; the far design §10): the line runs from the junction of the home
planet's plates 1, 5 and 8 some 500 km into plate 5 (51–52° W, 32–37° S), where the nearest of that plate's edges changes. MEASURED
with the game's own bent edges (`PlateEdges::shaped`): at nine latitudes from 32.5° to 36.5° S the change lies 2–12 km from the drawn
line, 145 to 587 km from the edges. East of it the nearest edge is the one with plate 8, and its belt raised the land: some 350 m over
the sea at the line, 600 m sixty kilometres on, cut by rivers (a node stands 50–116 m from its neighbour). West of it the nearest is
the edge with plate 1, whose belt ends some 300 km from it: a smooth plain at 240–270 m (10 m from node to node). So the relief itself
begins at a straight line, the soil and the plants with it, and the round teeth of the edge are the
8 km nodes. With the cured light the clouds' shadows stand on both sides of it, soft and irregular. It is not a tile's border either
(the finished tiles and the tiles without far words drawn over the same pictures end far from it). Its cure is the junctions' belt law
with a world move (REGISTERED, D-TERRAIN-22); nothing in the clouds is to change.

**B421's census (`examples/layer_census.rs`, the stored world, the chain's 217 s; 2026-12-21).** Of the home planet's cloudy
cell-seasons (cover over 0.05, by area): capped 30.1 %, lifted with parcels keeping under 1 % of their water 15.0 %. Those dry
ones: sea 87.7 %, latitudes 24–50° 43.6 % and 50–70° 31.0 %; a STABLE SURFACE (buoyancy flux ≤ 0) 45.7 %, stable AND SINKING
40.3 % (the warm air over a colder sea: Wood's advection stratus — Lilly 1968's capped layer driven by its top's longwave
cooling, which today's capped regime `z_i = 0.2F/Q_r` leaves out); rising 42.7 %; a positive flux over 1 mK·m/s only at covers
0.3–0.7 and under (the climate's cover never passes 0.7 there): thermals too weak to stand a cumulus under the season's rain.
THE CONDENSATION BALANCE ON THE CLIMATE'S MEAN ASCENT REFUTED: for the rising ones the season's rain over the most the mean
convergence through the mixed layer can condense, `P/(M·q)`, has a median of 17 (quartiles 6.8 / 31), a finite top in 4.6 % —
their rain is the passing systems' (the research note `layer_clouds_sources.md` §2.1: the season averages the fronts away).
The 60 km deck (view 13, the star 84.7° up): τ along the beam ≥ 50 nearly everywhere — about the vertical's, against Earth's
stratocumulus 5–20 (Wood) and nimbostratus over 23: the flat white look is that depth's. THE CAPPED DECKS TOO DEEP: the census's depth
quartiles (by area, cloudy cell-seasons) — capped 200 / 645 / 2 044 m (`z_i − z_LCL`, `z_i = 0.2·F/Q_r` growing with the surface's
flux under sinking air), the lifted clouds that keep water 250 / 400 / 600 m — against Earth's stratocumulus 200–400 m; a layer
that deep decouples (Bretherton & Wyant 1997): stage 1 of B422 settles the capped depth with the top's cooling.

**B422 stage 1's research (`capped_layer_top_cooling_sources.md`, 2026-12-21).** Lilly's capped layer is driven by its cloud
top: its steady state is the layer's own heat balance — entrainment warming plus surface heating against the top's longwave
loss, `w_e·Δθ_vl = ΔF_R/(ρc_p) − F⁺` — and its mass balance the subsidence, `w_e = D·z_i` (Bretherton & Wyant 1997 and
Bretherton's lecture notes, READ; Lilly 1968 itself paywalled, restated there); no positive surface flux is needed, so the stable,
sinking warm-advection cells stand a deck. ITS EARTH CHECK FAILS ON ONE INPUT THE CELL LACKS — the inversion's strength: the
cell's free troposphere is its own surface air continued at the body's lapse, a jump `γ·z_i` of ~3 K at 1 km against Earth's
measured 10–20 K, so Earth's decks come out 2–3 km deep (with a DYCOMS-like +6 K, 1.2 km; Earth's Sc tops 1.1–1.2 km, thickness
median 320 m). Today's capped law gives Earth no subtropical deck at all (`z_i` 280 m under the 434 m condensation level). Owed
with it: the deck's absorbed sunlight, the decoupled deck's raised base.

**B423's research (`free_troposphere_sources.md`, 2026-12-21).** The free troposphere's temperature by quasi-equilibrium: the
rain-weighted mean surface moist static energy of the band's cells `h_b` (Fueglistaler et al. 2015's weighting; Sobel, Held &
Bretherton 2002), its moist adiabat `c_p T + g z + L q* = h_b` (dry below the convecting air's condensation level), carried flat
by the weak temperature gradient (Sobel & Bretherton 2000) — strictly inside the equatorial deformation radius (11–19° on
Earth), carried to the climate's Hadley edge as a MARKED approximation (Polvani & Sobel 2002; the whole tropics on one moist
adiabat). EARTH CHECK: the jump at 1 km over a 290 K sea 14–15 K (measured 10–20 K; DYCOMS-II 10.7–13.8 K against 10 K) against
today's 3 K; 1–4 K over at the cell's poleward edge. BEYOND THE BAND NO PUBLISHED LAW gives the temperature at a point (Juckes 2000
rests on an Earth length; bulk models prescribe reanalysis) — and 88 % of the census's dry-parcel cells lie poleward of 24°.

**The free troposphere built (`cloud_heights::FreeAir`, `free_airs`; `wind::cells_edge_rad` the one cells' edge; 2026-12-21).**
Its test reads the research's Earth check (convecting air 300 K, RH 0.8: θ_ft(1 km) ~302 K; over a 290 K sea's air an inversion
in the measured 10–20 K). ON THE HOME PLANET (the census): the cells' edge 52.2°, the join 4 944 km (a slow rotator: a wide band);
the convecting air rain-weighted 285–291 K by season (the inner 20° alone 286–289 K — not the mid-latitudes' rain), while each
season's warmest rows reach 297–304 K far from the equator (the 55° tilt) and stay dry; so the inversion at 1 km over the capped
cells reads −0.6 / 2.1 / 4.1 K (quartiles), over the stable sinking dry cells 0.4 / 3.9 / 7.3 K, against the cell's own air's
3.2 K — THE LAW GIVES THIS PLANET WEAK INVERSIONS except over seas colder than its convecting air (no lid at all over the warm
sinking ones): a lawful difference from Earth, to be judged by the pictures.

**The top-driven deck built (B425; `cloud_heights::top_driven_deck`, `deck_sunlight`, `star_band_shares`; record version 15;
2026-12-21).** Its tests on Earth-like cells: a 290 K sea under sinking air, a dry free troposphere (saturation 0.3) and 300 K
convecting air holds a coupled deck, tops 600–650 m, 160–210 m thick (Earth's Sc 200–500 m); a stable warm-advection surface its
deck (153 m); a sea warmer than the convecting air, a moist free troposphere (saturation ≥ 0.4, its longwave returned) or air
that rises, none; by night the top's unopposed cooling deepens it to 1.36 km and BW97's test (a₂ 60) decouples it. The Sun's band
shares 0.478 / 0.329 / 0.164 / 0.030 (the research's); an 80 g/m² deck takes 6.3 % of the light at the top. THE HOME PLANET'S
CENSUS: capped decks 30.1 → 1.2 % of the cloudy cell-seasons (those few 25 m thin), the dry-parcel lifted share 15.0 → 15.7 %,
the stable sinking dry cells still without a deck — its free troposphere stands inversions of ~2–4 K at 1 km over moist air,
under which Lilly's balance holds no deck (Earth's decks need 10–20 K and a dry free troposphere; Wood & Bretherton's low cover
falls with the inversion's strength): by its own laws this planet holds few stratocumulus decks. The pairs judge it.

**Capture notes.** The form's frames run ~100 ms against today's ~42 ms, with 300–550 ms network-step stalls; the record plan's
"still" wait read a stalled eye as still and recorded at 3 188 km instead of 60 km (`deck60form2`; once before at 3 136 km) — the
bench's plans now wait for the altitude first. The clouds follow the planet's own season (read off the drawn sky): between the
two days' sessions the season moved and the 1 600 km region turned nearly clear — the bench holds the season now
(`VD_CLOUDS_SEASON=-83.27`, today's 60 km pair's). The straight-edged band seen from 1 600 km on the land is the terrain's, in every
run (the belt triangle, above).

**A record recomputed after the gateway cached its realm never reached a client (MEASURED 2026-12-21, session 185; CURED
2026-12-22, the last section).**
Session 185's three runs (the top-driven deck, record version 15) all read RECORD NO — no client took the climate record, though the
store held it (5 038 220 bytes, version 15, read back by this build: `examples/record_probe.rs`). The cause is the gateway's realm
cache (`connection-plane/src/gateway/artifact.rs`, `cache_artifact_part`): the wake login asks for the home planet's artifact at
boot, before the planet's shard has recomputed the record, so the cached head announces no wind parts; when the record lands the
shard's head comes again with the SAME world digest, which the cache reads as a re-answer ("nothing restarts"), and every wind part
then counts as a stray (`parts != cache.wind_parts`). The cache lives while any picture names the realm (the keep-alive login holds
it), so no client of that gateway gets the record until the realm is forgotten. Sessions 182–184 were unaffected (the record was
stored before the boot, or landed before the first ask). In the game this bit wherever a record is computed after a realm is
first drawn (a record version change; a world move's first record).

**B422 stage 2 researched (`synoptic_layer_sources.md`, 2026-12-21) — the owner's ruling owed.** No published law gives the
raining air's ascent with a stated coefficient. The note's first option (ITS OWN ASSUMPTION, marked): the raining air crosses its
column in one Eady e-folding time, `w_r = σ_E·(top − base)`, `σ_E = 0.31·g|∂T/∂y|/(T·N)` (Lindzen & Farrell 1980 through
Biddiscombe et al. 2026; f cancels by the thermal wind) — 4.9 cm/s in Earth's winter storm track against the warm conveyor belts'
≥ ~4.7 cm/s; the QG scale `U²/(N·L_d)` agrees within 1.5 on Earth but parts from it where the Richardson number differs (a bench
chooses). The RAINING SHARE from the cell's own rain, `σ = P/(ε·ρ̄·w_r·Δq)` (ε = 1, Field & Wood), 0.08–0.21 on Earth against the
belts' 5–7 % of the time (no use of the season's mean divergence — the stage-1 census's 17× shortfall gone); "no answer" where
σ passes the moist ascent share `r^½/(1 + r^½)` or the gradient vanishes. THE RAIN-OUT LENGTH IS THE RAIN'S ACCRETION (warm-rain
autoconversion takes days): `τ_acc = 2ρ_w·D_eff/(3·E·P_loc)` (DERIVED from the collection kernel), and with the condensation
balance `w_r` cancels — `λ = 2ρ_w·D_eff/(3·E·ε·ρ_a·Δq)`, 95–200 m against Korolev's 117 m, a water plateau 0.19–0.4 g/m³ (his
0.14 mean, 0.32 maxima) nearly independent of depth, as he measured; `D_eff` (Marshall–Palmer) and `E` Earth fits to mark. The
top: the inflow air's moist adiabat to its neutral level (which air is lifted a stated choice). Korolev's LIQUID depths
(470/660 m) need the ice crystals' number — no law for any body: a marked gap. Field & Wood 2007's corrigendum raises their rain
~40 % (c 0.016 → 0.023). Needs `|∂T/∂y|` from the climate's own cells (the shard; nothing crosses).

**Where the clouds' work stood at the transfer (2026-12-21; today's state is at this note's end).** Built and committed with this note: the thickness law's bench
(`VD_CLOUDS_FORM=1`), the free troposphere (B423/B424), the top-driven deck (B425, record version 15 — its deck law reaches the
default clouds' column; NOT yet judged). NEXT: (1) the stage-1 pairs — session 186 (`deck60form10`, `hov1600form11`,
`deckgroundupform8`, client rb112, `VD_CLOUDS_FORM=1`, season held at −83.27, `VD_CLOUDS_SECONDS=1035.6`) beside today's default
(`deck60def3`, `hov1600def3`, `deckgroundupdef`) and rb111 (`deck60form8`, `hov1600form9`, `deckgroundupform6`), each run's RECORD
line checked; to the owner with the census (decks 30.1 → 1.2 %); (2) the owner's ruling on stage 2's options above, then its
bench and pairs, ONE record version for both stages (B422); (3) owed: the gateway's late record (above), the decoupled deck's
raised base, the vapour above filtered per band (Lacis–Hansen an interim), the rung 8/9 wave (B419).

**Stage 1's pairs captured (session 186, 2026-12-21; every run RECORD yes; the sheets `clouds157/deck60_stage1.jpg`,
`hov1600_stage1.jpg`, `ground_stage1.jpg` in the session's scratch, default | rb111 | rb112).** 60 km: rb112's overcast holds the
form's veined cells (rb111 a nearly featureless sheet) — BUT A STRAIGHT EDGE WITH A CORNER crosses it between the veined cells
and a smoother deck (B233 BROKEN; this note's first guess, the climate cell's regime switching at the cell's edge, was WRONG: the carrier is the
cells' noise, measured and cured 2026-12-22, the last section). 1 600 km: rb112's clouds thinner and more
transparent than rb111's (the upper-left field nearly gone, the lower-right deck softer). Ground, looking up: rb112 an even, lighter
overcast with a darker patch; rb111's undulating deck and its dark specks gone. Not yet shown to the owner.

## 2026-12-22: why two machines drew different clouds, and what else the search found

The open item of the transfer: the same client at the same 60 km stand, the season and the clouds' clock held, drew a closed deck on
the MacBook (0.4 % clear sea) and a deck full of dark blue gaps on the new machine (42 %).

**The clouds' shadows went out for minutes at a time — CURED.** Both machines draw the same clouds. Each picture showed one of two
states that follow each other on every machine, and the moment of the shot chose the state. The clouds' Beer shadow map holds the
sun it was marched for until the star has moved by the map's own tolerance (an eighth of its nearest texel over 2 200 m of cloud, so
it grows with the eye's height). Every reader of the map — the ground, the sea, the clouds' own light — refused the whole map once
the frame's light stood 0.256° (`acos 0.99999`) from that held sun. The star, 54.5° south, moves 2.88° of arc an hour
in the planet's sky (the planet turns 4.99° an hour), so 318 s after
each march every cloud shadow went out, and it stayed out until the map let its old sun go: from 58 km for 2.2 of every 7.6
minutes, from 1 600 km (a tolerance of some 11°) almost always. Under some 40 km the map marches again before its readers refuse it,
and nothing shows. Without the map the clouds' two-stream light (B151) reads a slab of nought, so the thin cloud between the cells
turned dark blue and read as open sea. THE CLOSED DECK IS THE PICTURE THE LAW GIVES. THE CURE: the map's statement names the light as
it stands this frame (`CloudShadow::light`), and each reader knows the map's light by it; and the map holds its sun no further than
the star's own disc reaches (`shadow_sun_tolerance`: the smaller of the texel's rule and half the disc), so a held sun moves no
shadow's edge out of its own penumbra at any height. Beside it: the shadow's front at a first sample that passes no light was 0/0,
and a cascade counted as marched before its pass had run (the client's first seconds). MEASURED (one login at 58 km under the
thickness law, a picture each 10 s, the old state drawn by a bench word that has gone since, `bench_series.py w60f`): with the old light the clouds cover 97.4 % of the picture for the first 325 s after the map's march,
fall to 50.4 % from one picture to the next, stand at 48 % for two minutes and are back at 97.4 % when the map marches anew (456 s);
with the cure 97.4 % in all 47 pictures of the next 470 s.

**The deck's straight edge with a corner at 60 km — CURED (B233).** The clouds' cells are read from one noise at the two powers of
two round the cells' own width, and the two reads are blended (`cell_deviate`, `parcel_field`). An offset keeps the two reads
independent, but it was given to the COARSER READ, not to the SCALE. Where the width passed a power of two (the mixed layer 711 m
or 1 422 m deep) one and the same scale changed from coarser to finer, lost its offset and jumped to another place of the noise. The
field broke along that depth's line, and between two climate cells of the record that line is nearly straight, with a corner where
it meets the next cell. The cure: each scale has its own place (`CELL_OFFSET · k`, `PARCEL_OFFSET · k`), so a scale stays where it is on both
sides of the line. The default law reads its parcels by the same rule, so its clouds stand at other places than before.

**The season held through a gap in the picture.** The client reads the season off the drawn sky (B155). A frame without the star's
row read none, the clouds fell back to the year's mean cover, and the whole field was drawn again, then again when the row came
back: 2 to 11 times in one descent on a loaded machine. The reader now holds its last season while the orbit, at the rate it
measured, cannot have carried the season one of the record's steps (some two hours on the home planet), and starts anew for another
body's sky (`season::SeasonReader`). Why the star's row leaves the picture at all: D-FEED-1.

**A climate record computed after a planet was first drawn — CURED (session 185's fault above).** Three programs each took the second
statement for a repeat: the planet's server answered a gateway that asked again with nothing new; the gateway took the record's parts
for strays; the client had no way to build its ground, its season and its forests again. No new data crosses and no wire arm changes.
Each source the server builds has its own number (`TileSource::revision`), and a gateway that was answered from an earlier one is
answered again. The gateway takes the newer statement whole beside the one it serves and sends each session the groups that changed;
a pass in flight ends on its own statement. The client puts the group in place of the one it holds and builds each standing piece,
tree and season step again (`ArtifactStamp`). MEASURED in the game (the record dropped from the store, then computed again in 9.5
minutes on three cores): the login that stood on bare ground under a clear sky had its forest, its clouds and its snow five minutes
after the record landed.

**The planet's server solved tiles before it knew its climate — CURED.** While the record was computed again the server also solved the
fine tiles its clients asked for: a tile's rivers carry the seasons' runoff (B339, B341) and its plants read the warmth and the
rain, but the solver had taken the climate at its start, when there was none, and kept that for its whole life. So those tiles had no
rivers' laws and no plants' record, and they were stored for good under a correct tile's key (53 in the first eight minutes of one
start). Now the solver takes the climate through one door (`fine_source::FineClimate`), no tile is solved before the climate lands,
and the same landing arms the air's wind and the live weather. MEASURED: the climate landed after 209 s (eight cores), the first tile
51 s later, none before. THE TRANSFERRED WORLD IS CLEAN: 0 of its 5 447 raw tiles at 128 m and 2 539 at 16 m were solved without the
laws (`examples/raw_forms.rs`).

**Today's near clouds could cover no more than a third of the sky — THE SWITCH'S CAUSE, CURED.** Items 2 and 6 of this note were
wrong, and rulings B417–B425 were started on them. The march turned the cover the climate asks for into takram's coverage in two steps
(C5, 2026-10-28): the visible cover into the share of the ground that lies under some weather (measured), then that share into a
coverage by the weather texture's own distribution at the march's level, `c = (1 − f)(1 − q)` with takram's filter width f = 0.6. The
second step ends at c = 0.40, where every texel holds some weather. But the shape and the detail noise then erode most of it: at c = 0.40
only 0.37 of the columns over the sea and 0.42 over land reach an optical depth of one. More cover needs more coverage (0.53 of the sea's
columns show at 0.44, 0.77 at 0.51, 0.97 at 0.57: the game's own logged table, item 2), and the march could never ask for it. A model of
the whole chain on the CPU (its table equal to the game's logged one within 0.002 over the sea) gives:

| the climate's cover | 0.05 | 0.10 | 0.20 | 0.30 | 0.40 | 0.50 | 0.60 | 0.70 | 0.80–1.00 |
|---|---|---|---|---|---|---|---|---|---|
| drawn over the sea | 0.05 | 0.08 | 0.16 | 0.22 | 0.27 | 0.32 | 0.36 | 0.37 | 0.37 |
| drawn over land | 0.05 | 0.08 | 0.16 | 0.23 | 0.29 | 0.33 | 0.38 | 0.41 | 0.42 |

The far field draws the cover whole. So over every overcast region a closed deck from orbit became a field of separate clouds with
dark gaps nearer by: the switch of ruling B416, and the near / far 0.5–0.6 of items 4–5. THE CURE: the coverage is read straight
from what the columns show. The table is measured on whole columns at each level of the weather texture the near march reads (six),
over the sea's and over land's droplets, and holds for each cover the coverage that draws exactly it (`clouds_cover.wesl`'s
`cover_visible`, `drawn_coverage`; `clouds_media.wesl`'s `drawn_at`); the high layer, which nothing erodes, keeps its table of the
weather's distribution. In the model the drawn cover is the asked one within 0.01 at every level and between two levels; while the
drift's second draw turns in (B153) it swings by up to 0.05 (registered). MEASURED in the game: at the 58 km stand the climate asks
for 0.95 of the view (view 24, the exposure held). A cloud's light stands over the ground (by more than 35 grey levels) in 0.54 of
the points today and in 0.95 with the cure; where the climate asks for more than 0.97 in 0.56 and in 1.00. Near ÷ far over one and
the same places, where the cover is at least 0.44, 0.13–0.44 and 0.02–0.13, today → with this section's four cures: from 1 100 km
0.56 / 0.65 / 0.73 → 1.14 / 1.37 / 1.45, from 1 600 km 0.49 / 0.46 / 0.42 → 1.12 / 1.31 / 1.37; the two fields' difference over the
decks falls from 22.8 and 24.9 grey levels (rms) to 7.9 and 6.6. THE SMALL REST IS THE FAR FIELD'S: it draws a place as one column of Cahalan's effective
thickness `χ` (item 5, kept by B417), and under a high star that column gives less light than the columns it stands for. The model
of both fields (the star at 68°) gives near ÷ far of 1.41, 1.34, 1.23, 1.10 and 0.99 at covers of 0.31, 0.51, 0.77, 0.96 and 1;
under a star at 22° or lower 1.00–1.12. An effective thickness measured on the columns' own light, at two heights of the star, would
bring the two fields together at every star; it amends B417, so it waits for the owner's word (`DEFERRED.md`, THE CLOUDS).

**The near clouds were lit as if every column held the mean one's water — CURED.** Near the eye a sample's diffuse light (B151)
reads the slab of cloud it stands in: the shadow map's column toward the star, and never less than the MEAN column at the place's
cover, because a coarse texel of the map can miss a cloud that the eye sees. That floor also stood under each thin column of a fine
texel, so a wisp was lit like the heart of a cloud. A model of the default law's own columns under the two-stream law (the star 22°
high, coverage 0.57, the cover 0.96): the columns' own light has a mean of 0.449 and a spread of 0.199; the old rule gave 0.562 and
0.103, a quarter too bright at half the contrast; the far field's one column gives 0.451. THE CURE: a near sample's slab is what the
map's OWN CLOUDS hold over it toward the star (the map's fourth channel, the texel's clouds' column; its first form read the texel's
MEAN LIGHT as a depth, which a clear share `w` of the texel caps at `−ln w`, so a bigger texel lit the same deck darker and each
step of the map's squares was a step in the picture) and what the sample's own column holds under it (`media_own_below`: in an
adiabatic column the extinction grows with the two-thirds power of the height, so the depth under a sample is three fifths of its
extinction times its height over the base). Where the map's texel is too coarse for a column (`shadow_map_coarse`, by the texel's
share of the cloud's height along the ray) the depth the ray has already crossed stands over the sample, and the slab is never less
than the FAR FIELD'S OWN effective column (`far_column · χ`): the near deck then meets the far one by one and the same number.
MEASURED in the game: the two lights over the same clouds at 58 km (the star 68° high, the exposure held): the deck's mean level
177.1 → 176.0, its scatter 5.4 → 8.3, and the thin places between the cells are dark now where they were white (the picture's fifth
percentile 141 → 112).

**The detail noise was a switch by the reader's level — CURED (the last steps of the descent).** The film of the first two cures
still held steps at the heights where the shadow map's squares grow by a quarter octave: at 623 km one tile of the picture jumped by
10.3 of 255 levels (the whole picture by 3.2), at 371, 440 and 524 km by 3–5. THE CAUSE: takram's detail noise, which cuts the
clouds' tops and sides, was read below one level of the weather texture and dropped WHOLE above it. So a texel past that level held
the uncut clouds, and the same deck gave 27 % less light through the map one square and the next (a model of the chain at the cover
0.96, texels of 1 218 and 1 448 m); between 1 130 and 2 260 km neighbouring rays read one cloud or the other, a grain. THE CURE:
where the detail is not read, its EXPECTED VALUE stands in its place, with the spread that the level's filter has taken out of it
(`detail_unseen_at`, `detailed`; the spread measured on the noise itself at each level, 4 096 samples, the cover table's second
row), on the march, in the shadow map and in the cover's table alike. The model's step falls to 2–4 %. MEASURED in the game: the
descent from 2 296 to 75 km filmed again (1 047 frames): no tile of the picture (6 × 4 over its lower three quarters) jumps by more
than 1.6 of 255 levels against the frames round it, at 623 km by 0.4. Today's clouds on the same descent show no step either: there
the deck breaks up slowly, grain under some 1 500 km and separate clouds under some 700.

**The shadow map gave each deep cloud two to three times its water — CURED (found last, on the pictures of the first three cures).**
With the cover, the light and the detail cured, the near deck stood 1.35 × over the far one from 1 100 km, where the model of both fields
gave 1.0–1.1; also places that were closed in both. THE CAUSE is takram's own: each line of the shadow map stopped where a
ten-thousandth of the beam was left (an optical depth of 9.2) and guessed the rest as `min(2 · step · e^(1 − samples), step / 2)` — the
step's METRES taken for an optical depth. On the clouds' own columns (the CPU model, the star high, steps of 170 m) a deck 16 deep reads
42, under a low star one 41 deep reads 122, and another amount at each step length, so it changes with the eye's height. The clouds' own
light and the ground's under them read this column: the clouds stood up to 1.41 × too bright, the ground under a closed deck got 0.58–0.96
of its light. A second fault stood behind it: where a texel holds several clouds the ground's diffuse light was read from the slab as deep
as the texel's mean BEAM, which passes up to 1.36 × the truth. THE CURE: a line runs through its whole cloud and ends once it is under
every cloud (`under_every_cloud`: it falls faster than the lowest bases may, `CloudShadow::reach_slope`, whose rule now holds the bases
beside the tops, `reach_slopes`); a footprint wholly under cloud keeps its own depth (`footprint_optical_depth` held it at 13.8); and
the ground takes the beam by the texel's mean light and the diffuse light by the clouds' share and their own column
(`cloud_shadow_ground_light`). The model, against each column's own light at texels of 100 m to 3 km, both star heights:

| | the clouds' light ÷ the truth | the ground's light ÷ the truth |
|---|---|---|
| a closed deck, before → now | 1.10–1.39 → 1.00–1.01 | 0.58–1.20 → 0.99–1.00 |
| cover 0.95, before → now | 1.12–1.41 → 0.97–1.00 | 0.75–1.22 → 1.00–1.02 |
| cover 0.51–0.77, before → now | 0.99–1.39 → 0.85–0.99 | 0.85–1.23 → 1.00–1.03 |

A line takes 2.7–4.2 samples of cloud where it took 2.3–2.8 under a high star, 3.9–6.8 where it took 1.9–2.4 under a low one. The test `the_shadow_march_steps_over_no_cloud`
holds the new end: no sample past it stands over a base. MEASURED in the
game: near ÷ far over the decks from 1 100 km 1.35 → 1.14 (1.10 where the climate's cover is whole, 1.17–1.21 a little under it), the two
fields' difference 19.1 → 7.9 grey levels: what is left is the far field's `χ`, as above.

**The four cures and the thickness law, seen (`client-v22-whole`; the season and the clouds' clock held as in every pair).** Seen
from seven stands, the three looks of a stand after one another in one session with the same places, season and clouds' clock
(`client-v22-lit` today, `client-v22-whole` cured, the same client under `VD_CLOUDS_FORM=1` the thickness law), every picture after
the eye's adaptation had settled. FROM THE GROUND: today broken clouds with blue between them; cured a closed grey sky of lighter
and darker sheets over one another, snow falling; the thickness law a smooth grey sky with soft hollows. 700 m OVER A MOUNTAIN STAND
(−33.8°, −51.15°): today broken grey clouds with sunny spots on the forest hills; cured a closed layered grey sky, darker hills,
snow falling and the snow range behind clear; the thickness law an even, smooth grey sky over paler hills. FROM 12 km OVER THE DECK:
today separate clouds over a dark sea, and rain falls where no cloud is drawn; cured a closed sea of white cloud with shaded tops
and small dark holes, to the curved horizon; the thickness law soft rolling cells with smeared streaks and no fine detail. FROM 12
km AT THE DECK'S EDGE (−32.93°, −50.53°): cured the deck breaks up into separate clouds toward the clear sea — the cure closes only
the sky that the climate closes; the thickness law's edge carries thin spikes and a round hole. FROM 58 km: today separate clouds
over dark sea; cured a closed deck with a faint darker speckle, broken into clouds at its clear corner; the thickness law soft cells
with blue-grey gaps, the most cell-like. FROM 1 100 km: today the deck breaks into a speckle of small clouds; cured one closed deck;
the thickness law a greyer deck and almost no clouds over the open sea (stage 2). FROM 1 600 km: today and cured nearly alike; the
thickness law's open sea empty. THE COST (58 km): today 28.6, cured 29.3 (the card's own time for one frame 22.7 and 22.9 ms: the
same), read minutes apart with 6–8 % of the card used by other programs; the thickness law 44.8–45.7 in an earlier session whose
today needed 25.5–26.6 ms a frame. THE DESCENT FILMED with the four cures (899 frames from 2 297 to 75 km, the season and the
clouds' clock held): no part of the picture (6 × 4 over its lower three quarters) jumps by more than 1.6 of 255 levels against the
frames round it, and the closed deck stays closed all the way; today's deck on the same descent gets grains under some 1 500 km and
is separate clouds under some 700.

**The eye's meter does not see the clouds (FOUND, not cured; since B334, 2026-12-01).** The meter's pass runs before the points and the
clouds are composited after them (`eye_adaptation.rs`, `clouds.rs`), so the eye adapts to what lies UNDER the clouds. The study meant it to
see them (`2026-12-01/eye_adaptation_sources.md` §5) and ruling B334 says "the whole view". MEASURED at the 58 km stand: over the closed
deck the meter reads 1 955 cd/m², the sea in the deck's own shadow, while the drawn deck stands at some 22 700; over today's broken
clouds it reads 2 691. So more cloud makes the picture BRIGHTER (+0.65 → +1.11 stops), and a deck from above stands in the tone curve's
shoulder, flatter than its light is. By the letter of the law a view full of cloud would be drawn at 0.138 of the white, a middle grey,
as a view full of snow is today; so the cure waits for a published law of a bright scene's key (Reinhard 2003, Krawczyk 2005: to be read
at source) and for the owner's word. ★ AND A RULE FOR EVERY PAIR: the eye's slow loop takes 28 s (B370), so two pictures compare in
brightness only when both adaptations have settled (`VD_EYE_LOG=1`) or with `VD_EYE_ADAPT=0`. A first picture of the cured cover
looked like a grey sheet for this reason alone.

**A low sun's clouds cast no shadow — CURED.** The shadow map's march takes at most 50 steps of at most a kilometre down from the top of
the clouds' slab (takram's numbers, for his 1.45 km of clouds). Since the clouds stand on the law's floor (B161) the slab is as deep as
the country's relief and its clouds: 5.5 km at the 60 km stand, 7.0 km over the cap seen from 1 600 km (10.7 km under the thickness law).
Under a sun lower than some 4° (6–10° from orbit) fifty steps end above the low clouds. The map holds no cloud there, so toward evening
the clouds cast no shadow and their own two-stream light reads a slab of nought. THE CURE: over the highest top of the place the march
takes as many of its steps at once as surely pass over no cloud (`clear_steps`; `CloudShadow::reach_slope`, how fast the tops rise along
the ground, from the floor's own texels: `top_slopes`), and each sample under a top stands where it stood. The test
`the_shadow_march_steps_over_no_cloud` holds the rule over a 4 km mountain under suns from 60° to 3°. MEASURED (8 km over the sea, the
star 2.7–2.8° high, the old state drawn by a bench word that has gone since): the red light that shone through the clouds at the horizon
is gone; the picture changes by 1.5 grey levels on average and by over 8 in 2.3 % of its points (the clouds' own motion between two
frames: 0.03 %). In a second view from the same place, and at three other stands (9, 1 600 and 2 500 km up), the picture does not
change visibly: a small fault.

**The thickness law's clouds were lit as if they held all their water — CURED (the bench switch only).** Under `VD_CLOUDS_FORM=1` the
least column of a near sample's slab was the far field's table at the place's cover, and that table is measured at the WHOLE adiabatic
water, while the clouds keep the climate's share of it (B420: here a tenth at the median, a fifth of the extinction). So a thin column
and a thick one were lit alike, as slabs of some fifty optical depths, and the deck was a flat white sheet with worm-like lines — the
"flat look" this note asked about. The first bench's near / far of 1.00 was measured before the share came in; with it the near field was
1.79 × the far one over the decks from 1 600 km and 3.0 × where the cover is thin. THE CURE: the law states each column's thickness and
water, so the least column is the sample's own (`media_own_column` = (h/h₁)^(5/3), h₁ the thickness where a column becomes visible).
MEASURED: at 58 km the picture's mean falls 195.7 → 180.1 grey levels and its scatter rises 15.1 → 22.1 (the cells and their gaps are
shaded now); from 1 600 km near ÷ far falls 1.79 → 1.30 over the decks, and stays 2.5–2.7 where the cover is thin.

**The thickness law's far clouds were another law's clouds — CURED (the bench switch only).** The rest of that step was the FAR field's.
Three things in it belonged to the default law: its table of the light a mean column loses was measured on a column of all its adiabatic
water, 1 450 m deep and cut at the MEAN thickness (so no column's upper half), then scaled by the place's depth and water share; the thin
edges' darkening (takram's `1 − 0.8·e^(−150·extinction)`) was applied to the MEAN extinction of columns of many heights, so it darkened
whole layers; and the subgrid factor `χ` (Cahalan 1994) was read from the whole water. A model of both fields (covers 0.25–0.9, layers
500 and 1 000 m deep, water shares 0.03–1, the star at 62°, 20° and 8°) gives near ÷ far of 0.90–2.73, the median 1.28. THE CURE: far
away the clouds of a place are drawn as ONE COLUMN of the same law, as deep as the visible columns' geometric mean `e^⟨ln h⟩`
(Cahalan's own rule for a field of optical depths, `e^⟨ln τ⟩`, taken where the depth is the law's variable; `form_effective_depth`, 64
quantiles into the cover table's free channel), its water, its base and top and its edges by the near sample's own rules. And near the
eye a sample's diffuse light counts the cloud above it in its own column wherever the shadow map's texel is too coarse to hold that
column (`media_own_above`, `shadow_fold_at`). The model then gives 0.94–1.11 at every cover, depth, share and star, the median 1.00.
MEASURED in the game (near ÷ far where the cover is at least 0.44, 0.13–0.44 and 0.02–0.13): 0.96, 0.87 and 0.89 from 1 600 km; 1.06,
1.39 and 0.65 from 1 100 km.

**Stage 2 on the home planet (`examples/layer_census.rs`, `ascent_options`; it matters only if the thickness law becomes the
default).** The clouds without thermals of their own (B421) hold 14.7 % of the planet's cell-seasons, 85 % of them sea, and 97.5 % of
those have a layer to stand in. The first option (the raining air crosses its column in one Eady time) gives a median ascent of 1.1 cm/s
(quartiles 0.43 / 3.5; Earth's 4.9), a median Eady time of 9.5 days, a raining share of 0.17 (0.03 / 1.07), a rain-out length of 59 m
and a water path of 1.06 kg/m². Its share is a lawful answer in 58.9 % of these cells and under one in 72.6 %; the second option (the
moist quasi-geostrophic scale, whose coefficient no source gives) in 51.9 % and 63.0 %. Poleward of the cells' edge (52.2°), where the
first option should hold best, it answers in only 32.9 % (under one 52.5 %): the planet's 55° tilt evens its poles' and its middle
latitudes' air, the gradient is weak, one Eady time takes 17.6 days and the season's rain would need more raining air than there is. NO
ANSWER lies north of some 42–45° N and south of some 60° S.

**Where the clouds' work stands (2026-12-22).** Everything of this section is built and tested; no suite, gate or
coverage run (B74). The descent's film of the switch (B416) is made, before and after. ★ THE LOOK IS CHOSEN (ruling B426, the owner:
"today, cured"): today's clouds with the four cures, the default with no switch set. PARKED with the thickness law: the ruling on
stage 2's option and on what stands where it has no answer, its bench and one record version for both stages (B422), the decoupled
deck's raised base, the vapour above the deck per band (Lacis–Hansen an interim), and its frame cost (45 ms at the 58 km stand
against 27). OWED with the chosen look: the drift's second draw, which swings the drawn cover by up to 0.05 (B153); the far field's `χ`
measured on the columns' own light (above; it amends B417); the eye's meter (above).
