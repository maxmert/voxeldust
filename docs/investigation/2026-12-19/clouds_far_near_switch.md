# The clouds' far/near switch in the descent (2026-12-19/20, ruling B416: "Cloud switch")

The descent film (`film156`, `orbit156`) and the forced-near descent (`orbit155c9`, `VD_CLOUDS_DEBUG=9`): between ~1 600 and
900 km the far field's bright decks over the sea give way to the near field's broken cumulus — the cover the eye sees changes.

## Measured (hovers on the descent's own line, the clouds' clock held at 1 035.6 s, `client-v22-rb97`…`rb99`)

The pictures (scratch folder `clouds157/`): `hover_pairs.jpg` (2 500 / 1 600 / 1 100 km, the default against the near field
alone), `cover_view.jpg` (1 600 km: the picture, the cover in grey `VD_CLOUDS_DEBUG=4`, the near field alone; and 400 km),
`near_far_400.jpg`, `mip0_deck.jpg`. Brightness is the display's green level over a patch, its excess over clear sea.

1. **The cover is the parent field's two states.** At 1 600 km whole regions read 0.70–0.74 grey (white) or ~0 (black), sharp
   edged — overcast decks and clear sea at the climate's mean.
2. **The near field CAN draw any cover** (the visible cover read back, `VD_CLOUDS_VISIBLE_LOG=1`): its columns' visible share
   (τ ≥ 1 from above) at coverage 0.19 / 0.32 / 0.44 / 0.51 / 0.57 / 0.63 is 0.01 / 0.14 / 0.53 / 0.77 / 0.97 / 1.00 over the
   sea (land alike) — no erosion ceiling.
3. **Where its clouds are resolved and sparse the far field agrees** (400 km over land, `VD_CLOUDS_DEBUG=15` — the far field
   alone — against the default's near march): the patches' mean within one level (107.0 / 105.9, 107.1 / 107.0, 100.9 / 101.1).
4. **Over the decks the far field is 1.6–2 × brighter** (the excess over the sea, near / far): 0.60 and 0.57 at 1 100 km, 0.58 and
   0.50 at 1 600 km — the same at both heights, so not the near march's distance alone.
5. **Two causes measured, both small.** (a) The plane-parallel albedo bias: the near field's visible columns give Cahalan et al.
   1994's effective thickness `χ = e^⟨ln τ⟩/⟨τ⟩` = 0.69–0.76 (sea) / 0.64–0.75 (land) at visible covers 0.3–0.8, 0.86–0.99 at full
   coverage; built into the far field (the share table's second channel, `cover_chi`): near / far 0.58 → 0.61, 0.50 → 0.54.
   (b) The weather's level: the near march at the weather's finest level (`VD_CLOUDS_DEBUG=16`) 0.58 → 0.65, 0.50 → 0.70.
6. **The rest is the near field's FORM.** At every distance and level the near field draws a deck's cover as a field of separate
   cumulus cells with dark gaps between (`mip0_deck.jpg`); the far field draws the cover's mean as a closed bright deck — which
   is what an overcast region of the climate's cover is (a stratocumulus deck, Earth's from orbit). The near field has no
   stratiform form: the low sheets parked with the two-layer climate (rulings B149, B157, B159, B173) are this switch's carrier.

## What the cure needs (for the owner's ruling)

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
   0.70 (today's medium the same by its share table); past ~0.76 it runs over (0.81 at 0.76, 0.98 at 0.83) — the coverage
   table's coarseness at the weather's empty end, which the bench reads its distribution from (a weather histogram table owed).
2. **THE SWITCH CURED IN BRIGHTNESS**: near / far over the decks 1.00 and 0.95 at 1 600 km, 1.00 and 0.96 at 1 100 km (today
   0.58 and 0.50); a deck stays a deck from orbit through the hand-over, its edges sharpening as the near field takes over
   (`form_handover.jpg`, `form_1600.jpg`, `form_1600_deck.jpg`).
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

**A straight shadow edge from 1 600 km — today's default too (view 10, 2026-12-21).** With the clouds removed and their shadows
kept, the ground from the 1 600 km stand carries cloud shadows only right of a straight line through the land (and under a
straight top edge), in the default (`hov1600shadef`) exactly as under the form (`hov1600tau13`): NOT the form's, and NOT the
shadow map's reach (its last square reaches the horizon over the clouds' tops; neighbouring squares blend over a fifth of
their half width, and the edge is sharper than that band). Its cause is not yet measured (view 13, the map's depth on the ground,
draws nothing from this height); candidates: a cascade marched with less cloud than its finer neighbour (each texel's own
weather level and noise levels), a stale cascade, or a ground path that does not read the clouds' shadow. A B233 line —
REGISTERED, measured and cured as its own step.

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
(`VD_CLOUDS_SEASON=-83.27`, today's 60 km pair's). The straight-edged band seen from 1 600 km on the land is the terrain's: the
square of tiles solved round the descent's stand (B378's region first) against the unsolved ground beside it, in every run.

**A record recomputed after the gateway cached its realm never reaches a client (MEASURED 2026-12-21, session 185; REGISTERED).**
Session 185's three runs (the top-driven deck, record version 15) all read RECORD NO — no client took the climate record, though the
store held it (5 038 220 bytes, version 15, read back by this build: `examples/record_probe.rs`). The cause is the gateway's realm
cache (`connection-plane/src/gateway/artifact.rs`, `cache_artifact_part`): the wake login asks for the home planet's artifact at
boot, before the planet's shard has recomputed the record, so the cached head announces no wind parts; when the record lands the
shard's head comes again with the SAME world digest, which the cache reads as a re-answer ("nothing restarts"), and every wind part
then counts as a stray (`parts != cache.wind_parts`). The cache lives while any picture names the realm (the keep-alive login holds
it), so no client of that gateway gets the record until the realm is forgotten. Sessions 182–184 were unaffected (the record was
stored before the boot, or landed before the first ask). In the game this bites wherever a record is computed after a realm is
first drawn (a record version change; a world move's first record): the cure is a head whose announced parts differ from the
cached one's to replace the cache's wind (and re-serve it to the sessions holding the realm) — owed, not built. The bench's
work-round: a session started after the record is stored (session 186, the same three stands).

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

**Where the clouds' work stands (2026-12-21, the transfer).** Built and committed with this note: the thickness law's bench
(`VD_CLOUDS_FORM=1`), the free troposphere (B423/B424), the top-driven deck (B425, record version 15 — its deck law reaches the
default clouds' column; NOT yet judged). NEXT: (1) the stage-1 pairs — session 186 (`deck60form10`, `hov1600form11`,
`deckgroundupform8`, client rb112, `VD_CLOUDS_FORM=1`, season held at −83.27, `VD_CLOUDS_SECONDS=1035.6`) beside today's default
(`deck60def3`, `hov1600def3`, `deckgroundupdef`) and rb111 (`deck60form8`, `hov1600form9`, `deckgroundupform6`), each run's RECORD
line checked; to the owner with the census (decks 30.1 → 1.2 %); (2) the owner's ruling on stage 2's options above, then its
bench and pairs, ONE record version for both stages (B422); (3) owed: the gateway's late record (above), the decoupled deck's
raised base, the vapour above filtered per band (Lacis–Hansen an interim), the straight shadow edge from 1 600 km (B233), the
rung 8/9 wave (B419).
