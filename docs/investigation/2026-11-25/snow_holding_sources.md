# The snow's holding law — sources (Step 3a, ruling B273; 2026-11-25)

Read-only research for the snow the ground holds by its slope (DEFERRED's interim: "snow's own holding angle (Bernhardt &
Schulz 2010) is stood in for by the soil's"). Today the drawing lays snow over the summer freezing line with the share
`1 − tan²θ / 1.25²` (the soil's critical gradient): nought from 51°. Marks: [S] read in the source, [2] second-hand, [A] an
inference or arithmetic.

**Finding.** No published law gives a snow-cover share from the slope alone. A lawful share is two published parts: a
HOLDING DEPTH by slope, then a COVER SHARE from that depth. The two published readings of SnowSlide's curve disagree about
tenfold at 60° — the owner's question.

## Where the home planet's snow lies

`planet_stand snow-share` on the moved world: the drawn snow line stands 2 343 m over the sea at the equator and 4 254 m at
the poles (the 55° tilt's warm summer poles, B148); 10 882 of 2 863 986 land nodes (0.38 %) stand over it, all within
|sin lat| < 0.6 — the high belts at low latitudes. The mountain look stands (the crags of 5 444 and 4 450 m) are where the law
shows.

## 1. SnowSlide (Bernhardt & Schulz 2010, GRL 37 L11502)

- §3 ¶5 [S]: "Based on manual calibration Sm was set to 25° here"; the holding depth "is high in flat regions and decreases
  exponentially with an increasing slope angle. The minimum value of S_hd was fixed to 5 cm snow water equivalent (SWE) and
  set constant from 75° on", calibrated against classified Landsat ETM+ data; the regression "may be unique for each
  location".
- NO EQUATION is printed; the curve is Fig. 2b ("snow depth [m]" against "slope angle [°]") [S]. Digitised [A]: 10° 36 m,
  20° 8, 30° 3.4, 40° 1.8, 50° 1.2, 60° 0.8, 70° 0.6, 80° 0.45, 90° 0.4 m.
- Published constants for it:
  - CHM `snow_slide.cpp`: `3178.4·θ^−1.998` m, θ in degrees, ≥ 10°, capped at 20 m, "defined for the vertical case" (× cos θ
    for the slope-normal depth); the CHM docs report the vertical reading agreed better with lidar (Kananaskis) and Sommer
    2015 [S]. https://raw.githubusercontent.com/Chrismarsh/CHM/develop/src/modules/snow_slide.cpp
  - The original `snowslide.f` (cited in a CHM comment): `45538·θ^−2.982` [S] — fits the figure poorly [A].
  - Kneib et al. 2025 (Nature Communications, PMC12657945): `SND_max = C·e^(−αS)`, "the original 0.12 and 120", their own
    α 0.14, C 145 from a qualitative assessment in the Mont Blanc massif; a 0.05 m floor; no minimum slope ("we did not see
    any difference") [S].
- The power form fits Fig. 2b within ~10 % from 20° to 90°; `120·e^(−0.12θ)` fits only 10° and 30° (0.09 m at 60° against
  0.8 m plotted) [A].
- Quéno et al. 2024 (TC 18, 3533): the holding capacity a slope-normal thickness, 25° only for triggering, capacity −30 %
  on cells an avalanche reaches [S].

## 2. Gruber 2007 (WRR 43, W06412) — MTD

Restated in Terleth et al. 2023 (J. Glaciol.), supplement S.5 eq. 8 [S]: `D_max = (1 − β/β_lim)·D_lim` for β < β_lim, 0
otherwise; Terleth's starting values cite Gruber for β_lim = 35°, D_lim = 0.05 m w.e. (a deposit per step, calibrated on
Storglaciären). Gruber's own values unread (the paper refused, HTTP 403); a snippet names β_lim = 50° "for illustration" [2].

## 3. Observed snow against slope

Sommer, Lehning & Mott 2015 (Front. Earth Sci. 3:73) [S], quoting: Blöschl & Kirnbauer 1992 "terrain steeper than 60° was
usually snow-free due to gravitational effects (avalanching) and wind"; Blöschl et al. 1991 critical angles 45–70°; Witmer
1984 50°; Winstral 2002 and Gruber, Schmid & Sardemann 2003 little or none over 50°; "the critical angle increases with
decreasing grid size". Their own lidar of a 50° face: "Snow was able to accumulate permanently at every slope angle";
"Areas steeper than 60° received 15% of the snowfall and contained 10% of the total amount of snow". Slab release [2]: the
median human-triggered starting zone 38° (Schweizer & Lütschg 2000); fracture lines 25–55° (McClung 2013).

## 4. The cover share from the depth

- Niu & Yang 2007 (JGR 112 D21101) eq. 4 [S]: `f = tanh(h / (2.5·z0g·(ρ/ρ_new)^m))`, z0g 0.01 m, ρ_new 100 kg/m³, m 1.6
  against AVHRR on 1° cells (1.0 in the model runs); no slope term.
- Helbig et al. 2015 (HESS 19, 1339) [S]: `f = tanh(1.30·HS/σ_HS)`, `σ_HS = HS^0.549 · μ^0.309 · exp(−(ξ/L)²)`, μ the terrain's
  mean squared slope (`2μ² = mean(tan²ζ)`), ξ its correlation length; fitted on areas 50 m to 3 km. Helbig et al. 2021 (TC
  15, 615): c 0.6589, d 0.5638 for L ≥ 200 m; the melt-out curve from the season's peak depth [S].

## 5. What each gives (the holding depth taken as the snow's depth; [A])

| Law | 30° | 45° | 60° | 75° |
|---|---|---|---|---|
| Today's drawing, `1 − tan²θ/1.25²` | 0.79 | 0.36 | 0 | 0 |
| SnowSlide power depth + Helbig 2015 | 0.995 | 0.945 | 0.82 | 0.63 |
| SnowSlide exponential depth + Helbig 2015 | 0.994 | 0.80 | 0.39 | 0.24 |
| Gruber's line, β_lim 60° | 0.50 | 0.25 | 0 | 0 |

**Recommended form [A].** (a) Perennial snow over the summer line: the depth is the holding depth (unlimited supply), the
share Helbig 2015 on the point's own slope (μ = tan θ/√2). (b) Seasonal snow: the depth the lesser of the climate's pack and
the holding depth, the share Helbig's with σ from the season's peak. The snow a steep cell sheds goes to its foot — a routing
on the tile, not a point law. Helbig is fitted for 50 m and more: right for the far rungs, outside its range at a 16 m cell.

**The owner's question.** The power reading matches the paper's figure and Sommer's snow at every slope (faces over 60°
mostly white); the exponential reading matches Blöschl & Kirnbauer's mostly bare faces over 60°.
