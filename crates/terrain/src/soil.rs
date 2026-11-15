//! ★ THE SOIL'S STEADY SPLIT AT THE FINE LEVELS — ONE FUNCTION, BOTH HOSTS (rulings B226 (3) and B227; the ground-split
//! design `docs/investigation/2026-11-11/ground_split_design.md` §2, §3.1 and §3.6). Where a fine cell's ground is bare rock
//! and where soil stands on it, and how deep, from the cell's own heights and nothing else: the soil production law set
//! against the divergence of the hillslope's creep flux (Dietrich et al. 1995's DEM method), in the fenced float ([`Gf`]),
//! so the planet's shard and every client read the same answer from the same finished tile and no byte crosses for it.
//!
//! **THE LAWS** (marks: [V] read at its source, [2] second-hand — an abstract or a later paper quoting it —, [M] memory):
//! - **Soil production** (Heimsath et al. 1997): `P = P₀·e^(−h/h₀)`, bare bedrock producing at `P₀`.
//! - **The soil's mass balance** (Roering et al. 2007): `∂h/∂t = (ρr/ρs)·P(h) − ∇·q`.
//! - **The nonlinear creep flux** (Roering, Kirchner & Dietrich 1999): `q = −κ·∇z / (1 − (S/S_c)²)`, `S = |∇z|`.
//! - **Its divergence**, taken analytically on the cell's quadratic: with `r = S/S_c`,
//!   `D = ∇·q = κ·[g_p(r)·k_p + g_c(r)·k_c]`, `g_c = 1/(1 − r²)`, `g_p = (1 + r²)/(1 − r²)²` — derived here from the flux
//!   (`∇·q = −f·∇²z − f′(S)·∇S·∇z` with `f = κ/(1 − r²)`; `∇S·∇z = S·z_gg`), and at `r → 0` linear creep, `D = −κ·∇²z`.
//! - **The steady depth** (Dietrich et al. 1995; Heimsath et al. 1997): `(ρr/ρs)·P₀·e^(−h/h₀) = D`, so the SOIL POTENTIAL
//!   `s = ln((ρr/ρs)·P₀/D)` and the depth `h = h₀·max(s, 0)`; bare rock where `s ≤ 0`. Where `D ≤ 0` (a hollow, or a plane)
//!   the soil gathers and has no steady depth: `s = +∞`. Where `S ≥ S_c` no steady soil exists (the flux runs away):
//!   `s = −∞`.
//!
//! **THE SIGNS.** The cell's axes are the raster's: `x` along a row (the column index rising), `y` down the rows (the row
//! index rising); the curvatures below do not depend on that choice. The curvatures are the DIRECTIONAL SECOND DERIVATIVES
//! along the gradient and along the contour — `∇²z = z_gg + z_tt` split on the cell's own steepest direction — with the sign
//! taken so that CONVEX GROUND IS POSITIVE: `k_p = −z_gg`, `k_c = −z_tt`, in 1/m. A crest, a spur and a peak read positive,
//! a hollow and a valley negative. They are what the divergence of a flux that is a function of the gradient alone needs;
//! the geometric normal curvatures (the `(1 + S²)^(3/2)` forms) are not used. The divergence is positive where soil
//! leaves the cell (convex ground), so a crest's potential falls as its sides steepen.
//!
//! **THE WINDOW.** Each cell's slope and curvatures come from its 3 × 3 window by the Evans–Young least-squares quadratic
//! (Evans 1979; Young 1978; [M]) — the least-squares surface the hilltop-curvature literature reads `C_HT` with (Hurst et
//! al. 2012, [M]), and of the 3 × 3 forms the one that halves the heights' quarter-metre step's noise in the Laplacian
//! against Zevenbergen & Thorne 1987's (the design's risk R3: σ ≈ 5.6 × 10⁻⁴ against 1.3 × 10⁻³ 1/m at 16 m). Its price,
//! stated: a one-cell cone's Laplacian reads `−2.44·S/w` where Zevenbergen–Thorne's reads `−4·S/w` (a straight crest
//! reads `−2·S/w` in both). A window with a missing height gives no cell.
//!
//! **THE DOMAIN** (ruling B228, the owner: "Fix the domain, re-measure, then coarse decides"): the law is the HILLSLOPE's.
//! The river's ground — its channel and its banks — is outside it and carries no potential (alluvium, or bedrock only where
//! the river's own law cuts rock; the drawing decides its kind by the river's laws, not here). It is read from the fine
//! tile's own wet mark ([`crate::fine::read::FineBook::wet0`]), which is a SHARE: whole where water holds the cell (a carved
//! channel at its bank, standing water), else a narrower river's width over the cell (Leopold & Maddock 1953's width law
//! through the carve, `fine::carve`), so a rill a few centimetres wide marks a few thousandths of its cell. The river's
//! ground is the channel's MEANDER BELT — Leopold & Wolman 1960's 2.7 channel widths ([`crate::river::BELT_OVER_WIDTH_NUM`]
//! over [`crate::river::BELT_OVER_WIDTH_DEN`], the floodplain the solve's deposit lays) — centred on the marked cell's
//! centre (the carve passes a narrower river within half a cell of it): [`river_share`] gives each cell the share of it
//! inside its own channel's belt or a side neighbour's, and the hillslope law holds on the rest ([`Ground::rock_share`]).
//! STATED: a river several cells wide reads only its edge cells' own marks, so its belt reaches 0.85 of a cell past its edge
//! where the law's would reach 0.85 of its width; the belt's orientation is read as the grid's (its four side neighbours,
//! no corner); standing water's shore ring is read the same way.
//!
//! **THE ONE CALIBRATION BODY** (ruling B227 Q1, the owner: "Oregon Coast Range"): every constant below is the Oregon
//! Coast Range's — [`SOIL_P0_M_YR`], [`SOIL_H0_M`], [`CREEP_KAPPA_M2_YR`], [`CREEP_CRITICAL_SLOPE`] — and the densities'
//! ratio [`ROCK_OVER_SOIL`]; one body, so the four meet on the ground they were measured on.
//!
//! **Example.** A 16 m crest on the home planet's hills whose two sides fall at 25°: its window's sides stand 7.5 m under
//! it, so its curvature across the crest is `2·0.47/16` = 0.059 1/m and the divergence `0.003 · 0.059` = 1.8 × 10⁻⁴ m/yr,
//! a third of the production's `2 · 268 m/Myr` = 5.4 × 10⁻⁴: the potential is `ln 3.05` = 1.11, the soil 0.42 m deep. A
//! sharp 16 m peak whose sides fall at 50° on every side reads a Laplacian of `−2.44·S/16` = −0.18 1/m: its divergence
//! passes the production and the peak is bare rock; the same peak at 45° keeps 6 cm of soil.

use crate::fine::l1::TileKey;
use crate::fine::read::FineBook;
use crate::gf::Gf;
use crate::river::{BELT_OVER_WIDTH_DEN, BELT_OVER_WIDTH_NUM};

// ---- THE LAWS' CONSTANTS (the Oregon Coast Range, ruling B227 Q1) -------------------------------------------------------

/// ★ THE SOIL PRODUCTION RATE ON BARE BEDROCK, m/yr: 268 m/Myr, the Oregon Coast Range (Heimsath, Dietrich, Nishiizumi &
/// Finkel 2001, Earth Surf. Process. Landforms 26, 531–552: "a maximum inferred production rate of 268 m Ma⁻¹ under zero
/// soil depth"). [2] — the abstract; the fitted table not read.
pub const SOIL_P0_M_YR: f64 = 268.0e-6;
/// ★ THE PRODUCTION'S DEPTH SCALE, m: `1/α` with the decay constant `α` = 2.68 m⁻¹ (0.373 m) attributed to Heimsath et al.
/// 2001 by Roering's AGU abstract (2009AGUFMEP41D..05R). [2] — second-hand; the paper's own fit not read.
pub const SOIL_H0_M: f64 = 1.0 / 2.68;
/// ★ THE CREEP COEFFICIENT `κ`, m²/yr: 0.003, the Oregon Coast Range (Roering, Kirchner & Dietrich 1999, Water Resour.
/// Res. 35, 853–870, fitted on the airborne laser altimetry of the Coast Range's hillslopes). [M] — the value as the
/// game names it (`fine::refine::SoilLaw`'s interim); the paper's table not read.
pub const CREEP_KAPPA_M2_YR: f64 = 0.003;
/// ★ THE CRITICAL GRADIENT `S_c`: 1.25 (51°), the same body and paper as [`CREEP_KAPPA_M2_YR`] — the game's one name for it,
/// [`crate::surface::SOIL_CRITICAL_SLOPE`]. [M].
pub const CREEP_CRITICAL_SLOPE: f64 = crate::surface::SOIL_CRITICAL_SLOPE;
/// ★ THE ROCK'S DENSITY OVER THE SOIL'S, `ρr/ρs`: 2 (Roering, Perron & Kirchner 2007, Earth Planet. Sci. Lett. 264,
/// 245–258, the Oregon Coast Range; DiBiase et al. 2023's table quotes it). [2].
pub const ROCK_OVER_SOIL: f64 = 2.0;

/// ★ THE POTENTIAL'S WORD ENDS: `+POTENTIAL_END` stands for the law's `+∞` (the soil gathers: a hollow or a plane) and
/// `−POTENTIAL_END` for its `−∞` (no steady soil past the critical gradient). Not a law's limit — the representation's: a
/// ratio of `e^32` ≈ 8 × 10¹³ lies past any divergence a quarter-metre height step can resolve (a 128 m cell's smallest
/// curvature gives `s` ≈ 10.5, a 16 m cell's ≈ 6.3), so a finite potential reaches an end only as a float residue of a
/// divergence that is nought, and reads as that end.
pub const POTENTIAL_END: f64 = 32.0;

/// A raster's missing height (the fine tiles' own: `fine::l2::L2Tile::quarters`' `i32::MIN`).
pub const MISSING: i32 = i32::MIN;

/// ★ ONE CELL'S SOIL by the steady law: its slope, its two curvatures, the creep's divergence, the potential and the depth.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SoilCell {
    /// The gradient's size `S = |∇z|` (a tangent).
    pub slope: Gf,
    /// The profile curvature `k_p = −z_gg`, 1/m (convex positive); at `S = 0`, where no direction is the gradient's, half
    /// of `−∇²z` (the divergence does not depend on the split there: `g_p = g_c`).
    pub k_p: Gf,
    /// The contour curvature `k_c = −z_tt`, 1/m (convex positive); at `S = 0` the other half of `−∇²z`.
    pub k_c: Gf,
    /// The creep flux's divergence `D = ∇·q`, m/yr (positive where soil leaves the cell); `+∞` where `S ≥ S_c`.
    pub divergence: Gf,
    /// The soil potential `s = ln((ρr/ρs)·P₀/D)`, held in `[−POTENTIAL_END, POTENTIAL_END]`: the ends are the law's
    /// infinities ([`POTENTIAL_END`]).
    pub potential: Gf,
    /// The steady depth `h = h₀·max(s, 0)`, m; at the hollow's end the word's end times `h₀`, not a depth (a hollow has no
    /// steady depth, the design's R6: read [`SoilCell::is_hollow`]).
    pub depth_m: Gf,
}

impl SoilCell {
    /// Bare rock: no steady soil stands (`s ≤ 0`).
    #[must_use]
    pub fn is_bare(&self) -> bool {
        self.potential <= Gf::ZERO
    }

    /// The soil gathers (the potential at its `+∞` end: `D ≤ 0`).
    #[must_use]
    pub fn is_hollow(&self) -> bool {
        self.potential >= Gf::from_f64(POTENTIAL_END)
    }
}

/// ★ THE STEADY SOIL OF ONE CELL from its 3 × 3 window of heights in quarter metres (rows of three, the cell at the
/// middle, `x` along a row and `y` down the rows) on a raster of spacing `cell_m` metres.
///
/// **Example.** A 16 m crest window `[−30, 0, −30]` in each of its rows (the sides 7.5 m under the crest): `S` = 0, the
/// Laplacian −0.059 1/m (each curvature half of its negative at a flat), the potential `ln 3.05` = 1.11 and the depth
/// 0.42 m.
#[must_use]
pub fn soil_cell(window: &[i32; 9], cell_m: Gf) -> SoilCell {
    let z = |k: usize| i64::from(window[k]);
    // The Evans–Young quadratic's sums, in quarter metres (exact integers).
    let sx = z(2) + z(5) + z(8) - z(0) - z(3) - z(6);
    let sy = z(6) + z(7) + z(8) - z(0) - z(1) - z(2);
    let sxx = z(0) + z(2) + z(3) + z(5) + z(6) + z(8) - 2 * (z(1) + z(4) + z(7));
    let syy = z(0) + z(1) + z(2) + z(6) + z(7) + z(8) - 2 * (z(3) + z(4) + z(5));
    let sxy = z(0) + z(8) - z(2) - z(6);
    let w2 = cell_m * cell_m;
    // p = sx/(6w)/4, r = sxx/(3w²)/4, s = sxy/(4w²)/4 (the quarter metres to metres).
    let p = Gf::from_i64(sx) / (Gf::from_i64(24) * cell_m);
    let q = Gf::from_i64(sy) / (Gf::from_i64(24) * cell_m);
    let r = Gf::from_i64(sxx) / (Gf::from_i64(12) * w2);
    let t = Gf::from_i64(syy) / (Gf::from_i64(12) * w2);
    let s = Gf::from_i64(sxy) / (Gf::from_i64(16) * w2);
    let slope2 = p * p + q * q;
    let lap = r + t;
    // z_gg·S²: the second derivative along the gradient, times the gradient's square (no division at a flat).
    let gg = p * p * r + Gf::TWO * p * q * s + q * q * t;
    let (k_p, k_c) = curvatures(slope2, lap, gg);
    let sc2 = Gf::from_f64(CREEP_CRITICAL_SLOPE) * Gf::from_f64(CREEP_CRITICAL_SLOPE);
    steady(slope2, sc2, lap, gg, k_p, k_c)
}

/// The two curvatures (convex positive): `−z_gg` and `−z_tt` from the gradient's square, the Laplacian and `z_gg·S²`; at a
/// flat each half the Laplacian's negative.
fn curvatures(slope2: Gf, lap: Gf, gg: Gf) -> (Gf, Gf) {
    if slope2 > Gf::ZERO {
        let zgg = gg / slope2;
        (-zgg, zgg - lap)
    } else {
        (-lap * Gf::HALF, -lap * Gf::HALF)
    }
}

/// The steady law on the cell's derivatives: the divergence, the potential and the depth.
fn steady(slope2: Gf, sc2: Gf, lap: Gf, gg: Gf, k_p: Gf, k_c: Gf) -> SoilCell {
    let end = Gf::from_f64(POTENTIAL_END);
    let slope = slope2.sqrt();
    if slope2 >= sc2 {
        return SoilCell {
            slope,
            k_p,
            k_c,
            divergence: Gf::from_f64(f64::INFINITY),
            potential: -end,
            depth_m: Gf::ZERO,
        };
    }
    let den = Gf::ONE - slope2 / sc2;
    // D = κ·[g_p·k_p + g_c·k_c] = −κ·[∇²z/(1 − r²) + 2·z_gg·S²/(S_c²·(1 − r²)²)].
    let kappa = Gf::from_f64(CREEP_KAPPA_M2_YR);
    let divergence = -kappa * (lap / den + Gf::TWO * gg / (sc2 * den * den));
    let production = Gf::from_f64(ROCK_OVER_SOIL) * Gf::from_f64(SOIL_P0_M_YR);
    let potential = if divergence > Gf::ZERO {
        (production / divergence).ln_fine().clamp(-end, end)
    } else {
        end
    };
    SoilCell {
        slope,
        k_p,
        k_c,
        divergence,
        potential,
        depth_m: Gf::from_f64(SOIL_H0_M) * potential.greater(Gf::ZERO),
    }
}

/// ★ A RASTER'S SOIL: each cell of the `w`-wide raster of heights in quarter metres (rows from its north-west corner,
/// [`MISSING`] where none is held) by [`soil_cell`] on its 3 × 3 window, `cell_m` metres apart; `None` on the raster's rim
/// and wherever a window holds a missing height. The cells come in the raster's own order.
#[must_use]
pub fn soil_plane(quarters: &[i32], w: usize, cell_m: Gf) -> Vec<Option<SoilCell>> {
    let rows: Vec<&[i32]> = quarters.chunks_exact(w).collect();
    let h = rows.len();
    let mut out = Vec::with_capacity(w * h);
    for y in 0..h {
        for x in 0..w {
            out.push(window_at(&rows, x, y).map(|win| soil_cell(&win, cell_m)));
        }
    }
    out
}

/// The 3 × 3 window about `(x, y)` of `rows`; `None` on the rim or with a missing height.
fn window_at(rows: &[&[i32]], x: usize, y: usize) -> Option<[i32; 9]> {
    let (x0, y0) = (x.checked_sub(1)?, y.checked_sub(1)?);
    let mut win = [MISSING; 9];
    for dy in 0..3 {
        let row = rows.get(y0 + dy)?;
        for dx in 0..3 {
            let v = *row.get(x0 + dx)?;
            if v == MISSING {
                return None;
            }
            win[dy * 3 + dx] = v;
        }
    }
    Some(win)
}

/// ★ A HELD TILE'S SOIL (both hosts, from the finished tile they hold): the tile `key`'s own square of the book's finest
/// level, each cell by [`soil_cell`] with its window read through the book — across the tile's edge from the tiles round
/// it, by the read's own crossing rule — at the level's cell size (`2^rung` metres). `None` where the tile is not held at
/// its finest level; a rim cell whose neighbour tile is not held gives no cell.
///
/// **Example.** A client holds the 16 m tile under a walker and the eight round it: every one of its 512 × 512 cells has
/// its soil; with the tile alone, its 2 044 rim cells have none.
#[must_use]
pub fn tile_soil(book: &FineBook, key: TileKey) -> Option<Vec<Option<SoilCell>>> {
    let side = book.side();
    let s = side as i64;
    let (x0, y0) = (i64::from(key.tx) * s - 1, i64::from(key.ty) * s - 1);
    book.sample0(key.face, x0 + 1, y0 + 1)?;
    let w = side + 2;
    let mut raster = Vec::with_capacity(w * w);
    for y in 0..w as i64 {
        for x in 0..w as i64 {
            raster.push(book.sample0(key.face, x0 + x, y0 + y).unwrap_or(MISSING));
        }
    }
    let cell_m = Gf::from_i64(i64::from(vd_seed::ladder::cell_m(book.level().rung())));
    let plane = soil_plane(&raster, w, cell_m);
    let mut out = Vec::with_capacity(side * side);
    for row in plane.chunks_exact(w).skip(1).take(side) {
        out.extend_from_slice(&row[1..=side]);
    }
    Some(out)
}

/// A wet mark's whole: the share of a cell water or a narrower river covers, in 255ths (`fine::tile::WET_FULL`).
pub const WET_WHOLE: i32 = crate::fine::tile::WET_FULL;
/// ★ THE RIVER'S SHARE's whole: a cell's share of the river's ground in 5 100ths — `2·DEN·255`, so the belt's reach in a
/// cell, `NUM/(2·DEN)` widths of a mark in 255ths, is a whole number (`fine::tile::WET_FULL` × 20).
pub const RIVER_WHOLE: i32 = 2 * BELT_OVER_WIDTH_DEN as i32 * WET_WHOLE;

/// ★ THE RIVER'S SHARE OF EACH CELL (ruling B228) of a `w`-wide raster of wet marks (in 255ths; a mark under nought — a
/// cell not held — reads dry), in [`RIVER_WHOLE`]ths: the area of the cell inside the meander belt of its own channel or a
/// side neighbour's (the module's §THE DOMAIN). A channel of width `w` through a cell's centre has a belt of `2.7·w`
/// across: its own cell holds `min(2.7·σ, 1)` of it (`σ = w/cell`, the mark), and each side neighbour the part past its
/// edge, `clamp(1.35·σ − 0.5, 0, 1)`. The cell takes the largest. Integers only.
///
/// **Example.** A carved channel whole in one cell (255): its own cell all river, each side neighbour 0.85 of it (the belt's
/// 0.85 width past the channel's edge), its corners none; a 3 cm rill in a 16 m cell (mark 0.5 of a 255th, read 1): 0.5 %
/// of its own cell and no bank.
#[must_use]
pub fn river_share(wet: &[i32], w: usize) -> Vec<i32> {
    let rows: Vec<&[i32]> = wet.chunks_exact(w).collect();
    let mark = |x: Option<usize>, y: Option<usize>| -> i32 {
        x.zip(y)
            .and_then(|(xx, yy)| rows.get(yy).and_then(|r| r.get(xx)))
            .map_or(0, |&v| v.clamp(0, WET_WHOLE))
    };
    // In RIVER_WHOLE: the own cell's belt 2·NUM·mark (2.7σ), a side neighbour's NUM·mark − DEN·255 (1.35σ − ½).
    let (num, den) = (BELT_OVER_WIDTH_NUM as i32, BELT_OVER_WIDTH_DEN as i32);
    let mut out = Vec::with_capacity(wet.len());
    for (y, row) in rows.iter().enumerate() {
        for x in 0..row.len() {
            let own = (2 * num * mark(Some(x), Some(y))).clamp(0, RIVER_WHOLE);
            let side = [
                mark(x.checked_sub(1), Some(y)),
                mark(Some(x + 1), Some(y)),
                mark(Some(x), y.checked_sub(1)),
                mark(Some(x), Some(y + 1)),
            ]
            .map(|m| (num * m - den * WET_WHOLE).clamp(0, RIVER_WHOLE));
            out.push(side.into_iter().fold(own, i32::max));
        }
    }
    out
}

/// ★ ONE CELL'S GROUND: the river's share of it ([`river_share`], in [`RIVER_WHOLE`]ths) and, on the rest — the hillslope —
/// its soil by the steady law (`None` where the cell is all river, or its window is not whole).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Ground {
    pub river: i32,
    pub soil: Option<SoilCell>,
}

impl Ground {
    /// The cell's share of bare HILLSLOPE rock: the hillslope's share where its soil is bare, else nought (the river's
    /// ground is never the hillslope law's rock).
    #[must_use]
    pub fn rock_share(&self) -> Gf {
        let hill = Gf::from_i64(i64::from(RIVER_WHOLE - self.river))
            / Gf::from_i64(i64::from(RIVER_WHOLE));
        match self.soil {
            Some(c) if c.is_bare() => hill,
            _ => Gf::ZERO,
        }
    }
}

/// ★ A RASTER'S GROUND: each cell's river share by [`river_share`] on the wet marks `wet` and the hillslope's soil by
/// [`soil_cell`] on its window of the heights `quarters` (both `w` wide, the same cells); `None` for a cell with some
/// hillslope whose window is not whole.
#[must_use]
pub fn ground_plane(quarters: &[i32], wet: &[i32], w: usize, cell_m: Gf) -> Vec<Option<Ground>> {
    let soil = soil_plane(quarters, w, cell_m);
    river_share(wet, w)
        .into_iter()
        .zip(soil)
        .map(|(river, soil)| match (river >= RIVER_WHOLE, soil) {
            (true, _) => Some(Ground { river, soil: None }),
            (false, Some(c)) => Some(Ground {
                river,
                soil: Some(c),
            }),
            (false, None) => None,
        })
        .collect()
}

/// ★ A HELD TILE'S GROUND (both hosts): [`tile_soil`]'s square with each cell's river share by the tile's own wet marks (and
/// its neighbours' across its edge, where held). `None` where the tile is not held at its finest level with its water.
#[must_use]
pub fn tile_ground(book: &FineBook, key: TileKey) -> Option<Vec<Option<Ground>>> {
    let side = book.side();
    let s = side as i64;
    let (x0, y0) = (i64::from(key.tx) * s - 1, i64::from(key.ty) * s - 1);
    book.wet0(key.face, x0 + 1, y0 + 1)?;
    let w = side + 2;
    let (mut heights, mut wet) = (Vec::with_capacity(w * w), Vec::with_capacity(w * w));
    for y in 0..w as i64 {
        for x in 0..w as i64 {
            heights.push(book.sample0(key.face, x0 + x, y0 + y).unwrap_or(MISSING));
            wet.push(book.wet0(key.face, x0 + x, y0 + y).unwrap_or(-1));
        }
    }
    let cell_m = Gf::from_i64(i64::from(vd_seed::ladder::cell_m(book.level().rung())));
    let plane = ground_plane(&heights, &wet, w, cell_m);
    let mut out = Vec::with_capacity(side * side);
    for row in plane.chunks_exact(w).skip(1).take(side) {
        out.extend_from_slice(&row[1..=side]);
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fine::level::FineLevel;
    use vd_seed::bend::Face;

    const W16: Gf = Gf::from_f64(16.0);
    /// A window's offsets `(dx, dy)` in its order (no integer division on the recipe's crate, tests included).
    const OFF: [(usize, usize); 9] = [
        (0, 0),
        (1, 0),
        (2, 0),
        (0, 1),
        (1, 1),
        (2, 1),
        (0, 2),
        (1, 2),
        (2, 2),
    ];

    /// The production over the creep coefficient: the Laplacian at which a flat crest's soil is nought, 1/m.
    fn critical_curvature() -> Gf {
        Gf::from_f64(ROCK_OVER_SOIL) * Gf::from_f64(SOIL_P0_M_YR) / Gf::from_f64(CREEP_KAPPA_M2_YR)
    }

    fn near(a: Gf, b: Gf, tol: f64) -> bool {
        (a - b).abs() <= Gf::from_f64(tol)
    }

    /// ★ A plane: no curvature, so no divergence — the soil gathers (Dietrich et al. 1995: a planar slope has no steady
    /// depth) — until the critical gradient, where no steady soil stands at all.
    #[test]
    fn a_plane_gathers_soil_until_the_critical_gradient() {
        // S = 0.5 along a row: 8 m (32 quarters) a 16 m cell.
        let plane = soil_cell(&[32, 0, -32, 32, 0, -32, 32, 0, -32], W16);
        assert_eq!(plane.slope, Gf::HALF);
        assert_eq!((plane.k_p, plane.k_c), (Gf::ZERO, Gf::ZERO));
        assert_eq!(plane.divergence, Gf::ZERO);
        assert_eq!(plane.potential, Gf::from_f64(POTENTIAL_END));
        assert_eq!((plane.is_hollow(), plane.is_bare()), (true, false));
        // The same plane down the rows reads the same slope: the axes do not matter.
        let turned = soil_cell(&[32, 32, 32, 0, 0, 0, -32, -32, -32], W16);
        assert_eq!(turned.slope, Gf::HALF);
        // S = S_c exactly (20 m a cell) and past it: bare rock, the flux without a steady value.
        for q in [80, 96] {
            let steep = soil_cell(&[q, 0, -q, q, 0, -q, q, 0, -q], W16);
            assert_eq!(steep.potential, -Gf::from_f64(POTENTIAL_END));
            assert_eq!(steep.divergence, Gf::from_f64(f64::INFINITY));
            assert_eq!(steep.depth_m, Gf::ZERO);
            assert_eq!((steep.is_bare(), steep.is_hollow()), (true, false));
        }
        // Just under S_c (19.75 m a cell): a plane still gathers soil.
        let under = soil_cell(&[79, 0, -79, 79, 0, -79, 79, 0, -79], W16);
        assert!(under.is_hollow());
    }

    /// ★ A straight crest, its sides 7.5 m under it on a 16 m raster (25°): the Laplacian −180/(12·256) = −0.0586 1/m, the
    /// divergence κ times its negative, the potential the law's logarithm (1.11) and the depth h₀ times it (0.42 m).
    #[test]
    fn a_crest_keeps_the_soil_its_curvature_allows() {
        let crest = soil_cell(&[-30, 0, -30, -30, 0, -30, -30, 0, -30], W16);
        let lap = Gf::from_f64(-180.0) / Gf::from_f64(3_072.0);
        assert_eq!(crest.slope, Gf::ZERO);
        // At a flat no direction is the gradient's: each curvature half of −∇²z, convex positive.
        assert_eq!(crest.k_p, -lap * Gf::HALF);
        assert_eq!(crest.k_c, -lap * Gf::HALF);
        assert!(near(
            crest.divergence,
            -Gf::from_f64(CREEP_KAPPA_M2_YR) * lap,
            1.0e-18
        ));
        let s = (critical_curvature() / -lap).ln_fine();
        assert!(near(crest.potential, s, 1.0e-12));
        assert!(near(crest.potential, Gf::from_f64(1.1148), 1.0e-3));
        assert!(near(crest.depth_m, Gf::from_f64(0.4159), 1.0e-3));
        assert_eq!((crest.is_bare(), crest.is_hollow()), (false, false));
    }

    /// ★ A one-cell cone: at 45° its peak keeps about 6 cm of soil, at 50° its divergence passes the production and the
    /// peak is bare rock (the Evans–Young Laplacian −2.44·S/w).
    #[test]
    fn a_sharp_peak_is_bare_rock() {
        // S = 1: the edges 16 m (64 quarters) under the peak, the corners 22.6 m (91 quarters, rounded).
        let gentle = soil_cell(&[-91, -64, -91, -64, 0, -64, -91, -64, -91], W16);
        assert!(!gentle.is_bare());
        assert!(near(gentle.depth_m, Gf::from_f64(0.056), 2.0e-3));
        // S = 1.2: the edges 19.2 m (77 quarters), the corners 27.2 m (109 quarters).
        let sharp = soil_cell(&[-109, -77, -109, -77, 0, -77, -109, -77, -109], W16);
        assert!(sharp.is_bare());
        assert!(sharp.potential < Gf::ZERO);
        assert!(sharp.potential > -Gf::ONE);
        assert_eq!(sharp.depth_m, Gf::ZERO);
    }

    /// ★ A hollow (concave both ways): the flux converges, the divergence is negative and the soil gathers.
    #[test]
    fn a_hollow_gathers_soil() {
        let hollow = soil_cell(&[40, 20, 40, 20, 0, 20, 40, 20, 40], W16);
        assert!(hollow.divergence < Gf::ZERO);
        assert!(hollow.k_p < Gf::ZERO);
        assert_eq!(hollow.potential, Gf::from_f64(POTENTIAL_END));
        assert_eq!(hollow.depth_m, Gf::from_f64(SOIL_H0_M * POTENTIAL_END));
        assert_eq!((hollow.is_hollow(), hollow.is_bare()), (true, false));
    }

    /// ★ The divergence is the published form `κ·[g_p·k_p + g_c·k_c]` on a cell that is sloped and curved both ways, and
    /// the two curvatures split the Laplacian.
    #[test]
    fn the_divergence_is_the_published_nonlinear_form() {
        let win = [100, 50, 0, 90, 40, -20, 80, 10, -60];
        let c = soil_cell(&win, W16);
        let r2 = c.slope * c.slope
            / (Gf::from_f64(CREEP_CRITICAL_SLOPE) * Gf::from_f64(CREEP_CRITICAL_SLOPE));
        let den = Gf::ONE - r2;
        let (g_p, g_c) = ((Gf::ONE + r2) / (den * den), Gf::ONE / den);
        let published = Gf::from_f64(CREEP_KAPPA_M2_YR) * (g_p * c.k_p + g_c * c.k_c);
        // S ≈ 0.96 (44°): the nonlinear terms carry the divergence.
        assert!(c.slope > Gf::from_f64(0.9));
        assert!(c.slope < Gf::ONE);
        assert!(((c.divergence - published) / published).abs() < Gf::from_f64(1.0e-12));
        // The Evans–Young Laplacian of the window, in metres: (r + t) with the sums over 12·w².
        let lap = Gf::from_f64(f64::from(
            2 * (100 + 80 - 60) - (50 + 90 - 20 + 10) - 4 * 40,
        )) / Gf::from_f64(12.0 * 256.0);
        assert!(near(c.k_p + c.k_c, -lap, 1.0e-15));
    }

    /// ★ At a gentle slope the law is linear creep: `D = −κ·∇²z` within the slope's square.
    #[test]
    fn at_a_gentle_slope_the_law_is_linear_creep() {
        let c = soil_cell(&[-3, -1, -3, -2, 0, -2, -1, 1, -1], W16);
        let lap = Gf::from_f64(f64::from(2 * (-3 - 3 - 1 - 1) - (-1 - 2 - 2 + 1)))
            / Gf::from_f64(12.0 * 256.0);
        let linear = -Gf::from_f64(CREEP_KAPPA_M2_YR) * lap;
        assert!(c.slope > Gf::ZERO);
        assert!(((c.divergence - linear) / linear).abs() < Gf::from_f64(1.0e-3));
    }

    /// ★ The constants are the Oregon Coast Range's, in metres and years: 268 m/Myr, 2.68 m⁻¹, 0.003 m²/yr, 1.25, 2 — so a
    /// flat crest goes bare past a Laplacian of 0.179 1/m (a radius of 5.6 m), and a crest at a third of it keeps 0.41 m.
    #[test]
    fn the_constants_are_the_oregon_coast_ranges_in_metres_and_years() {
        assert!(near(
            Gf::from_f64(SOIL_P0_M_YR) * Gf::from_i64(1_000_000),
            Gf::from_i64(268),
            1.0e-9
        ));
        assert!(near(
            Gf::from_f64(SOIL_H0_M) * Gf::from_f64(2.68),
            Gf::ONE,
            1.0e-15
        ));
        assert_eq!(CREEP_KAPPA_M2_YR, 0.003);
        assert_eq!(CREEP_CRITICAL_SLOPE, 1.25);
        assert_eq!(ROCK_OVER_SOIL, 2.0);
        assert!(near(critical_curvature(), Gf::from_f64(0.178_667), 1.0e-6));
        // E = (ρs/ρr)·κ·C_HT (Roering et al. 2007): at the critical curvature the hilltop lowers at the production rate.
        assert!(near(
            Gf::from_f64(CREEP_KAPPA_M2_YR) * critical_curvature() / Gf::from_f64(ROCK_OVER_SOIL),
            Gf::from_f64(SOIL_P0_M_YR),
            1.0e-18
        ));
        // A word end lies past any finite potential a quarter-metre step resolves on a 128 m cell (ln of e^10.5).
        assert!(Gf::from_f64(POTENTIAL_END) > Gf::from_f64(10.5));
    }

    /// ★ A raster: each inner cell by its own window, none on the rim or beside a missing height.
    #[test]
    fn a_raster_reads_each_inner_cell_by_its_window() {
        let (w, h) = (5usize, 4usize);
        let mut z: Vec<i32> = Vec::with_capacity(w * h);
        for y in 0..h as i32 {
            for x in 0..w as i32 {
                z.push(3 * x * x - 2 * x * y + y * y);
            }
        }
        z[w * 3 + 4] = MISSING;
        let plane = soil_plane(&z, w, W16);
        assert_eq!(plane.len(), w * h);
        for x in 0..w {
            assert_eq!(plane[x], None);
            assert_eq!(plane[(h - 1) * w + x], None);
        }
        for y in 0..h {
            assert_eq!(plane[y * w], None);
            assert_eq!(plane[y * w + w - 1], None);
        }
        // (3, 2)'s window holds the missing height at (4, 3); (1, 1) and (2, 2) are whole.
        assert_eq!(plane[2 * w + 3], None);
        let win = |x: usize, y: usize| -> [i32; 9] {
            OFF.map(|(dx, dy)| z[(y + dy - 1) * w + x + dx - 1])
        };
        assert_eq!(plane[w + 1], Some(soil_cell(&win(1, 1), W16)));
        assert_eq!(plane[2 * w + 2], Some(soil_cell(&win(2, 2), W16)));
    }

    /// The finished levels of a test tile of side 8 (the 16 m level's on a lattice of four nodes an edge): its square
    /// from the face's global heights and its two means (their values not read here).
    fn levels(tx: i64, ty: i64, z: &impl Fn(i64, i64) -> i32) -> Vec<Vec<i32>> {
        let square: Vec<i32> = (0..64)
            .map(|k| z(tx * 8 + (k & 7), ty * 8 + (k >> 3)))
            .collect();
        vec![square, vec![0; 16], vec![0; 4]]
    }

    /// ★ A held tile: its rim reads through the tiles round it at the level's own 16 m; alone, its rim has no cell; a tile
    /// not held has no soil.
    #[test]
    fn a_held_tile_reads_its_rim_through_its_neighbours() {
        let mut book = FineBook::with_side(FineLevel::L2, 4, 3, 0).expect("a 16 m book");
        let z = |x: i64, y: i64| (5 * x * x + 3 * x * y - 2 * y * y) as i32;
        let key = TileKey {
            face: Face::NegX,
            tx: 1,
            ty: 1,
        };
        assert_eq!(tile_soil(&book, key), None);
        assert!(book.insert(key, levels(1, 1, &z)));
        let alone = tile_soil(&book, key).expect("held");
        assert_eq!(alone.len(), 64);
        assert_eq!(alone.iter().filter(|c| c.is_none()).count(), 28);
        for (dx, dy) in [
            (0, 0),
            (1, 0),
            (2, 0),
            (0, 1),
            (2, 1),
            (0, 2),
            (1, 2),
            (2, 2),
        ] {
            assert!(book.insert(
                TileKey {
                    face: Face::NegX,
                    tx: dx,
                    ty: dy,
                },
                levels(i64::from(dx), i64::from(dy), &z)
            ));
        }
        let whole = tile_soil(&book, key).expect("held");
        assert_eq!(whole.iter().filter(|c| c.is_none()).count(), 0);
        // The tile's north-west cell, global (8, 8): its window from the tiles round it, at 16 m.
        let win: [i32; 9] = OFF.map(|(dx, dy)| z(7 + dx as i64, 7 + dy as i64));
        assert_eq!(whole[0], Some(soil_cell(&win, W16)));
        assert_eq!(alone[9], whole[9]);
    }

    /// A `w × w` raster of wet marks, dry but at the cells named.
    fn marks(w: usize, at: &[(usize, usize, i32)]) -> Vec<i32> {
        let mut v = vec![0; w * w];
        for &(x, y, m) in at {
            v[y * w + x] = m;
        }
        v
    }

    /// ★ THE RIVER'S SHARE by the meander belt (Leopold & Wolman 1960, 2.7 widths): a whole wet cell all river, its four side
    /// neighbours 0.85, its corners none; a narrower river's own cell 2.7 of its mark and its sides only from 0.37 of the
    /// cell's width; a cell not held (a mark under nought) dry; a mark at the raster's edge reads no neighbour past it.
    #[test]
    fn the_river_owns_its_channel_and_its_meander_belt() {
        let g = river_share(&marks(5, &[(2, 2, WET_WHOLE)]), 5);
        assert_eq!(g[2 * 5 + 2], RIVER_WHOLE);
        for (x, y) in [(1, 2), (3, 2), (2, 1), (2, 3)] {
            assert_eq!(g[y * 5 + x], 4_335, "({x}, {y}): 0.85 of the cell");
        }
        for (x, y) in [(1, 1), (3, 3), (0, 2), (4, 4)] {
            assert_eq!(g[y * 5 + x], 0, "({x}, {y})");
        }
        // A third of the cell wide (85): 2.7·⅓ = 0.9 of its own cell, its sides none (1.35·⅓ < ½); 95 reaches its sides.
        let g = river_share(&marks(3, &[(1, 1, 85)]), 3);
        assert_eq!((g[4], g[3], g[0]), (54 * 85, 0, 0));
        let g = river_share(&marks(3, &[(1, 1, 95)]), 3);
        assert_eq!((g[4], g[3]), (RIVER_WHOLE, 27 * 95 - 2_550));
        // A rill's one 255th: 54 of 5 100 of its own cell. A cell not held is dry; a channel in the corner reaches its two
        // neighbours on the raster; a mark past the whole reads whole.
        assert_eq!(river_share(&marks(1, &[(0, 0, 1)]), 1), vec![54]);
        let g = river_share(&marks(3, &[(1, 1, -1), (0, 0, WET_WHOLE + 7)]), 3);
        assert_eq!((g[4], g[0], g[1], g[3]), (0, RIVER_WHOLE, 4_335, 4_335));
        assert_eq!(river_share(&marks(3, &[]), 3), vec![0; 9]);
    }

    /// ★ A RASTER'S GROUND: an all-river cell carries no soil; the rest the hillslope's own law on its window, its rock share
    /// the hillslope's part where the soil is bare.
    #[test]
    fn the_hillslope_law_runs_only_off_the_rivers_ground() {
        let w = 5usize;
        let mut z = Vec::with_capacity(w * w);
        for y in 0..w as i32 {
            for x in 0..w as i32 {
                z.push(4 * x * x - 3 * x * y + 2 * y * y);
            }
        }
        let wet = marks(w, &[(3, 1, WET_WHOLE), (0, 3, WET_WHOLE)]);
        let g = ground_plane(&z, &wet, w, W16);
        assert_eq!(
            g[w + 3],
            Some(Ground {
                river: RIVER_WHOLE,
                soil: None
            })
        );
        // On the rim: an all-river cell reads, a cell with some hillslope and no window does not.
        assert_eq!(
            g[3 * w],
            Some(Ground {
                river: RIVER_WHOLE,
                soil: None
            })
        );
        assert_eq!((g[3], g[4 * w]), (None, None));
        let win = OFF.map(|(dx, dy)| z[(1 + dy) * w + 1 + dx]);
        assert_eq!(
            g[2 * w + 2],
            Some(Ground {
                river: 0,
                soil: Some(soil_cell(&win, W16))
            })
        );
        // The rock share: the hillslope's part of a bare cell; nought on soil or all river.
        let bare = soil_cell(&[-109, -77, -109, -77, 0, -77, -109, -77, -109], W16);
        let soil = soil_cell(&[-30, 0, -30, -30, 0, -30, -30, 0, -30], W16);
        let half = Ground {
            river: RIVER_WHOLE >> 1,
            soil: Some(bare),
        };
        assert_eq!(half.rock_share(), Gf::HALF);
        assert_eq!(
            Ground {
                river: 0,
                soil: Some(soil)
            }
            .rock_share(),
            Gf::ZERO
        );
        assert_eq!(
            Ground {
                river: RIVER_WHOLE,
                soil: None
            }
            .rock_share(),
            Gf::ZERO
        );
    }

    /// ★ A HELD TILE'S GROUND: its river share reads the wet marks of the tile beside it; a tile not held, or held without
    /// its water, has none.
    #[test]
    fn a_held_tiles_ground_reads_its_neighbours_wet_marks() {
        let mut book = FineBook::with_side(FineLevel::L2, 4, 3, 0).expect("a 16 m book");
        let z = |x: i64, y: i64| (5 * x * x + 3 * x * y - 2 * y * y) as i32;
        // The tiles carry a whole wet column at global x = 7, the last cells of the tile west of (1, 1).
        let water = |tx: i64, ty: i64| crate::fine::tile::WaterLevels {
            heights: levels(tx, ty, &z),
            level: vec![
                vec![crate::fine::stitch::MISSING; 64],
                vec![0; 16],
                vec![0; 4],
            ],
            wet: vec![
                (0..64i64)
                    .map(|k| if tx * 8 + (k & 7) == 7 { WET_WHOLE } else { 0 })
                    .collect(),
                vec![0; 16],
                vec![0; 4],
            ],
        };
        let key = TileKey {
            face: Face::NegX,
            tx: 1,
            ty: 1,
        };
        assert_eq!(tile_ground(&book, key), None);
        assert!(book.insert(key, levels(1, 1, &z)));
        assert_eq!(tile_ground(&book, key), None);
        let mut book = FineBook::with_side(FineLevel::L2, 4, 3, 0).expect("a 16 m book");
        for (tx, ty) in [
            (0, 0),
            (1, 0),
            (2, 0),
            (0, 1),
            (1, 1),
            (2, 1),
            (0, 2),
            (1, 2),
            (2, 2),
        ] {
            assert!(book.insert_water_from(
                TileKey {
                    face: Face::NegX,
                    tx: tx as i32,
                    ty: ty as i32,
                },
                0,
                water(tx, ty),
            ));
        }
        let g = tile_ground(&book, key).expect("held with its water");
        assert_eq!(g.len(), 64);
        // Column 0 of the tile (global x = 8) stands beside the wet column: 0.85 of it the river's; column 1 none.
        let win: [i32; 9] = OFF.map(|(dx, dy)| z(8 + dx as i64, 7 + dy as i64));
        for y in 0..8usize {
            assert_eq!(g[y * 8].map(|c| c.river), Some(4_335), "row {y}");
        }
        assert_eq!(
            g[1],
            Some(Ground {
                river: 0,
                soil: Some(soil_cell(&win, W16))
            })
        );
    }
}
