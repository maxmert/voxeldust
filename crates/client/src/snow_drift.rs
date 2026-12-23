//! ★ OVERCAST'S SNOW DRIFTS (ruling B405, B407; alanfischer/overcast's `overcast_snow_drift.gd`, MIT, THIRD_PARTY_NOTICES.md),
//! ported whole: how deep snow lies once it has all settled on the floor it stops on round the eye. In a calm it is an even
//! layer. In a wind it is scoured thin in the open and drifted deep in the lee of what stands in its way: deepest against it and
//! running out downwind, with a smaller bank on its windward side.
//!
//! Overcast's bake ([`drift_m`]): each cell that stands over the lowest ground beside it sheds [`LEE_FILL`] of its height over
//! that ground ([`DEEPEST_M`] at most). The drift falls [`LEE_SLOPE`] a metre downwind and [`SIDE_SLOPE`] across, and each cell
//! keeps the highest that reaches it. The windward bank does the same upwind, at [`WINDWARD_FILL`] and [`WINDWARD_SLOPE`].
//! The sweep runs on a grid turned to the wind, a row or a column at a time, then is read back and rounded off twice over each
//! cell's own ground ([`rounded`]). Every constant is Overcast's.
//!
//! **CHANGED WHERE OUR RULES FORCE IT:**
//! - **A slope is not a wall.** Overcast's floor is a built level, where ground 0.1 m higher than the cell beside it is
//!   another surface. A mountain's ground rises that much across any half-metre cell. Here a step is another surface only
//!   where it is steeper than the faces snow lies on (Overcast's own [`LIES_ON`]), as Overcast's own `lay` reads a sloping face.
//! - **The turned grid stands in the world.** Overcast turns its grid about the floor's middle. Here the floor moves with the
//!   eye, so the turned grid's cells stand on a fixed regional origin: a window moved by whole cells sweeps the same cells and
//!   bakes the same drifts.
//! - **The depth stands at the law's snow, not Overcast's clock.** Overcast heaps each cell toward this settled target over its
//!   `snow_time` (90 s in a blizzard). Here the snow the law has laid is the field's progress: a cell holds the target times the
//!   share of the even layer the law's snow fills ([`depth_m`]). The drifts grow as the snow falls and melt as it melts.
//!
//! **Example.** A wall 1 m tall across a 10 m/s wind, on half-metre cells: in its lee the drift stands 0.85 m against it
//! (0.73 m in the first cell once rounded), 0.64 m a metre and a half downwind, gone about 6 m on; upwind a bank 0.5 m at the
//! wall falls away within 1.25 m; the open floor keeps half the 0.3 m layer.

/// Snow starts to drift past this wind (m/s), and drifts all it will past [`DRIFTING_MPS`] (Overcast's `CALM`, `DRIFTING`).
pub const CALM_MPS: f64 = 2.0;
pub const DRIFTING_MPS: f64 = 8.0;
/// The share of the even layer the open keeps in a drifting wind (Overcast's `SCOUR`: half of it goes).
pub const SCOUR: f64 = 0.5;
/// In an obstacle's lee the drift starts at [`LEE_FILL`] of its height and falls [`LEE_SLOPE`] a metre downwind; on its windward
/// side it banks to [`WINDWARD_FILL`], falling [`WINDWARD_SLOPE`] a metre upwind; both fall [`SIDE_SLOPE`] a metre sideways.
pub const LEE_FILL: f64 = 0.85;
pub const LEE_SLOPE: f64 = 1.0 / 7.0;
pub const WINDWARD_FILL: f64 = 0.5;
pub const WINDWARD_SLOPE: f64 = 0.4;
pub const SIDE_SLOPE: f64 = 0.7;
/// The deepest a drift starts against what it lies by, metres: a cliff's lee drifts as a wall's does.
pub const DEEPEST_M: f64 = 1.5;
/// Ground this much higher or lower than a cell beside it (past the slope snow lies on) is another surface: a wall, a rock.
pub const SAME_GROUND_M: f64 = 0.1;
/// Drifts lie on faces at least this level (their normal's up): off steeper ones the snow slides (Overcast's `LIES_ON`).
pub const LIES_ON: f64 = 0.7;
/// The even layer a calm leaves, metres (Overcast's `DRIFT_LAYER`, the ground's own snow's `OVERCAST_SNOW_LAYER`).
pub const LAYER_M: f64 = 0.3;
/// A cell no drift starts from.
const NO_SEED: f64 = -1.0e6;

/// ★ HOW HARD THE WIND DRIFTS the snow, nought in a calm to one past [`DRIFTING_MPS`] (Overcast's smoothstep).
#[must_use]
pub fn drifting(wind_mps: f64) -> f64 {
    let t = ((wind_mps - CALM_MPS) / (DRIFTING_MPS - CALM_MPS)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// The floor the snow stops on: `w` × `h` cells of `cell` metres (x along the floor's first axis, y its second), one height a
/// cell (metres, row by row, row 0 first), and the floor's corner's place from the turned grid's regional origin, metres along
/// the same axes (whole cells from it, so a moved window keeps the grid).
#[derive(Clone, Copy, Debug)]
pub struct Floor<'a> {
    pub w: usize,
    pub h: usize,
    pub cell: [f64; 2],
    pub solid: &'a [f32],
    pub corner_m: [f64; 2],
}

impl Floor<'_> {
    /// The step from cell `a` to its neighbour `b` past which `b` is another surface (Overcast's `SAME_GROUND`, widened by the
    /// slope snow lies on across their distance).
    fn same(&self, (di, dj): (i64, i64)) -> f64 {
        let tan_lies = (1.0 - LIES_ON * LIES_ON).sqrt() / LIES_ON;
        SAME_GROUND_M + tan_lies * (di as f64 * self.cell[0]).hypot(dj as f64 * self.cell[1])
    }
}

/// ★ THE DRIFTS' DEPTH over the floor once all has settled, per cell (metres; nought where no drift reaches), in a wind along
/// `wind` (the floor's two axes; its length unread), the deepest `deepest_m` — the lee's and the bank's surface over the floor,
/// rounded off (Overcast's `bake` and `rounded`, the even layer and the scour left to [`depth_m`]).
#[must_use]
pub fn drift_m(floor: &Floor<'_>, wind: [f64; 2], deepest_m: f64) -> Vec<f32> {
    let n = floor.w * floor.h;
    let len = wind[0].hypot(wind[1]);
    if n == 0 || floor.solid.len() != n || len <= 0.0 {
        return vec![0.0; n];
    }
    let dir = [wind[0] / len, wind[1] / len];
    let lee = sweep(floor, dir, LEE_FILL, LEE_SLOPE, deepest_m);
    let bank = sweep(floor, [-dir[0], -dir[1]], WINDWARD_FILL, WINDWARD_SLOPE, deepest_m);
    let drift: Vec<f64> = (0..n)
        .map(|i| (lee[i].max(bank[i]) - f64::from(floor.solid[i])).min(deepest_m).max(0.0))
        .collect();
    rounded(floor, &drift)
}

/// ★ THE SNOW'S DEPTH on a cell (Overcast's target, `lerp(layer, max(layer·(1 − SCOUR), drift), k)`) at the law's snow:
/// `lying` the share of the even layer the law's snow fills (more than one where it lies deeper), `drift_m` the cell's
/// [`drift_m`], `k` the wind's [`drifting`]. Under the layer each cell holds its settled depth in the law's share of it (the
/// field's progress); past it the layer is the law's depth and the drifts full.
#[must_use]
pub fn depth_m(lying: f64, drift_m: f64, k: f64) -> f64 {
    let lying = lying.max(0.0);
    let layer = LAYER_M * lying.max(1.0);
    let fill = lying.min(1.0);
    let settled = layer + ((layer * (1.0 - SCOUR)).max(drift_m) - layer) * k;
    settled * fill
}

/// The snow surface a wind along `dir` drifts over the floor (Overcast's `_sweep`): each cell that stands over the lowest
/// ground beside it by another surface's step sheds `fill` of its height over that ground (`deepest` at most), falling `slope`
/// a metre along `dir` and [`SIDE_SLOPE`] a metre across it, each keeping the highest of what reaches it; blown on over a drop it
/// stands `deepest` at most over the ground under it. Worked on a grid turned to the wind, then read back.
fn sweep(floor: &Floor<'_>, dir: [f64; 2], fill: f64, slope: f64, deepest: f64) -> Vec<f64> {
    let (w, h) = (floor.w, floor.h);
    let solid = |i: usize, j: usize| f64::from(floor.solid[j * w + i]);
    let mut seeds = vec![NO_SEED; w * h];
    for j in 0..h {
        for i in 0..w {
            let g = solid(i, j);
            let mut foot = g;
            for nj in j.saturating_sub(1)..(j + 2).min(h) {
                for ni in i.saturating_sub(1)..(i + 2).min(w) {
                    let s = solid(ni, nj);
                    let step = floor.same((ni as i64 - i as i64, nj as i64 - j as i64));
                    if g - s > step {
                        foot = foot.min(s);
                    }
                }
            }
            if foot < g {
                seeds[j * w + i] = foot + ((g - foot) * fill).min(deepest);
            }
        }
    }
    // The turned grid: u along dir and v across it, in square cells `c`, from the regional origin (whole cells of it), covering
    // the floor; cell (a, b) is turned[b * nu + a], its middle at u0 + (a + 0.5) c, v0 + (b + 0.5) c.
    let c = floor.cell[0].min(floor.cell[1]);
    let across = [-dir[1], dir[0]];
    let dot = |p: [f64; 2], d: [f64; 2]| p[0] * d[0] + p[1] * d[1];
    let size = [w as f64 * floor.cell[0], h as f64 * floor.cell[1]];
    let corners = [[0.0, 0.0], [size[0], 0.0], [0.0, size[1]], size].map(|p| [p[0] + floor.corner_m[0], p[1] + floor.corner_m[1]]);
    let span = |d: [f64; 2]| {
        let lo = corners.iter().map(|p| dot(*p, d)).fold(f64::INFINITY, f64::min);
        let hi = corners.iter().map(|p| dot(*p, d)).fold(f64::NEG_INFINITY, f64::max);
        let lo = (lo / c).floor() * c;
        (lo, ((hi - lo) / c).ceil().max(1.0) as usize + 1)
    };
    let (u0, nu) = span(dir);
    let (v0, nv) = span(across);
    let mut turned = vec![NO_SEED; nu * nv];
    let mut ground = vec![f64::NEG_INFINITY; nu * nv];
    let floor_cell = |p: [f64; 2]| {
        let x = (p[0] - floor.corner_m[0]) / floor.cell[0];
        let y = (p[1] - floor.corner_m[1]) / floor.cell[1];
        (x.floor().clamp(0.0, (w - 1) as f64) as usize, y.floor().clamp(0.0, (h - 1) as f64) as usize)
    };
    // Each turned cell takes the floor cell under its middle (off the floor, the nearest), then each floor cell raises the
    // turned cell its middle is in, so a wall a cell thin has no gaps.
    for b in 0..nv {
        for a in 0..nu {
            let (u, v) = (u0 + (a as f64 + 0.5) * c, v0 + (b as f64 + 0.5) * c);
            let (i, j) = floor_cell([dir[0] * u + across[0] * v, dir[1] * u + across[1] * v]);
            turned[b * nu + a] = seeds[j * w + i];
            ground[b * nu + a] = solid(i, j);
        }
    }
    let middle = |i: usize, j: usize| {
        [
            (i as f64 + 0.5) * floor.cell[0] + floor.corner_m[0],
            (j as f64 + 0.5) * floor.cell[1] + floor.corner_m[1],
        ]
    };
    for j in 0..h {
        for i in 0..w {
            let q = middle(i, j);
            let a = (((dot(q, dir) - u0) / c).floor().max(0.0) as usize).min(nu - 1);
            let b = (((dot(q, across) - v0) / c).floor().max(0.0) as usize).min(nv - 1);
            let t = b * nu + a;
            turned[t] = turned[t].max(seeds[j * w + i]);
            ground[t] = ground[t].max(solid(i, j));
        }
    }
    // ★ A STEP ON (Overcast's: the surface falls `drop` and stands `deepest` at most over the ground under it). CHANGED WHERE
    // OUR RULES FORCE IT: on ground that keeps falling on one surface the drift's depth falls `drop` a step too, so a lee slope
    // steeper than the fall tapers the drift out instead of carrying it at the deepest down its whole length (Overcast's levels
    // are built ground; a mountain's lee slope loaded end to end was MEASURED at the snowy range, B407). On level ground, over a
    // wall or a drop, it is Overcast's step exactly.
    let same = floor.same((1, 0));
    let step_on = |from: usize, to: usize, drop: f64, turned: &[f64]| {
        let carried = (turned[from] - drop).min(ground[to] + deepest);
        if (ground[to] - ground[from]).abs() < same {
            carried.min(ground[to] + (turned[from] - ground[from]) - drop)
        } else {
            carried
        }
    };
    let side = SIDE_SLOPE * c;
    for a in 0..nu {
        for b in 1..nv {
            let t = b * nu + a;
            turned[t] = turned[t].max(step_on(t - nu, t, side, &turned));
        }
        for b in (0..nv - 1).rev() {
            let t = b * nu + a;
            turned[t] = turned[t].max(step_on(t + nu, t, side, &turned));
        }
    }
    let fall = slope * c;
    for b in 0..nv {
        for t in (b * nu + 1)..((b + 1) * nu) {
            turned[t] = turned[t].max(step_on(t - 1, t, fall, &turned));
        }
    }
    let mut surface = vec![NO_SEED; w * h];
    for j in 0..h {
        for i in 0..w {
            let q = middle(i, j);
            let fu = (dot(q, dir) - u0) / c - 0.5;
            let fv = (dot(q, across) - v0) / c - 0.5;
            let a = (fu.floor().max(0.0) as usize).min(nu.saturating_sub(2));
            let b = (fv.floor().max(0.0) as usize).min(nv.saturating_sub(2));
            let (tu, tv) = ((fu - a as f64).clamp(0.0, 1.0), (fv - b as f64).clamp(0.0, 1.0));
            let k = b * nu + a;
            // Blended between the four round it, leaving out any no drift reached.
            let (mut sum, mut weight) = (0.0, 0.0);
            for (t, wt) in [
                (k, (1.0 - tu) * (1.0 - tv)),
                (k + 1, tu * (1.0 - tv)),
                (k + nu, (1.0 - tu) * tv),
                (k + nu + 1, tu * tv),
            ] {
                if let Some(&v) = turned.get(t)
                    && v > NO_SEED * 0.5
                {
                    sum += v * wt;
                    weight += wt;
                }
            }
            if weight > 1.0e-6 {
                surface[j * w + i] = sum / weight;
            }
        }
    }
    surface
}

/// `depth` rounded off over each cell's own ground (Overcast's `rounded`): twice, each cell the mean of its neighbours on the
/// same ground, never across a wall or a drop.
fn rounded(floor: &Floor<'_>, depth: &[f64]) -> Vec<f32> {
    let (w, h) = (floor.w, floor.h);
    let mut out = depth.to_vec();
    for _ in 0..2 {
        let mut smooth = out.clone();
        for j in 0..h {
            for i in 0..w {
                let c = j * w + i;
                let (mut sum, mut count) = (0.0, 0.0);
                for nj in j.saturating_sub(1)..(j + 2).min(h) {
                    for ni in i.saturating_sub(1)..(i + 2).min(w) {
                        let o = nj * w + ni;
                        let step = floor.same((ni as i64 - i as i64, nj as i64 - j as i64));
                        if (f64::from(floor.solid[o]) - f64::from(floor.solid[c])).abs() < step {
                            sum += out[o];
                            count += 1.0;
                        }
                    }
                }
                smooth[c] = sum / count;
            }
        }
        out = smooth;
    }
    out.into_iter().map(|v| v as f32).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A flat floor `w` × `h` of half-metre cells with a wall `height` tall along the column `x`.
    fn walled(w: usize, h: usize, x: usize, height: f32) -> Vec<f32> {
        (0..w * h).map(|k| if k % w == x { height } else { 0.0 }).collect()
    }

    #[test]
    fn a_calm_leaves_the_even_layer_and_a_wind_scours_the_open() {
        assert_eq!(drifting(1.0), 0.0);
        assert_eq!(drifting(9.0), 1.0);
        assert!((drifting(5.0) - 0.5).abs() < 1.0e-12);
        assert!((depth_m(1.0, 0.0, 0.0) - LAYER_M).abs() < 1.0e-12);
        assert!((depth_m(1.0, 0.0, 1.0) - LAYER_M * (1.0 - SCOUR)).abs() < 1.0e-12);
        // The law's snow fills a tenth of the layer: a tenth of every depth.
        assert!((depth_m(0.1, 1.0, 1.0) - 0.1).abs() < 1.0e-12);
        // Deeper than the layer, the open holds the law's depth.
        assert!((depth_m(2.0, 0.0, 0.0) - 0.6).abs() < 1.0e-12);
    }

    #[test]
    fn a_wall_drifts_deepest_in_its_lee_and_banks_on_its_windward_side() {
        let (w, h) = (80, 20);
        let solid = walled(w, h, 30, 1.0);
        let floor = Floor { w, h, cell: [0.5, 0.5], solid: &solid, corner_m: [0.0, 0.0] };
        let d = drift_m(&floor, [10.0, 0.0], DEEPEST_M);
        let row = |i: usize| f64::from(d[10 * w + i]);
        // Against the wall downwind: most of its height (rounded off a little), falling away downwind.
        assert!(row(31) > 0.6 && row(31) < 0.86, "{}", row(31));
        assert!(row(33) < row(31) && row(33) > 0.4, "{}", row(33));
        assert!(row(43) < 0.05, "{}", row(43));
        // Upwind, a smaller bank close to the wall.
        assert!(row(29) > 0.1 && row(29) < row(31), "{}", row(29));
        assert!(row(25) < 0.05, "{}", row(25));
    }

    #[test]
    fn a_slope_snow_lies_on_is_no_wall() {
        let (w, h) = (60, 10);
        // A 30° slope rising along x: every cell stands 0.29 m over the one before it.
        let solid: Vec<f32> = (0..w * h).map(|k| (k % w) as f32 * 0.5 * 0.577).collect();
        let floor = Floor { w, h, cell: [0.5, 0.5], solid: &solid, corner_m: [0.0, 0.0] };
        let d = drift_m(&floor, [-10.0, 0.0], DEEPEST_M);
        assert!(d.iter().all(|v| *v == 0.0), "{:?}", d.iter().copied().fold(0.0f32, f32::max));
    }

    #[test]
    fn a_lee_slope_tapers_the_drift_out() {
        let (w, h) = (160, 10);
        // A wall 1 m tall at column 20, then the ground falling 20° downwind of it.
        let solid: Vec<f32> = (0..w * h)
            .map(|k| {
                let i = k % w;
                if i == 20 {
                    1.0
                } else if i > 20 {
                    -((i - 20) as f32) * 0.5 * 0.364
                } else {
                    0.0
                }
            })
            .collect();
        let floor = Floor { w, h, cell: [0.5, 0.5], solid: &solid, corner_m: [0.0, 0.0] };
        let d = drift_m(&floor, [10.0, 0.0], DEEPEST_M);
        let row = |i: usize| f64::from(d[5 * w + i]);
        assert!(row(22) > 0.4, "{}", row(22));
        // Overcast's level-ground run-out (0.85 m at a seventh a metre: 6 m) bounds it on the slope too.
        assert!(row(36) < 0.05, "{}", row(36));
        assert!(row(100) == 0.0, "{}", row(100));
    }

    #[test]
    fn a_window_moved_by_whole_cells_bakes_the_same_drifts() {
        let (w, h) = (120, 60);
        let big = walled(w, h, 70, 1.2);
        let wind = [7.0, 3.0];
        let whole = drift_m(&Floor { w, h, cell: [0.5, 0.5], solid: &big, corner_m: [0.0, 0.0] }, wind, DEEPEST_M);
        // The window 20 cells on: its own floor cut from the same ground.
        let (w2, off) = (100, 20);
        let cut: Vec<f32> = (0..w2 * h).map(|k| big[(k / w2) * w + k % w2 + off]).collect();
        let moved = drift_m(&Floor { w: w2, h, cell: [0.5, 0.5], solid: &cut, corner_m: [off as f64 * 0.5, 0.0] }, wind, DEEPEST_M);
        // Away from the windows' edges (the lee's reach), the same snow.
        for j in 10..h - 10 {
            for i in 40..w2 - 10 {
                let (a, b) = (whole[j * w + i + off], moved[j * w2 + i]);
                assert!((a - b).abs() < 1.0e-5, "{i} {j}: {a} {b}");
            }
        }
    }
}
