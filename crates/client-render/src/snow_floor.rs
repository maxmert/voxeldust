//! ★ OVERCAST'S SNOW FIELD AND ITS DRIFTS ON THE GROUND (rulings B405, B407; the bake `vd_client::snow_drift`, Overcast's
//! `overcast_snow_drift.gd`, `overcast_snow_field.gd`, `drift.gdshader`, MIT). Round the eye, a floor of half-metre cells
//! (Overcast's own bake cell) holds the height snow stops at: the drawn ground and the rocks on it. Overcast's bake drifts
//! the law's snow over it in the climate's wind at the eye. Each cell holds:
//! - the snow's share of the even layer, for the lighting's dusting: scoured in the open, full in the drifts;
//! - its rise, the drift's depth past the layer (Overcast's `field − layer`, the even layer drawn by the texture only).
//!
//! **CHANGED WHERE OUR RULES FORCE IT:**
//! - **The ground itself rises** by the rise, in every pass the ground draws (`ladder_fade.wesl`, its prepass and the
//!   relief's), in place of Overcast's separate drift mesh laid on the ground's faces. Our ground is one surface (B214): a
//!   drift is that ground's snow, with no mesh edge to float or gap, and the rocks it banks against stand in it.
//! - **The floor moves with the eye.** Overcast's is a level's fixed box. Here it is a window of [`FLOOR_CELLS`] cells a
//!   side, stepped by whole cells on a plane fixed to a rung-12 cell of the body ([`REGION_RUNG`]), faded over its margin.
//! - **The rocks' shape** on the floor is each rock's own box from its mesh, a dome over its footprint. Overcast raycasts
//!   colliders; ours have none yet (a MARKED stand-in).
//! - **The law's snow** fills the field (`snow_drift::depth_m`): the season's pack at each cell's height and the fresh snow,
//!   read back from the card at the eye (`clouds_march.wesl`'s rain here) at the cell's height. Overcast's clock is not used.
//!
//! **Buffer** (`drift` in `ladder_fade.wesl` and `ladder_fade_prepass.wesl`, the vendored lighting's binding 43): eight `vec4`
//! of header, then a `vec2` a cell (rise m, share), row by row:
//! - corner: the window's corner (render space), w one when drawn;
//! - u and v: the plane's axes (render space), w each a cell's metres;
//! - up: the plane's up (render space), w the cells a side;
//! - fade: x the margin's cells.

use std::sync::{Arc, Mutex, mpsc};

use bevy::prelude::{Local, Res};
use bevy::render::render_resource::{Buffer, BufferDescriptor, BufferUsages};
use bevy::render::renderer::{RenderDevice, RenderQueue};
use vd_client::snow_drift;
use vd_core::glam::{DQuat, DVec3};
use vd_core::pose::RealmId;

/// The floor's cells a side (Overcast's bake at half a metre: 128 m).
pub(crate) const FLOOR_CELLS: usize = 256;
/// A cell, metres (Overcast's `bake(cell := 0.5)`).
const CELL_M: f64 = 0.5;
/// The plane the floor stands on: the tangent plane at the centre of the rung-12 cell under the eye (4 km at a face's middle).
const REGION_RUNG: u8 = 12;
/// The window moves by this many cells (16 m), so a window keeps its cells between steps.
const STEP_CELLS: i64 = 32;
/// The margin over which the field fades into the law's own snow, cells (12 m: past the deepest drift's reach, 1.5 m over
/// Overcast's fall of a seventh).
const MARGIN_CELLS: f64 = 24.0;
/// The eye's height over the ground past which no floor is kept, m.
const FLOOR_ABOVE_M: f64 = 400.0;
/// A wind turned by this much (m/s) is baked again (Overcast's `_DRIFT_REBAKE`).
const REBAKE_MPS: f64 = 1.0;
/// The header's `vec4`s.
const HEADER_VEC4S: u64 = 8;
/// The buffer's bytes.
pub(crate) const BUFFER_BYTES: u64 = 16 * HEADER_VEC4S + 8 * (FLOOR_CELLS * FLOOR_CELLS) as u64;

/// The switch: `VD_SNOW_DRIFT=0` keeps no floor (the even layer, Overcast's calm, everywhere).
static DRIFT_ON: std::sync::LazyLock<bool> =
    std::sync::LazyLock::new(|| std::env::var("VD_SNOW_DRIFT").map_or(true, |v| v.trim() != "0"));

/// ★ THE WEATHER AT THE EYE as the clouds' prepare states it each frame (`clouds.rs`): the climate's wind (the body's frame,
/// m/s), the season's snow line (a radius from the body's centre, m, and the snow's depth a metre over it) and the fresh snow
/// read back from the card (its shares at the fresh map's four heights; the eye's height over the sea's level and its radius
/// when read).
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct WeatherHere {
    pub(crate) wind: DVec3,
    pub(crate) snow_line: Option<(f64, f64)>,
    pub(crate) fresh: Option<FreshHere>,
    pub(crate) storm: Option<StormHere>,
}

/// ★ THE STORM AT THE EYE read back from the card (ruling B407, the lightning): the rain there (mm/h), the land's share of the
/// place, the clouds' floor and their column's top over the sea's level and the eye's own height over it (m).
#[derive(Clone, Copy, Debug)]
pub(crate) struct StormHere {
    pub(crate) rain_mm_h: f64,
    pub(crate) land: f64,
    pub(crate) floor_m: f64,
    pub(crate) top_m: f64,
    pub(crate) eye_height_m: f64,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct FreshHere {
    pub(crate) share: [f32; 4],
    pub(crate) eye_height_m: f64,
    pub(crate) eye_radius_m: f64,
}

impl FreshHere {
    /// The fresh snow's share at a point `radius_m` from the body's centre (the lighting's `rain_fresh_snow`: the fresh map's
    /// heights 0, 1 500, 3 000 and 4 500 m over the sea's level, blended).
    fn at(&self, radius_m: f64) -> f64 {
        let f = self.share.map(f64::from);
        let h = ((self.eye_height_m + radius_m - self.eye_radius_m) / 1_500.0).clamp(0.0, 3.0);
        let mix = |a: f64, b: f64, t: f64| a + (b - a) * t.clamp(0.0, 1.0);
        mix(mix(mix(f[0], f[1], h), f[2], h - 1.0), f[3], h - 2.0).clamp(0.0, 1.0)
    }
}

pub(crate) static HERE: Mutex<WeatherHere> = Mutex::new(WeatherHere {
    wind: DVec3::ZERO,
    snow_line: None,
    fresh: None,
    storm: None,
});

/// The weather at the eye, as last stated.
pub(crate) fn here() -> WeatherHere {
    *HERE.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// One rock on the floor (`try_rocks`): its place (the body's frame), its turn and scale, and its mesh's box (its own frame).
#[derive(Clone, Copy, Debug)]
pub(crate) struct RockStamp {
    pub(crate) pos: DVec3,
    pub(crate) turn: DQuat,
    pub(crate) scale: f64,
    pub(crate) lo: [f32; 3],
    pub(crate) hi: [f32; 3],
}

/// The rocks round the eye (`try_rocks::place_rocks`), with their generation.
pub(crate) static ROCKS: Mutex<(u64, Vec<RockStamp>)> = Mutex::new((0, Vec::new()));

/// The buffer every ground material binds and the lighting reads, created once and zeroed (no floor: the header's corner w
/// nought).
pub(crate) fn drift_buffer(device: &RenderDevice) -> Buffer {
    BUFFER
        .get_or_init(|| {
            device.create_buffer(&BufferDescriptor {
                label: Some("vd snow drift"),
                size: BUFFER_BYTES,
                usage: BufferUsages::STORAGE | BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        })
        .clone()
}

static BUFFER: std::sync::OnceLock<Buffer> = std::sync::OnceLock::new();

/// The plane the floor stands on, and the window's first cell on it.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Window {
    realm: RealmId,
    origin: DVec3,
    u: DVec3,
    v: DVec3,
    up: DVec3,
    i0: i64,
    j0: i64,
}

impl Window {
    /// A point's place on the plane: (u, v) metres, its height over it.
    fn plane(&self, p: DVec3) -> (f64, f64, f64) {
        let q = p - self.origin;
        (q.dot(self.u), q.dot(self.v), q.dot(self.up))
    }
}

/// The floor baked: its window, the snow-stopping heights and the drifts (metres a cell), the wind's drifting share.
struct Baked {
    window: Window,
    solid: Vec<f32>,
    drift: Vec<f32>,
    k: f64,
}

/// A bake's inputs, to the worker.
struct Job {
    window: Window,
    body: Arc<vd_terrain::BodyDefinition>,
    cache: Arc<vd_client::artifact_book::ArtifactCache>,
    rocks: (u64, Vec<RockStamp>),
    wind: DVec3,
    eye_height: f64,
}

#[derive(Default)]
pub(crate) struct FloorState {
    baked: Option<Baked>,
    asked: Option<(Window, u64, DVec3)>,
    job: Option<mpsc::Receiver<Baked>>,
    /// The inputs of the cells' words last written (the bake's count, the season's line, the fresh snow), so a frame that
    /// changes nothing computes and writes nothing.
    written: u64,
    bakes: u64,
}

/// ★ THE FLOOR ROUND THE EYE: the window, a bake when it moved or the wind turned or the rocks changed, the cells' words from
/// the law's snow, the header every frame.
pub(crate) fn snow_floor(
    terrain: Res<crate::terrain::Terrain>,
    device: Option<Res<RenderDevice>>,
    queue: Option<Res<RenderQueue>>,
    mut state: Local<FloorState>,
) {
    let (Some(device), Some(queue)) = (device, queue) else {
        return;
    };
    let buffer = drift_buffer(&device);
    let off = |queue: &RenderQueue| queue.write_buffer(&buffer, 0, &[0u8; 16]);
    if !*DRIFT_ON {
        off(&queue);
        return;
    }
    let Some((realm, centre, facing)) = terrain.drawn_placements().find(|(realm, centre, facing)| {
        terrain.lane.body(*realm).is_some_and(|b| {
            (facing.inverse() * -*centre).length() - b.radius_m() < crate::try_trees::EYE_OVER_RADIUS_M
        })
    }) else {
        off(&queue);
        return;
    };
    let eye = facing.inverse() * -centre;
    let (Some(body), Some(cache)) = (terrain.lane.body(realm), terrain.lane.artifact(realm)) else {
        off(&queue);
        return;
    };
    let ground = vd_client::chunks::drawn_field_m(body, Some(cache), eye.normalize().to_array(), 0).unwrap_or(body.radius_m());
    if eye.length() - ground > FLOOR_ABOVE_M {
        off(&queue);
        return;
    }
    let here = here();
    let window = window_at(body, realm, eye);
    // A finished bake.
    if let Some(rx) = &state.job
        && let Ok(baked) = rx.try_recv()
    {
        state.baked = Some(baked);
        state.job = None;
        state.bakes += 1;
    }
    // A bake when the window moved, the wind turned or the rocks changed (one at a time).
    let rocks = ROCKS.lock().unwrap_or_else(std::sync::PoisonError::into_inner).clone();
    let wind = here.wind - eye.normalize() * here.wind.dot(eye.normalize());
    let stale = state
        .asked
        .is_none_or(|(w, made, asked_wind)| w != window || made != rocks.0 || (asked_wind - wind).length() > REBAKE_MPS);
    if stale && state.job.is_none() {
        let (tx, rx) = mpsc::channel();
        let job = Job {
            window,
            body: Arc::clone(body),
            cache: Arc::clone(cache),
            rocks: rocks.clone(),
            wind,
            eye_height: window.plane(eye.normalize() * ground).2,
        };
        state.asked = Some((window, rocks.0, wind));
        state.job = Some(rx);
        std::thread::Builder::new()
            .name("vd snow floor".into())
            .spawn(move || {
                let _ = tx.send(bake(&job));
            })
            .ok();
    }
    let state = &mut *state;
    let Some(baked) = &state.baked else {
        off(&queue);
        return;
    };
    if baked.window.realm != realm {
        off(&queue);
        return;
    }
    // The cells' words from the law's snow at each cell's height, when the bake or the law's snow changed.
    let w = &baked.window;
    let n = FLOOR_CELLS;
    let sig = {
        use std::hash::{Hash, Hasher};
        let mut h = std::hash::DefaultHasher::new();
        state.bakes.hash(&mut h);
        here.snow_line.map(|(a, b)| (a.to_bits(), b.to_bits())).hash(&mut h);
        here.fresh.map(|f| (f.share.map(f32::to_bits), f.eye_height_m.to_bits())).hash(&mut h);
        h.finish() | 1
    };
    let mut words = Vec::new();
    if sig != state.written {
    words.reserve(n * n * 8);
    for j in 0..n {
        for i in 0..n {
            let k = j * n + i;
            let h = f64::from(baked.solid[k]);
            let (u, v) = (((w.i0 + i as i64) as f64 + 0.5) * CELL_M, ((w.j0 + j as i64) as f64 + 0.5) * CELL_M);
            let radius = (w.origin + w.u * u + w.v * v + w.up * h).length();
            let season = here
                .snow_line
                .map_or(0.0, |(line, gain)| (gain * (radius - line) / snow_drift::LAYER_M).clamp(0.0, 1.0));
            let fresh = here.fresh.map_or(0.0, |f| f.at(radius));
            let lying = season.max(fresh);
            let depth = snow_drift::depth_m(lying, f64::from(baked.drift[k]), baked.k);
            let layer = snow_drift::LAYER_M * lying;
            let rise = (depth - layer.max(snow_drift::LAYER_M)).max(0.0);
            let share = (depth / snow_drift::LAYER_M).clamp(0.0, 1.0);
            words.extend_from_slice(&(rise as f32).to_le_bytes());
            words.extend_from_slice(&(share as f32).to_le_bytes());
        }
    }
    }
    if sig != state.written {
        queue.write_buffer(&buffer, 16 * HEADER_VEC4S, &words);
        state.written = sig;
        if std::env::var("VD_WEATHER_LOG").is_ok_and(|v| v.trim() == "1") {
            let floats: Vec<f32> = words.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
            let rise = floats.iter().step_by(2).fold(0.0f32, |m, v| m.max(*v));
            let risen = floats.iter().step_by(2).filter(|v| **v > 0.02).count();
            let share = floats.iter().skip(1).step_by(2).sum::<f32>() / (n * n) as f32;
            let drift = baked.drift.iter().fold(0.0f32, |m, v| m.max(*v));
            let raised = baked.solid.iter().zip(&baked.drift).filter(|(_, d)| **d > 0.0).count();
            eprintln!(
                "SNOW_FLOOR k {:.2} drift max {drift:.2} m cells {raised} rise max {rise:.2} m cells {risen} share mean {share:.3} \
                 rocks {} fresh {:?} line {:?}",
                baked.k,
                rocks.1.len(),
                here.fresh.map(|f| f.share),
                here.snow_line,
            );
        }
    }
    // The header: the window's corner and the plane's axes in this frame's render space.
    let to_render = |p: DVec3| (centre + facing * p).as_vec3();
    let corner = to_render(w.origin + w.u * (w.i0 as f64 * CELL_M) + w.v * (w.j0 as f64 * CELL_M));
    let axis = |a: DVec3| (facing * a).as_vec3();
    let mut header = Vec::with_capacity(16 * HEADER_VEC4S as usize);
    for word in [
        [corner.x, corner.y, corner.z, 1.0],
        { let a = axis(w.u); [a.x, a.y, a.z, CELL_M as f32] },
        { let a = axis(w.v); [a.x, a.y, a.z, CELL_M as f32] },
        { let a = axis(w.up); [a.x, a.y, a.z, n as f32] },
        [MARGIN_CELLS as f32, baked.k as f32, 0.0, 0.0],
        [0.0; 4],
        [0.0; 4],
        [0.0; 4],
    ] {
        for f in word {
            header.extend_from_slice(&f.to_le_bytes());
        }
    }
    queue.write_buffer(&buffer, 0, &header);
}

/// The window round the eye: the plane at the rung-12 cell's centre under it, the window's first cell stepped by whole steps.
fn window_at(body: &vd_terrain::BodyDefinition, realm: RealmId, eye: DVec3) -> Window {
    let d = eye.normalize().to_array();
    let face = vd_seed::bend::face_of(d);
    let (t, s) = vd_seed::bend::face_coords(face, d);
    let n = f64::from(body.ladder().cells_per_edge(REGION_RUNG).max(1));
    let cell = |c: f64| (((vd_seed::bend::unbend(c) + 1.0) / 2.0 * n).floor().clamp(0.0, n - 1.0) + 0.5) / n * 2.0 - 1.0;
    let (tc, sc) = (cell(t), cell(s));
    let up = DVec3::from_array(vd_seed::bend::direction(face, tc, sc));
    let eps = 1.0e-6;
    let along = DVec3::from_array(vd_seed::bend::direction(face, tc + eps, sc))
        - DVec3::from_array(vd_seed::bend::direction(face, tc - eps, sc));
    let u = (along - up * along.dot(up)).normalize();
    let v = up.cross(u);
    let origin = up * body.radius_m();
    let q = eye - origin;
    let step = |x: f64| ((x / CELL_M / STEP_CELLS as f64).round() as i64) * STEP_CELLS - (FLOOR_CELLS as i64) / 2;
    Window { realm, origin, u, v, up, i0: step(q.dot(u)), j0: step(q.dot(v)) }
}

/// ★ THE BAKE (a worker's): the ground under each cell (the drawn ground between its rung-0 cells), the rocks over it, then
/// Overcast's drifts in the wind.
fn bake(job: &Job) -> Baked {
    let started = std::time::Instant::now();
    let w = job.window;
    let n = FLOOR_CELLS;
    let body = &*job.body;
    let n0 = f64::from(body.ladder().cells_per_edge(0));
    // The rung-0 field read once for the bake (the drawn ground's own, as `drawn_field_m` reads it a call at a time).
    let field = body.macro_lattice().and_then(|lattice| job.cache.field_at_rung(&lattice, 0));
    let ground_of = |d: [f64; 3]| match &field {
        Some(f) => vd_terrain::height::height_field_m(body, &**f, d, 0)
            .or_else(|| vd_client::chunks::drawn_field_m(body, Some(&job.cache), d, 0)),
        None => vd_client::chunks::drawn_field_m(body, Some(&job.cache), d, 0),
    };
    let mut rung0: std::collections::HashMap<(u8, i64, i64), Option<f64>> = std::collections::HashMap::new();
    let mut solid = vec![0.0f32; n * n];
    for j in 0..n {
        for i in 0..n {
            let (u, v) = (((w.i0 + i as i64) as f64 + 0.5) * CELL_M, ((w.j0 + j as i64) as f64 + 0.5) * CELL_M);
            // The point whose own place on the plane is (u, v), the ground's height there taken first at the eye's.
            let mut h = job.eye_height;
            let mut g = None;
            for _ in 0..2 {
                let dir = (w.origin + w.u * u + w.v * v + w.up * h).normalize();
                g = ground_between(&ground_of, dir, n0, &mut rung0).map(|r| dir * r);
                if let Some(p) = g {
                    h = w.plane(p).2;
                }
            }
            solid[j * n + i] = if g.is_some() { h as f32 } else { f32::NAN };
        }
    }
    // Cells off the drawn ground take their neighbours' (the floor ends no wall).
    let mean = {
        let held: Vec<f32> = solid.iter().copied().filter(|v| v.is_finite()).collect();
        if held.is_empty() { 0.0 } else { held.iter().sum::<f32>() / held.len() as f32 }
    };
    for s in &mut solid {
        if !s.is_finite() {
            *s = mean;
        }
    }
    let ground = solid.clone();
    for rock in &job.rocks.1 {
        stamp(&w, rock, &ground, &mut solid);
    }
    let speed = job.wind.length();
    let k = snow_drift::drifting(speed);
    let drift = if k > 0.0 {
        let floor = snow_drift::Floor {
            w: n,
            h: n,
            cell: [CELL_M, CELL_M],
            solid: &solid,
            corner_m: [w.i0 as f64 * CELL_M, w.j0 as f64 * CELL_M],
        };
        snow_drift::drift_m(&floor, [job.wind.dot(w.u), job.wind.dot(w.v)], snow_drift::DEEPEST_M)
    } else {
        vec![0.0; n * n]
    };
    if std::env::var("VD_WEATHER_LOG").is_ok_and(|v| v.trim() == "1") {
        eprintln!(
            "SNOW_FLOOR_BAKE {:.0} ms ground cells {} rocks {} k {k:.2}",
            started.elapsed().as_secs_f64() * 1000.0,
            rung0.len(),
            job.rocks.1.len()
        );
    }
    Baked { window: w, solid, drift, k }
}

/// The drawn ground's radius along `dir`: its four rung-0 cells blended as the mesh draws them (`drawn_between_m`), each cell
/// read once.
fn ground_between(
    ground_of: &dyn Fn([f64; 3]) -> Option<f64>,
    dir: DVec3,
    n0: f64,
    held: &mut std::collections::HashMap<(u8, i64, i64), Option<f64>>,
) -> Option<f64> {
    let d = dir.to_array();
    let face = vd_seed::bend::face_of(d);
    let (t, s) = vd_seed::bend::face_coords(face, d);
    let (cu, cv) = ((vd_seed::bend::unbend(t) + 1.0) / 2.0 * n0 - 0.5, (vd_seed::bend::unbend(s) + 1.0) / 2.0 * n0 - 0.5);
    let (i, j) = (cu.floor().clamp(0.0, n0 - 2.0), cv.floor().clamp(0.0, n0 - 2.0));
    let (a, b) = ((cu - i).clamp(0.0, 1.0), (cv - j).clamp(0.0, 1.0));
    let mut at = |di: f64, dj: f64| {
        let key = (face.index(), (i + di) as i64, (j + dj) as i64);
        *held.entry(key).or_insert_with(|| {
            let dd = vd_seed::bend::direction(face, (i + di + 0.5) / n0 * 2.0 - 1.0, (j + dj + 0.5) / n0 * 2.0 - 1.0);
            ground_of(dd)
        })
    };
    Some(
        at(0.0, 0.0)? * (1.0 - a) * (1.0 - b)
            + at(1.0, 0.0)? * a * (1.0 - b)
            + at(0.0, 1.0)? * (1.0 - a) * b
            + at(1.0, 1.0)? * a * b,
    )
}

/// ★ A ROCK ON THE FLOOR: a dome over its mesh's footprint (an ellipse on its box's two level axes), as tall as its box's top.
fn stamp(w: &Window, rock: &RockStamp, ground: &[f32], solid: &mut [f32]) {
    let n = FLOOR_CELLS;
    let lo = DVec3::new(f64::from(rock.lo[0]), f64::from(rock.lo[1]), f64::from(rock.lo[2])) * rock.scale;
    let hi = DVec3::new(f64::from(rock.hi[0]), f64::from(rock.hi[1]), f64::from(rock.hi[2])) * rock.scale;
    let mid = (lo + hi) * 0.5;
    let centre = rock.pos + rock.turn * DVec3::new(mid.x, 0.0, mid.z);
    let top = rock.pos + rock.turn * DVec3::new(mid.x, hi.y, mid.z);
    let (cu, cv, _) = w.plane(centre);
    let h_top = w.plane(top).2;
    let ax = rock.turn * DVec3::X;
    let az = rock.turn * DVec3::Z;
    let (ex, ez) = (((hi.x - lo.x) * 0.5).max(1.0e-3), ((hi.z - lo.z) * 0.5).max(1.0e-3));
    let reach = ex.max(ez);
    let cell = |x: f64, first: i64| (x / CELL_M - 0.5).round() as i64 - first;
    let (ci, cj) = (cell(cu, w.i0), cell(cv, w.j0));
    if ci < 0 || cj < 0 || ci >= n as i64 || cj >= n as i64 {
        return;
    }
    let base = f64::from(ground[cj as usize * n + ci as usize]);
    if h_top <= base {
        return;
    }
    let r_cells = (reach / CELL_M).ceil() as i64 + 1;
    for dj in -r_cells..=r_cells {
        for di in -r_cells..=r_cells {
            let (i, j) = (ci + di, cj + dj);
            if i < 0 || j < 0 || i >= n as i64 || j >= n as i64 {
                continue;
            }
            let (u, v) = (((w.i0 + i) as f64 + 0.5) * CELL_M, ((w.j0 + j) as f64 + 0.5) * CELL_M);
            let p = w.origin + w.u * u + w.v * v + w.up * base;
            let q = p - centre;
            let (x, z) = (q.dot(ax) / ex, q.dot(az) / ez);
            let r2 = x * x + z * z;
            if r2 >= 1.0 {
                continue;
            }
            let k = j as usize * n + i as usize;
            let dome = base + (h_top - base) * (1.0 - r2).sqrt();
            solid[k] = solid[k].max(dome as f32);
        }
    }
}
