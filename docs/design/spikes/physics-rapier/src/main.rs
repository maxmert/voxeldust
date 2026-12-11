//! SPIKE (ruling PH8; the physics design §15, `docs/investigation/2026-12-11/physics_design.md`).
//!
//! A bench only. It changes no game code. It measures `rapier3d-f64 =0.36.1` against the questions
//! K1–K8 of the design, with the pass numbers that the design stated before the run.
//!
//! The ground is the recipe's own relief (`sample_box(body, None, key)`), not the solved ground.
//!
//! ```text
//! cargo run --release -- all          # every question
//! cargo run --release -- k2           # one question: k2 k3 k4 k6 k7 k8 clamps lone
//! cargo run --release -- k4m          # K4 on a mesh alone (the friction variants read the variables below)
//! cargo run --release -- k7f          # the face's size and a hull of pieces (SPIKE_SHIFT_Y, SPIKE_SHIFT_Z in metres)
//! cargo run --release -- x4           # the numerics reviewer's friction runs (X4_ONLY selects a part)
//! cargo run --release -- x7           # the numerics reviewer's depth measure for a fast body (also x7t)
//! ```
//!
//! Since the reviews of Revision 2 the engine's `enhanced-determinism` feature is OFF by default
//! (`--features engine-determinism` turns it on). `RESULTS.md` says how each results file was made.
//!
//! Variables: `SPIKE_CLUSTERING=off`; solver variants `SPIKE_PGS`, `SPIKE_STAB`, `SPIKE_SUBSTEPS` (counts),
//! `SPIKE_FRICTION_BIAS=1`, `SPIKE_RECYCLING=off`, `SPIKE_COULOMB=1`.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicIsize, Ordering};
use std::time::Instant;

use rapier3d_f64::parry::query::RayCast;
use rapier3d_f64::parry::shape::TriMesh;
use rapier3d_f64::prelude::*;
use vd_seed::bend::Face;
use vd_terrain::chunk::ChunkKey;
use vd_terrain::{BodyDefinition, CHUNK_EDGE, VERTEX_QUANTUM};

// ------------------------------------------------------------------------------------------------
// The byte counter: every allocation of the process.
// ------------------------------------------------------------------------------------------------

struct Counting;
static LIVE: AtomicIsize = AtomicIsize::new(0);

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        LIVE.fetch_add(l.size() as isize, Ordering::Relaxed);
        unsafe { System.alloc(l) }
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        LIVE.fetch_sub(l.size() as isize, Ordering::Relaxed);
        unsafe { System.dealloc(p, l) }
    }
    unsafe fn realloc(&self, p: *mut u8, l: Layout, new: usize) -> *mut u8 {
        LIVE.fetch_add(new as isize - l.size() as isize, Ordering::Relaxed);
        unsafe { System.realloc(p, l, new) }
    }
}

#[global_allocator]
static ALLOC: Counting = Counting;

fn live() -> isize {
    LIVE.load(Ordering::Relaxed)
}

// ------------------------------------------------------------------------------------------------
// The home planet's numbers (the design §13) and the tick.
// ------------------------------------------------------------------------------------------------

type V = Vector;

/// The game's tick.
const DT: f64 = 0.02;
/// The home planet's surface gravity (its charter).
const G0: f64 = 9.818;
/// The home planet's radius (from its escape speed, the design §4.1).
const R_HOME: f64 = 6_371_200.0;
const GM: f64 = G0 * R_HOME * R_HOME;
/// Byerlee's rock friction at low stress (ruling B144).
const MU: f64 = 0.85;

/// The record's grids (the design §3.3).
const POS_GRID: f64 = 1e-6; // µm
const VEL_GRID: f64 = 1e-9; // nm/s
const ROT_GRID: f64 = 1.0 / (1u64 << 30) as f64; // 2^-30 for each quaternion component
const SPIN_GRID: f64 = 1e-12; // prad/s

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

fn pct(v: &[f64], p: f64) -> f64 {
    let mut s = v.to_vec();
    s.sort_by(|a, b| a.partial_cmp(b).unwrap());
    if s.is_empty() {
        return 0.0;
    }
    s[((s.len() - 1) as f64 * p).round() as usize]
}

fn load_average() -> String {
    std::process::Command::new("sysctl")
        .args(["-n", "vm.loadavg"])
        .output()
        .ok()
        .and_then(|o| String::from_utf8(o.stdout).ok())
        .map_or_else(|| "unknown".to_string(), |s| s.trim().to_string())
}

// ------------------------------------------------------------------------------------------------
// The world's field and how its forces enter the engine.
// ------------------------------------------------------------------------------------------------

#[derive(Clone, Copy)]
enum Field {
    /// The planet's pull toward `centre` (engine coordinates).
    Radial { centre: V },
    /// One acceleration everywhere (the synthetic flat scenes).
    Uniform(V),
}

impl Field {
    fn at(&self, p: V) -> V {
        match *self {
            Field::Radial { centre } => {
                let d = p - centre;
                let r2 = d.length_squared();
                -d * (GM / (r2 * r2.sqrt()))
            }
            Field::Uniform(a) => a,
        }
    }
}

/// How the world's forces enter the engine (the design §5.2).
#[derive(Clone, Copy, PartialEq, Debug)]
enum Entry {
    /// (a) Our code changes the velocity before the engine's step.
    Kick,
    /// (b) The engine receives a force for the tick.
    Force,
}

#[derive(Clone, Copy)]
struct Tune {
    entry: Entry,
    coulomb: bool,
    substeps: usize,
}

const KICK: Tune = Tune { entry: Entry::Kick, coulomb: false, substeps: 4 };
const FORCE: Tune = Tune { entry: Entry::Force, coulomb: false, substeps: 4 };
/// K4's result: the force entry with the engine's default friction model is the one that passes.
const MAIN: Tune = FORCE;

fn new_world(t: Tune) -> PhysicsWorld {
    let mut w = PhysicsWorld::default();
    w.gravity = V::ZERO;
    let ip = &mut w.integration_parameters;
    ip.dt = DT;
    // The engine's default clamps a body's speed to 400 m/s. Ruling M-D forbids a clamp.
    ip.normalized_max_linear_velocity = f64::MAX;
    ip.num_solver_iterations = t.substeps;
    ip.friction_model = if t.coulomb { FrictionModel::Coulomb } else { FrictionModel::Simplified };
    // The whole bench runs a second time with the engine's contact clustering off (K7e and K3
    // found that it disturbs a body at rest on a mesh).
    if clustering_off() {
        ip.contact_clustering = false;
    }
    // Scratch-only overrides for the friction question (a solver setting against the low friction
    // that a mesh shows with the clustering off).
    let env_n = |k: &str| std::env::var(k).ok().and_then(|v| v.parse::<usize>().ok());
    if let Some(n) = env_n("SPIKE_PGS") {
        ip.num_internal_pgs_iterations = n;
    }
    if let Some(n) = env_n("SPIKE_STAB") {
        ip.num_internal_stabilization_iterations = n;
    }
    if let Some(n) = env_n("SPIKE_SUBSTEPS") {
        ip.num_solver_iterations = n;
    }
    if std::env::var("SPIKE_FRICTION_BIAS").as_deref() == Ok("1") {
        ip.friction_in_bias_pass = true;
    }
    if std::env::var("SPIKE_RECYCLING").as_deref() == Ok("off") {
        ip.contact_recycling = false;
    }
    if std::env::var("SPIKE_COULOMB").as_deref() == Ok("1") {
        ip.friction_model = FrictionModel::Coulomb;
    }
    w
}

fn clustering_off() -> bool {
    std::env::var("SPIKE_CLUSTERING").as_deref() == Ok("off")
}

fn awake_dynamic(world: &PhysicsWorld) -> Vec<RigidBodyHandle> {
    world
        .bodies
        .iter()
        .filter(|(_, b)| b.body_type() == RigidBodyType::Dynamic && !b.is_sleeping())
        .map(|(h, _)| h)
        .collect()
}

/// The world's forces for one tick, on every awake body.
fn world_forces(world: &mut PhysicsWorld, entry: Entry, field: &Field) {
    for h in awake_dynamic(world) {
        let b = &mut world.bodies[h];
        let a = field.at(b.translation());
        match entry {
            Entry::Kick => {
                let v = b.linvel() + a * DT;
                b.set_linvel(v, false);
            }
            Entry::Force => {
                b.reset_forces(false);
                let m = b.mass();
                b.add_force(a * m, false);
            }
        }
    }
}

// ------------------------------------------------------------------------------------------------
// Our record of a body, and its rounding to the record's grids.
// ------------------------------------------------------------------------------------------------

#[derive(Clone, Copy, Debug)]
struct State {
    p: V,
    q: Rotation,
    v: V,
    w: V,
}

fn read_state(b: &RigidBody) -> State {
    State { p: b.translation(), q: *b.rotation(), v: b.linvel(), w: b.angvel() }
}

fn cells(x: f64, grid: f64) -> i64 {
    (x / grid).round() as i64
}

/// The record's integers: 3 place, 4 facing, 3 velocity, 3 spin.
fn record_ints(s: &State) -> [i64; 13] {
    [
        cells(s.p.x, POS_GRID),
        cells(s.p.y, POS_GRID),
        cells(s.p.z, POS_GRID),
        cells(s.q.x, ROT_GRID),
        cells(s.q.y, ROT_GRID),
        cells(s.q.z, ROT_GRID),
        cells(s.q.w, ROT_GRID),
        cells(s.v.x, VEL_GRID),
        cells(s.v.y, VEL_GRID),
        cells(s.v.z, VEL_GRID),
        cells(s.w.x, SPIN_GRID),
        cells(s.w.y, SPIN_GRID),
        cells(s.w.z, SPIN_GRID),
    ]
}

/// The state that a host reads back from the record's integers.
fn round_state(s: &State) -> State {
    let i = record_ints(s);
    let f = |k: usize, g: f64| i[k] as f64 * g;
    State {
        p: V::new(f(0, POS_GRID), f(1, POS_GRID), f(2, POS_GRID)),
        q: Rotation::from_xyzw(f(3, ROT_GRID), f(4, ROT_GRID), f(5, ROT_GRID), f(6, ROT_GRID))
            .normalize(),
        v: V::new(f(7, VEL_GRID), f(8, VEL_GRID), f(9, VEL_GRID)),
        w: V::new(f(10, SPIN_GRID), f(11, SPIN_GRID), f(12, SPIN_GRID)),
    }
}

struct Fnv(u64);

impl Fnv {
    fn new() -> Self {
        Self(0xcbf2_9ce4_8422_2325)
    }
    fn u64(&mut self, x: u64) {
        for b in x.to_le_bytes() {
            self.0 ^= u64::from(b);
            self.0 = self.0.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    fn state_bits(&mut self, s: &State) {
        for x in [s.p.x, s.p.y, s.p.z, s.q.x, s.q.y, s.q.z, s.q.w, s.v.x, s.v.y, s.v.z, s.w.x, s.w.y, s.w.z]
        {
            self.u64(x.to_bits());
        }
    }
    fn record(&mut self, s: &State) {
        for i in record_ints(s) {
            self.u64(i as u64);
        }
    }
}

// ------------------------------------------------------------------------------------------------
// Bodies.
// ------------------------------------------------------------------------------------------------

#[derive(Clone, Copy)]
enum Shape {
    /// Half extents: local X is "up" in the scenes.
    Box([f64; 3]),
    /// Half height and radius; the axis is local X.
    CapsuleX(f64, f64),
    Ball(f64),
}

#[derive(Clone, Copy)]
struct Def {
    shape: Shape,
    mass: f64,
    friction: f64,
    lock_rot: bool,
    can_sleep: bool,
    ccd: bool,
}

/// A 1 m crate of 100 kg.
const CRATE: Def = Def {
    shape: Shape::Box([0.5, 0.5, 0.5]),
    mass: 100.0,
    friction: MU,
    lock_rot: false,
    can_sleep: true,
    ccd: false,
};
/// A hull's bound box: 8 m high, 30 m long, 20 m wide, 200 t.
const HULL: Def = Def {
    shape: Shape::Box([4.0, 15.0, 10.0]),
    mass: 200_000.0,
    friction: MU,
    lock_rot: false,
    can_sleep: true,
    ccd: false,
};
/// A walker's capsule: 1.8 m tall, 0.4 m radius, 90 kg, held upright.
const WALKER: Def = Def {
    shape: Shape::CapsuleX(0.5, 0.4),
    mass: 90.0,
    friction: MU,
    lock_rot: true,
    can_sleep: true,
    ccd: false,
};

fn bound_radius(d: &Def) -> f64 {
    match d.shape {
        Shape::Box(h) => (h[0] * h[0] + h[1] * h[1] + h[2] * h[2]).sqrt(),
        Shape::CapsuleX(hh, r) => hh + r,
        Shape::Ball(r) => r,
    }
}

fn insert(world: &mut PhysicsWorld, d: &Def, s: &State, sleeping: bool) -> RigidBodyHandle {
    let mut rb = RigidBodyBuilder::dynamic()
        .pose(Pose::from_parts(s.p, s.q))
        .linvel(s.v)
        .angvel(s.w)
        .can_sleep(d.can_sleep)
        .sleeping(sleeping)
        // The engine's default clamps a body's spin to (pi/4)/dt = 39.27 rad/s. Ruling M-D forbids a clamp.
        .allow_fast_rotation(true)
        .ccd_enabled(d.ccd);
    if d.lock_rot {
        rb = rb.lock_rotations();
    }
    let co = match d.shape {
        Shape::Box(h) => ColliderBuilder::cuboid(h[0], h[1], h[2]),
        Shape::CapsuleX(hh, r) => ColliderBuilder::capsule_x(hh, r),
        Shape::Ball(r) => ColliderBuilder::ball(r),
    }
    .mass(d.mass)
    .friction(d.friction)
    .restitution(0.0);
    world.insert(rb, co).0
}

/// A fixed slab whose top face passes through `p0`; its normal is `rot * X`.
fn add_slab(world: &mut PhysicsWorld, p0: V, rot: Rotation, friction: f64) {
    let n = rot * V::X;
    world.insert_collider(
        ColliderBuilder::cuboid(0.5, 2_000.0, 2_000.0)
            .position(Pose::from_parts(p0 - n * 0.5, rot))
            .friction(friction)
            .restitution(0.0),
        None,
    );
}

// ------------------------------------------------------------------------------------------------
// K4 and K5: a box on a tilted plane; the frame at the planet's centre and at the box.
// ------------------------------------------------------------------------------------------------

struct Incline {
    slide_m: f64,
    a_slide: f64,
    v_rest: f64,
    pen_mm: f64,
    slept_at: Option<usize>,
}

/// A box on a plane that is tilted by `theta` from the level. `centre` is the planet's centre in
/// engine coordinates, so the scene stands at `centre + R·X`.
fn incline(tune: Tune, centre: V, theta_deg: f64, def: &Def, secs: f64, mesh: bool) -> Incline {
    let th = theta_deg.to_radians();
    let p0 = centre + V::X * R_HOME;
    let rot = Rotation::from_rotation_z(th);
    let n = rot * V::X;
    let t = rot * V::Y; // the downhill direction under a pull along −X
    let field = Field::Radial { centre };
    let Shape::Box(half) = def.shape else { panic!("the incline takes a box") };
    let mut w = new_world(tune);
    if mesh {
        // A flat mesh of 1 m cells, tilted as the slab is: the game's ground is always a mesh.
        let (v, t) = flat_grid(-30.0, 280);
        let verts: Vec<V> = v.iter().map(|q| p0 + rot * *q).collect();
        w.insert_collider(mesh_collider(&verts, &t, p0, TriMeshFlags::FIX_INTERNAL_EDGES), None);
    } else {
        add_slab(&mut w, p0, rot, MU);
    }
    // On the mesh the box stands off the grid's lines (0.37 m along the slope, 0.29 m across), so
    // that its edges do not lie on the mesh's edges.
    let start = if mesh { p0 + n * half[0] + t * 0.37 + V::Z * 0.29 } else { p0 + n * half[0] };
    let h = insert(&mut w, def, &State { p: start, q: rot, v: V::ZERO, w: V::ZERO }, false);
    let ticks = (secs / DT).round() as usize;
    let mut v_rest: f64 = 0.0;
    let mut slept_at = None;
    let (mut vt_mid, mut vt_end) = (0.0, 0.0);
    for i in 0..ticks {
        world_forces(&mut w, tune.entry, &field);
        w.step();
        let b = &w.bodies[h];
        if i >= ticks / 2 {
            v_rest = v_rest.max(b.linvel().length());
        }
        if i + 1 == ticks / 2 {
            vt_mid = b.linvel().dot(t);
        }
        if i + 1 == ticks {
            vt_end = b.linvel().dot(t);
        }
        if slept_at.is_none() && b.is_sleeping() {
            slept_at = Some(i);
        }
    }
    let b = &w.bodies[h];
    Incline {
        slide_m: (b.translation() - start).dot(t),
        a_slide: (vt_end - vt_mid) / ((ticks - ticks / 2) as f64 * DT),
        v_rest,
        pen_mm: ((b.translation() - p0).dot(n) - half[0]) * 1e3,
        slept_at,
    }
}

fn k4(centre: V, frame: &str) {
    println!("\n== K4/K5: a box on a tilted plane. The engine's frame: {frame}");
    println!(
        "   known answers: holds under atan(0.85) = {:.2} deg; sliding acceleration g(sin - mu cos)",
        MU.atan().to_degrees()
    );
    let awake = |d: &Def| Def { can_sleep: false, ..*d };
    for (name, def) in [("crate 1 m, 100 kg", CRATE), ("hull 20x8x30 m, 200 t", HULL)] {
        for entry in [Entry::Kick, Entry::Force] {
            for coulomb in [false, true] {
                let tune = Tune { entry, coulomb, substeps: 4 };
                let label =
                    format!("{name} | {entry:?} | {}", if coulomb { "Coulomb" } else { "Simplified" });
                // The angle where it starts to slide: 5 cm in 10 s.
                let mut slides_at = None;
                let mut a = 390;
                while a <= 420 {
                    let r = incline(tune, centre, f64::from(a) / 10.0, &awake(&def), 10.0, false);
                    if r.slide_m > 0.05 {
                        slides_at = Some(f64::from(a) / 10.0);
                        break;
                    }
                    a += 1;
                }
                let slides =
                    slides_at.map_or_else(|| "no slide to 42.0".to_string(), |x| format!("{x:.1}"));
                // The sliding acceleration.
                let mut acc = String::new();
                for th in [42.0_f64, 45.0, 60.0] {
                    let r = incline(tune, centre, th, &awake(&def), 10.0, false);
                    let want = G0 * (th.to_radians().sin() - MU * th.to_radians().cos());
                    acc += &format!(
                        " {th:.0} deg {:.4} (law {want:.4}, {:+.2} %)",
                        r.a_slide,
                        (r.a_slide / want - 1.0) * 100.0
                    );
                }
                // At rest, awake: the largest speed in the second half of 20 s; the depth.
                let level = incline(tune, centre, 0.0, &awake(&def), 20.0, false);
                let slope = incline(tune, centre, 30.0, &awake(&def), 20.0, false);
                // The creep under the hold angle, awake, 60 s.
                let c39 = incline(tune, centre, 39.0, &awake(&def), 60.0, false);
                let c40 = incline(tune, centre, 40.0, &awake(&def), 60.0, false);
                // When the engine puts it to sleep on the level.
                let sleep = incline(tune, centre, 0.0, &def, 5.0, false);
                println!("   {label}");
                println!("      starts to slide at {slides} deg; acceleration m/s2:{acc}");
                println!(
                    "      at rest (awake): level speed {:.2e} m/s, depth {:+.3} mm; 30 deg speed {:.2e} m/s, depth {:+.3} mm, slide {:+.3} mm in 20 s",
                    level.v_rest,
                    level.pen_mm,
                    slope.v_rest,
                    slope.pen_mm,
                    slope.slide_m * 1e3
                );
                println!(
                    "      creep in 60 s (awake): 39 deg {:+.3} mm, 40 deg {:+.3} mm; the engine's sleep on the level at tick {:?}",
                    c39.slide_m * 1e3,
                    c40.slide_m * 1e3,
                    sleep.slept_at
                );
            }
        }
    }
}

/// K4 on a mesh: the same tilted plane as a triangle mesh of 1 m cells with the edge fix.
fn k4_mesh() {
    println!("\n== K4 on a mesh: a box on a tilted flat MESH (1 m cells, FIX_INTERNAL_EDGES), the force entry, the engine's default friction model, the realm's frame");
    println!(
        "   known answers: holds under atan(0.85) = {:.2} deg; sliding acceleration g(sin - mu cos)",
        MU.atan().to_degrees()
    );
    let tune = MAIN;
    let centre = V::ZERO;
    let awake = |d: &Def| Def { can_sleep: false, ..*d };
    let box64 = Def { shape: Shape::Box([1.0, 3.0, 2.0]), mass: 5_000.0, ..CRATE };
    for (name, def) in [("crate 1 m, 100 kg", CRATE), ("box 6x4 m, 5 t", box64)] {
        let mut slides_at = None;
        let mut a = 390;
        while a <= 420 {
            let r = incline(tune, centre, f64::from(a) / 10.0, &awake(&def), 10.0, true);
            if r.slide_m > 0.05 {
                slides_at = Some(f64::from(a) / 10.0);
                break;
            }
            a += 1;
        }
        let slides = slides_at.map_or_else(|| "no slide to 42.0".to_string(), |x| format!("{x:.1}"));
        let mut acc = String::new();
        for th in [42.0_f64, 45.0, 60.0] {
            let r = incline(tune, centre, th, &awake(&def), 10.0, true);
            let want = G0 * (th.to_radians().sin() - MU * th.to_radians().cos());
            acc += &format!(" {th:.0} deg {:.4} (law {want:.4}, {:+.2} %)", r.a_slide, (r.a_slide / want - 1.0) * 100.0);
        }
        let level = incline(tune, centre, 0.0, &awake(&def), 20.0, true);
        let slope = incline(tune, centre, 30.0, &awake(&def), 20.0, true);
        let c39 = incline(tune, centre, 39.0, &awake(&def), 60.0, true);
        let c40 = incline(tune, centre, 40.0, &awake(&def), 60.0, true);
        println!("   {name}");
        println!("      starts to slide at {slides} deg; acceleration m/s2:{acc}");
        println!(
            "      at rest (awake): level speed {:.2e} m/s, depth {:+.3} mm; 30 deg speed {:.2e} m/s, depth {:+.3} mm, slide {:+.3} mm in 20 s; creep in 60 s: 39 deg {:+.3} mm, 40 deg {:+.3} mm",
            level.v_rest,
            level.pen_mm,
            slope.v_rest,
            slope.pen_mm,
            slope.slide_m * 1e3,
            c39.slide_m * 1e3,
            c40.slide_m * 1e3
        );
    }
    // The hull's 20 x 30 m face: four runs only (a step costs milliseconds).
    let hull = awake(&HULL);
    let h400 = incline(tune, centre, 40.0, &hull, 10.0, true);
    let h408 = incline(tune, centre, 40.8, &hull, 10.0, true);
    let mut acc = String::new();
    for th in [45.0_f64, 60.0] {
        let r = incline(tune, centre, th, &hull, 10.0, true);
        let want = G0 * (th.to_radians().sin() - MU * th.to_radians().cos());
        acc += &format!(" {th:.0} deg {:.4} (law {want:.4}, {:+.2} %)", r.a_slide, (r.a_slide / want - 1.0) * 100.0);
    }
    let level = incline(tune, centre, 0.0, &hull, 10.0, true);
    println!("   hull 20x8x30 m, 200 t");
    println!(
        "      slide in 10 s: 40.0 deg {:+.3} mm (law: holds), 40.8 deg {:+.3} mm (law: slides {:.0} mm); acceleration m/s2:{acc}; level rest speed {:.2e} m/s, depth {:+.3} mm",
        h400.slide_m * 1e3,
        h408.slide_m * 1e3,
        0.5 * G0 * (40.8_f64.to_radians().sin() - MU * 40.8_f64.to_radians().cos()) * 100.0 * 1e3,
        level.v_rest,
        level.pen_mm
    );
}

// ------------------------------------------------------------------------------------------------
// K3: the rebuild from our record.
// ------------------------------------------------------------------------------------------------

fn build_from(
    tune: Tune,
    ground: &dyn Fn(&mut PhysicsWorld),
    defs: &[Def],
    states: &[State],
    sleeping: bool,
) -> (PhysicsWorld, Vec<RigidBodyHandle>) {
    let mut w = new_world(tune);
    ground(&mut w);
    let hs = defs.iter().zip(states).map(|(d, s)| insert(&mut w, d, s, sleeping)).collect();
    (w, hs)
}

fn run(w: &mut PhysicsWorld, entry: Entry, field: &Field, ticks: usize) {
    for _ in 0..ticks {
        world_forces(w, entry, field);
        w.step();
    }
}

fn states_of(w: &PhysicsWorld, hs: &[RigidBodyHandle]) -> Vec<State> {
    hs.iter().map(|h| read_state(&w.bodies[*h])).collect()
}

/// The largest move of a body's farthest point between two state sets, in metres: the sum, the
/// body, the place's part, the turn's part.
fn worst_shift(defs: &[Def], a: &[State], b: &[State]) -> (f64, usize, f64, f64) {
    let mut worst = (0.0, 0, 0.0, 0.0);
    for (i, ((d, x), y)) in defs.iter().zip(a).zip(b).enumerate() {
        let place = (x.p - y.p).length();
        let turn = x.q.angle_between(y.q) * bound_radius(d);
        if place + turn > worst.0 {
            worst = (place + turn, i, place, turn);
        }
    }
    worst
}

fn all_asleep(w: &PhysicsWorld, hs: &[RigidBodyHandle]) -> bool {
    hs.iter().all(|h| w.bodies[*h].is_sleeping())
}

struct RestScene<'a> {
    name: &'a str,
    field: Field,
    defs: Vec<Def>,
    start: Vec<State>,
    /// The index of a stack's lowest and highest crate, and its "up".
    stack: Option<(usize, usize, V)>,
}

fn k3_protocol(tune: Tune, scene: &RestScene, ground: &dyn Fn(&mut PhysicsWorld), rebuilds: usize, up: V, drop_on: usize) {
    let entry = tune.entry;
    let (mut w, hs) = build_from(tune, ground, &scene.defs, &scene.start, false);
    let mut settled_at = None;
    let mut slow_for = 0;
    let mut slow_at = None;
    for i in 0..30_000 {
        world_forces(&mut w, entry, &scene.field);
        w.step();
        if all_asleep(&w, &hs) {
            settled_at = Some(i);
            break;
        }
        let fastest = hs.iter().map(|h| w.bodies[*h].linvel().length()).fold(0.0_f64, f64::max);
        slow_for = if fastest < 1e-4 { slow_for + 1 } else { 0 };
        if slow_at.is_none() && slow_for >= 100 {
            slow_at = Some(i);
        }
    }
    let s0 = states_of(&w, &hs);
    let r0: Vec<State> = s0.iter().map(round_state).collect();
    let (round_shift, ..) = worst_shift(&scene.defs, &s0, &r0);
    let speeds: Vec<String> = hs.iter().map(|h| format!("{:.1e}", w.bodies[*h].linvel().length())).collect();
    println!(
        "   {} | {entry:?}: every body asleep at tick {settled_at:?} (every body under 0.1 mm/s for 100 ticks at tick {slow_at:?}); speeds at the record [{}] m/s; the rounding itself moves a body {:.2e} m",
        scene.name,
        speeds.join(", "),
        round_shift
    );
    let stack_report = |s: &[State]| -> String {
        scene.stack.map_or_else(String::new, |(lo, hi, up)| {
            let d = s[hi].p - s[lo].p;
            let height = d.dot(up);
            let side = (d - up * height).length();
            let want = (hi - lo) as f64;
            format!(
                "; the stack: height {:+.3} mm off, {:.3} mm aside{}",
                (height - want) * 1e3,
                side * 1e3,
                if (height - want).abs() < 0.02 && side < 0.05 { " (stands)" } else { " (FELL)" }
            )
        })
    };
    // A and A': rebuild from the ROUNDED record, bodies awake; with the engine's sleep and without.
    // B: the same from the unrounded state (the lost warm start alone).
    for (label, rounded, can_sleep) in [
        ("A  rounded record, awake, the engine's sleep on", true, true),
        ("A' rounded record, awake, never asleep", true, false),
        ("B  unrounded state, awake, the engine's sleep on", false, true),
    ] {
        let defs: Vec<Def> = scene.defs.iter().map(|d| Def { can_sleep, ..*d }).collect();
        let first = if rounded { r0.clone() } else { s0.clone() };
        let mut cur = first.clone();
        let (mut worst_one, mut at) = ((0.0_f64, 0usize, 0.0, 0.0, 0usize), Vec::new());
        for k in 1..=rebuilds {
            let (mut w, hs) = build_from(tune, ground, &defs, &cur, false);
            run(&mut w, entry, &scene.field, 100);
            let raw = states_of(&w, &hs);
            let new: Vec<State> = if rounded { raw.iter().map(round_state).collect() } else { raw };
            let (s, i, place, turn) = worst_shift(&defs, &cur, &new);
            if s > worst_one.0 {
                worst_one = (s, i, place, turn, k);
            }
            if [1, 10, 20, 50, 100].contains(&k) {
                at.push((k, worst_shift(&defs, &first, &new).0));
            }
            cur = new;
        }
        let cum: Vec<String> = at.iter().map(|(k, s)| format!("{k}: {:.4}", s * 1e3)).collect();
        println!(
            "      {label}: worst shift in one rebuild {:.4} mm (body {}, place {:.4} mm + turn {:.4} mm, at rebuild {}); total after rebuild [{}] mm{}",
            worst_one.0 * 1e3,
            worst_one.1,
            worst_one.2 * 1e3,
            worst_one.3 * 1e3,
            worst_one.4,
            cum.join(", "),
            stack_report(&cur)
        );
    }
    // C: rebuild from the rounded record with every body inserted ASLEEP.
    {
        let (mut w, hs) = build_from(tune, ground, &scene.defs, &r0, true);
        run(&mut w, entry, &scene.field, 100);
        let new = states_of(&w, &hs);
        let each: Vec<String> = scene
            .defs
            .iter()
            .zip(&r0)
            .zip(&new)
            .map(|((d, a), b)| format!("{:.3}+{:.3}", (a.p - b.p).length() * 1e3, a.q.angle_between(b.q) * bound_radius(d) * 1e3))
            .collect();
        println!(
            "      C  rounded record, inserted asleep: shift after 100 ticks {:.4} mm; still asleep: {}; each body place+turn mm [{}]",
            worst_shift(&scene.defs, &r0, &new).0 * 1e3,
            all_asleep(&w, &hs),
            each.join(", ")
        );
    }
    // D: no rebuild; the state is rounded to the record's grids after every tick. E: the control.
    for (label, quantise) in [
        ("D  no rebuild, rounded after every tick, never asleep", true),
        ("E  no rebuild, not rounded, never asleep (control)", false),
    ] {
        let defs: Vec<Def> = scene.defs.iter().map(|d| Def { can_sleep: false, ..*d }).collect();
        let (mut w, hs) = build_from(tune, ground, &defs, &r0, false);
        let mut v_max: f64 = 0.0;
        let ticks = rebuilds * 100;
        for i in 0..ticks {
            world_forces(&mut w, entry, &scene.field);
            w.step();
            for h in &hs {
                let b = &mut w.bodies[*h];
                if quantise {
                    let r = round_state(&read_state(b));
                    b.set_position(Pose::from_parts(r.p, r.q), false);
                    b.set_linvel(r.v, false);
                    b.set_angvel(r.w, false);
                }
                if i >= ticks / 2 {
                    v_max = v_max.max(b.linvel().length());
                }
            }
        }
        let new = states_of(&w, &hs);
        let (s, i, ..) = worst_shift(&defs, &r0, &new);
        let each: Vec<String> = r0.iter().zip(&new).map(|(a, b)| format!("{:.3}", (a.p - b.p).length() * 1e3)).collect();
        println!(
            "      {label}: total shift after {ticks} ticks {:.4} mm (body {i}); each body's place mm [{}]; largest speed in the second half {:.2e} m/s{}",
            s * 1e3,
            each.join(", "),
            v_max,
            stack_report(&new)
        );
    }
    // F and G: the strict rest rule, and the bodies at rest rebuilt asleep.
    let record = k3_strict(tune, scene, ground, rebuilds, 1e-3, 1.0, 150);
    k3_rest_asleep(tune, scene, ground, &record, up, drop_on);
}

/// The rest rule's two numbers on every body: a body may sleep only when its farthest point
/// stays under `speed` for `time`.
fn strict_rest(w: &mut PhysicsWorld, hs: &[RigidBodyHandle], speed: f64, time: f64) {
    for h in hs {
        let a = w.bodies[*h].activation_mut();
        // The engine tests half the farthest point's drift against this number.
        a.normalized_linear_threshold = speed / 2.0;
        a.time_until_sleep = time;
    }
}

/// F: the first settle and every rebuild under a strict rest rule; the bodies are awake at
/// each rebuild. Returns the first record.
fn k3_strict(
    tune: Tune,
    scene: &RestScene,
    ground: &dyn Fn(&mut PhysicsWorld),
    rebuilds: usize,
    speed: f64,
    time: f64,
    ticks_after: usize,
) -> Vec<State> {
    let (mut w, hs) = build_from(tune, ground, &scene.defs, &scene.start, false);
    strict_rest(&mut w, &hs, speed, time);
    let mut settled = None;
    for i in 0..30_000 {
        world_forces(&mut w, tune.entry, &scene.field);
        w.step();
        if all_asleep(&w, &hs) {
            settled = Some(i);
            break;
        }
    }
    let first: Vec<State> = states_of(&w, &hs).iter().map(round_state).collect();
    let mut cur = first.clone();
    let (mut worst, mut at, mut not_asleep, mut latest) = ((0.0_f64, 0usize, 0usize), Vec::new(), 0, 0usize);
    for k in 1..=rebuilds {
        let (mut w, hs) = build_from(tune, ground, &scene.defs, &cur, false);
        strict_rest(&mut w, &hs, speed, time);
        let mut slept = None;
        for i in 0..ticks_after {
            world_forces(&mut w, tune.entry, &scene.field);
            w.step();
            if slept.is_none() && all_asleep(&w, &hs) {
                slept = Some(i);
            }
        }
        match slept {
            Some(i) => latest = latest.max(i),
            None => not_asleep += 1,
        }
        let new: Vec<State> = states_of(&w, &hs).iter().map(round_state).collect();
        let (s, i, ..) = worst_shift(&scene.defs, &cur, &new);
        if s > worst.0 {
            worst = (s, i, k);
        }
        if [1, 10, 20, 50, 100].contains(&k) {
            at.push(format!("{k}: {:.4}", worst_shift(&scene.defs, &first, &new).0 * 1e3));
        }
        cur = new;
    }
    println!(
        "      F  rest rule 'under {speed:.0e} m/s for {time} s', awake at each rebuild, {ticks_after} ticks after it: first settle at tick {settled:?}; worst shift in one rebuild {:.4} mm (body {}, rebuild {}); total after rebuild [{}] mm; latest sleep at tick {latest}; rebuilds not asleep in time {not_asleep}",
        worst.0 * 1e3,
        worst.1,
        worst.2,
        at.join(", ")
    );
    first
}

/// G: the bodies at rest are rebuilt ASLEEP at the record's pose. The engine wakes every body in
/// a new contact at its first step; the seam puts it back to sleep at the record's pose. Then a
/// wake by hand at tick 100 shows the fall of a cold solver.
fn k3_rest_asleep(
    tune: Tune,
    scene: &RestScene,
    ground: &dyn Fn(&mut PhysicsWorld),
    record: &[State],
    up: V,
    drop_on: usize,
) {
    let (mut w, hs) = build_from(tune, ground, &scene.defs, record, true);
    let mut woken_at_first_step = 0;
    let (mut asleep_through, mut held_shift) = (true, 0.0_f64);
    let mut worst_fall: f64 = 0.0;
    for i in 0..300 {
        world_forces(&mut w, tune.entry, &scene.field);
        w.step();
        if i == 0 {
            for h in &hs {
                let b = &mut w.bodies[*h];
                if !b.is_sleeping() {
                    woken_at_first_step += 1;
                }
                b.sleep();
            }
        }
        if (1..100).contains(&i) {
            asleep_through &= all_asleep(&w, &hs);
        }
        if i == 99 {
            held_shift = worst_shift(&scene.defs, record, &states_of(&w, &hs)).0;
            for h in &hs {
                w.bodies[*h].wake_up(true);
            }
        }
        for (h, r) in hs.iter().zip(record) {
            worst_fall = worst_fall.max(-(w.bodies[*h].translation() - r.p).dot(up));
        }
    }
    let now = states_of(&w, &hs);
    let (sft, body, ..) = worst_shift(&scene.defs, record, &now);
    println!(
        "      G  bodies at rest rebuilt asleep at the record's pose: the engine woke {woken_at_first_step} of {} at its first step (put back by the seam); asleep through tick 99: {asleep_through}; shift while asleep {:.6} mm; then woken by hand: deepest fall under the record {:.3} mm, shift 200 ticks later {:.4} mm (body {body}), asleep again: {}",
        hs.len(),
        held_shift * 1e3,
        worst_fall * 1e3,
        sft * 1e3,
        all_asleep(&w, &hs)
    );
    // G2: the wake by a CONTACT. An awake crate falls 0.3 m onto a body of the sleeping set. The
    // control is the same set that settled and fell asleep in this engine (never rebuilt).
    for (label, rebuilt, running) in [
        ("rebuilt asleep", true, false),
        ("put asleep into a world that already runs (an awake crate 300 m aside)", true, true),
        ("the control, never rebuilt", false, false),
    ] {
        let (mut w, hs) = if running {
            // The world runs for 20 ticks with one awake body, then the set enters it asleep.
            let mut w = new_world(tune);
            ground(&mut w);
            let aside = up.cross(V::Z).normalize();
            let far = State { p: record[drop_on].p + aside * 300.0 + up * 2.0, q: record[drop_on].q, v: V::ZERO, w: V::ZERO };
            insert(&mut w, &Def { can_sleep: false, ..CRATE }, &far, false);
            run(&mut w, tune.entry, &scene.field, 20);
            let hs: Vec<RigidBodyHandle> = scene.defs.iter().zip(record).map(|(d, st)| insert(&mut w, d, st, true)).collect();
            world_forces(&mut w, tune.entry, &scene.field);
            w.step();
            let woken = hs.iter().filter(|h| !w.bodies[**h].is_sleeping()).count();
            for h in &hs {
                w.bodies[*h].sleep();
            }
            println!("         (the engine woke {woken} of {} at the step after they entered the running world)", hs.len());
            (w, hs)
        } else if rebuilt {
            let (mut w, hs) = build_from(tune, ground, &scene.defs, record, true);
            world_forces(&mut w, tune.entry, &scene.field);
            w.step();
            for h in &hs {
                w.bodies[*h].sleep();
            }
            (w, hs)
        } else {
            let (mut w, hs) = build_from(tune, ground, &scene.defs, record, false);
            strict_rest(&mut w, &hs, 1e-3, 1.0);
            for _ in 0..3_000 {
                world_forces(&mut w, tune.entry, &scene.field);
                w.step();
                if all_asleep(&w, &hs) {
                    break;
                }
            }
            (w, hs)
        };
        run(&mut w, tune.entry, &scene.field, 20);
        let before = states_of(&w, &hs);
        let asleep_before = all_asleep(&w, &hs);
        let held = worst_shift(&scene.defs, record, &before).0;
        let Shape::Box(half) = scene.defs[drop_on].shape else { panic!("the drop takes a box") };
        let seat = before[drop_on];
        let dropped = insert(
            &mut w,
            &CRATE,
            &State { p: seat.p + up * (half[0] + 0.5 + 0.3), q: seat.q, v: V::ZERO, w: V::ZERO },
            false,
        );
        let mut deepest = vec![0.0_f64; hs.len()];
        let mut woke_at = None;
        for i in 0..300 {
            world_forces(&mut w, tune.entry, &scene.field);
            w.step();
            if woke_at.is_none() && !w.bodies[hs[drop_on]].is_sleeping() {
                woke_at = Some(i);
            }
            for (k, h) in hs.iter().enumerate() {
                deepest[k] = deepest[k].max(-(w.bodies[*h].translation() - before[k].p).dot(up));
            }
        }
        let after = states_of(&w, &hs);
        let (sft, body, ..) = worst_shift(&scene.defs, &before, &after);
        let (k_deep, deep) = deepest.iter().enumerate().fold((0, 0.0_f64), |m, (k, d)| if *d > m.1 { (k, *d) } else { m });
        let seat_off = (w.bodies[dropped].translation() - after[drop_on].p).dot(up) - (half[0] + 0.5);
        println!(
            "      G2 a crate falls 0.3 m onto body {drop_on}, {label}: asleep before the drop {asleep_before} (shift from the record {:.6} mm); the hit body woke at tick {woke_at:?}; deepest fall of a body of the set {:.3} mm (body {k_deep}); shift 300 ticks later {:.4} mm (body {body}); the dropped crate sits {:+.3} mm off its seat; all asleep again: {}",
            if rebuilt { held * 1e3 } else { 0.0 },
            deep * 1e3,
            sft * 1e3,
            seat_off * 1e3,
            all_asleep(&w, &hs) && w.bodies[dropped].is_sleeping()
        );
    }
}

/// K3's detail: why a rebuilt stack shifts. The flat pad, the force entry, the realm's frame.
fn k3_detail() {
    println!("\n== K3 detail: the flat pad, the force entry, the realm's frame");
    let (scene, p0) = pad_scene(V::ZERO);
    let ground = move |w: &mut PhysicsWorld| add_slab(w, p0, Rotation::IDENTITY, MU);
    let tune = FORCE;
    let (mut w, hs) = build_from(tune, &ground, &scene.defs, &scene.start, false);
    for _ in 0..30_000 {
        world_forces(&mut w, tune.entry, &scene.field);
        w.step();
        if all_asleep(&w, &hs) {
            break;
        }
    }
    let r0: Vec<State> = states_of(&w, &hs).iter().map(round_state).collect();
    let up = V::X;
    let off = |a: &State, b: &State| {
        let d = b.p - a.p;
        let u = d.dot(up);
        (u * 1e3, (d - up * u).length() * 1e3)
    };
    // 1. The trace of a rebuild, bodies inserted asleep (C) and awake (A).
    for (label, asleep) in [("inserted asleep (C)", true), ("inserted awake (A)", false)] {
        let (mut w, hs) = build_from(tune, &ground, &scene.defs, &r0, asleep);
        println!("   trace, {label}: tick | hull up mm, level mm, speed m/s, asleep | top roof crate the same | top stack crate the same");
        for i in 0..100 {
            world_forces(&mut w, tune.entry, &scene.field);
            w.step();
            if i < 6 || [10, 20, 24, 25, 26, 27, 30, 50, 99].contains(&i) {
                let mut line = format!("      {i:3}");
                for b in [0usize, 8, 5] {
                    let now = read_state(&w.bodies[hs[b]]);
                    let (u, l) = off(&r0[b], &now);
                    line += &format!(" | {u:+8.4} {l:7.4} {:9.2e} {}", now.v.length(), w.bodies[hs[b]].is_sleeping());
                }
                println!("{line}");
            }
        }
    }
    // 1b. Bodies inserted asleep: with the contact recycling off; and put back to sleep after
    //     the first step, then woken by hand at tick 100.
    for (label, recycle, resleep) in [
        ("inserted asleep, the contact recycling off", false, false),
        ("inserted asleep, put back to sleep after the first step, woken at tick 100", true, true),
        ("the same, the contact recycling off", false, true),
    ] {
        let (mut w, hs) = build_from(tune, &ground, &scene.defs, &r0, true);
        w.integration_parameters.contact_recycling = recycle;
        let mut worst_fall: f64 = 0.0;
        let mut line = String::new();
        for i in 0..200 {
            world_forces(&mut w, tune.entry, &scene.field);
            w.step();
            if resleep && i == 0 {
                for (h, r) in hs.iter().zip(&r0) {
                    let b = &mut w.bodies[*h];
                    b.set_position(Pose::from_parts(r.p, r.q), false);
                    b.sleep();
                }
            }
            if resleep && i == 99 {
                let now = states_of(&w, &hs);
                line += &format!(
                    "asleep through tick 99: {}, shift {:.6} mm; ",
                    all_asleep(&w, &hs),
                    worst_shift(&scene.defs, &r0, &now).0 * 1e3
                );
                for h in &hs {
                    w.bodies[*h].wake_up(true);
                }
            }
            for (h, r) in hs.iter().zip(&r0) {
                worst_fall = worst_fall.max(-(w.bodies[*h].translation() - r.p).dot(up));
            }
        }
        let now = states_of(&w, &hs);
        let (sft, body, ..) = worst_shift(&scene.defs, &r0, &now);
        println!(
            "   {label}: {line}deepest fall under the record {:.3} mm; shift at the end {:.4} mm (body {body}); asleep at the end: {}",
            worst_fall * 1e3,
            sft * 1e3,
            all_asleep(&w, &hs)
        );
    }
    // 2. The series of rebuilds: the top roof crate's shift from the record before.
    {
        let mut cur = r0.clone();
        let mut line = String::new();
        for k in 1..=14 {
            let (mut w, hs) = build_from(tune, &ground, &scene.defs, &cur, false);
            let mut slept = None;
            for i in 0..100 {
                world_forces(&mut w, tune.entry, &scene.field);
                w.step();
                if slept.is_none() && all_asleep(&w, &hs) {
                    slept = Some(i);
                }
            }
            let new: Vec<State> = states_of(&w, &hs).iter().map(round_state).collect();
            let (u, l) = off(&cur[8], &new[8]);
            let (u0, l0) = off(&r0[8], &new[8]);
            line += &format!("\n      rebuild {k:2}: asleep at tick {slept:?}; the top roof crate moved up {u:+.3} mm, level {l:.3} mm; from the first record up {u0:+.3} mm, level {l0:.3} mm");
            cur = new;
        }
        println!("   series, awake, the engine's sleep rule (under 0.1 m/s for 0.5 s):{line}");
    }
    // 3. The rest rule made strict: a body sleeps only under `speed` for `time`.
    println!("   the rest rule's two numbers (100 rebuilds each):");
    for (speed, time, ticks_after) in [(1e-2, 0.5, 100), (1e-3, 0.5, 100), (1e-3, 1.0, 150), (1e-4, 1.0, 300)] {
        k3_strict(tune, &scene, &ground, 100, speed, time, ticks_after);
    }
}

fn pad_scene(centre: V) -> (RestScene<'static>, V) {
    let p0 = centre + V::X * R_HOME;
    let at = |up: f64, along: f64, across: f64| State {
        p: p0 + V::new(up, along, across),
        q: Rotation::IDENTITY,
        v: V::ZERO,
        w: V::ZERO,
    };
    let mut defs = vec![HULL];
    let mut start = vec![at(4.0, 0.0, 0.0)];
    // Five crates in a stack on the pad.
    for k in 0..5 {
        defs.push(CRATE);
        start.push(at(0.5 + f64::from(k), 40.0, 0.0));
    }
    // Three crates in a stack on the hull's roof.
    for k in 0..3 {
        defs.push(CRATE);
        start.push(at(8.5 + f64::from(k), 0.0, 0.0));
    }
    // A walker's capsule.
    defs.push(WALKER);
    start.push(at(0.9, -40.0, 0.0));
    (
        RestScene {
            name: "flat pad: hull, 5 crates in a stack, 3 crates on the hull's roof, capsule",
            field: Field::Radial { centre },
            defs,
            start,
            stack: Some((1, 5, V::X)),
        },
        p0,
    )
}

fn k3(ground_chunks: &Ground) {
    println!("\n== K3: the rebuild from our record (100 rebuilds, 100 ticks after each)");
    println!("   pass: at most one fine cell (0.977 mm) for each rebuild, no growth, the stack stands");
    for (centre, frame) in [(V::ZERO, "the realm's frame (6.4e6 m)"), (-V::X * R_HOME, "a local origin")] {
        let (scene, p0) = pad_scene(centre);
        let ground = move |w: &mut PhysicsWorld| add_slab(w, p0, Rotation::IDENTITY, MU);
        println!("   -- frame: {frame}");
        for tune in [KICK, FORCE] {
            k3_protocol(tune, &scene, &ground, 100, V::X, 5);
        }
    }
    // The same bodies on the recipe's relief (the realm's frame).
    let g = ground_chunks;
    let (e1, e2) = g.tangent();
    let rot = Rotation::from_mat3(&rapier3d_f64::glamx::DMat3::from_cols(g.up, e1, e2));
    let on_ground = |along: f64, across: f64, lift: f64| {
        let q = g.p0 + e1 * along + e2 * across;
        let dir = q.normalize();
        State { p: dir * (g.height(q) + lift), q: rot, v: V::ZERO, w: V::ZERO }
    };
    // The three flattest spots within 60 m, at least 12 m apart: a spot's slope is the steepest
    // of nine points over +-2 m.
    let mut spots: Vec<(f64, f64, f64)> = Vec::new();
    let mut a = -60.0;
    while a <= 60.0 {
        let mut b = -60.0;
        while b <= 60.0 {
            let hq = |da: f64, db: f64| g.height(g.p0 + e1 * (a + da) + e2 * (b + db));
            let mut worst: f64 = 0.0;
            for da in [-2.0, 0.0, 2.0] {
                for db in [-2.0, 0.0, 2.0] {
                    let sx = hq(da + 0.5, db) - hq(da - 0.5, db);
                    let sy = hq(da, db + 0.5) - hq(da, db - 0.5);
                    worst = worst.max((sx * sx + sy * sy).sqrt());
                }
            }
            spots.push((worst, a, b));
            b += 4.0;
        }
        a += 4.0;
    }
    spots.sort_by(|x, y| x.0.total_cmp(&y.0));
    let median_slope = spots[spots.len() / 2].0.atan().to_degrees();
    let mut chosen: Vec<(f64, f64, f64)> = Vec::new();
    for sp in &spots {
        if chosen.iter().all(|c| ((c.1 - sp.1).powi(2) + (c.2 - sp.2).powi(2)).sqrt() >= 12.0) {
            chosen.push(*sp);
            if chosen.len() == 3 {
                break;
            }
        }
    }
    let deg: Vec<String> = chosen.iter().map(|c| format!("{:.1}", c.0.atan().to_degrees())).collect();
    println!(
        "   -- the recipe's relief: the three flattest spots within 60 m have slopes [{}] deg (the steepest of nine points over +-2 m); the median spot {median_slope:.1} deg; the friction's hold angle is 40.4 deg",
        deg.join(", ")
    );
    // A 3 x 2 m box of 1 t stands in for a hull here: the hull's 20 x 30 m face does not come to
    // rest on a fine mesh (K7e), which is its own registered risk.
    let small = Def { shape: Shape::Box([0.75, 1.5, 1.0]), mass: 1_000.0, ..CRATE };
    let scene = RestScene {
        name: "the recipe's relief: box 3x2 m of 1 t, crate, capsule",
        field: Field::Radial { centre: V::ZERO },
        defs: vec![small, CRATE, WALKER],
        start: vec![
            on_ground(chosen[0].1, chosen[0].2, 1.3),
            on_ground(chosen[1].1, chosen[1].2, 0.8),
            on_ground(chosen[2].1, chosen[2].2, 1.0),
        ],
        stack: None,
    };
    let ground = |w: &mut PhysicsWorld| g.add_to(w, TriMeshFlags::FIX_INTERNAL_EDGES);
    println!("   -- the recipe's relief, 3x3 chunks, the realm's frame (20 rebuilds)");
    for tune in [KICK, FORCE] {
        k3_protocol(tune, &scene, &ground, 20, g.up, 0);
    }
    // The relief's detail: the box alone, the force entry, never asleep.
    let tune = FORCE;
    let defs = vec![Def { can_sleep: false, ..scene.defs[0] }];
    let start = vec![scene.start[0]];
    let comps = |a: &State, b: &State| {
        let d = b.p - a.p;
        (d.dot(g.up) * 1e3, d.dot(e1) * 1e3, d.dot(e2) * 1e3)
    };
    println!("   -- the relief's detail: the box alone, the force entry, never asleep; a shift is up/along/across in mm");
    for (label, recycle, cluster, fix) in [
        ("the engine's defaults", true, true, true),
        ("the contact recycling off", false, true, true),
        ("the contact clustering off", true, false, true),
        ("both off", false, false, true),
        ("no edge fix", true, true, false),
    ] {
        let flags = if fix { TriMeshFlags::FIX_INTERNAL_EDGES } else { TriMeshFlags::empty() };
        let ground = |w: &mut PhysicsWorld| g.add_to(w, flags);
        let set = |w: &mut PhysicsWorld| {
            w.integration_parameters.contact_recycling = recycle;
            w.integration_parameters.contact_clustering = cluster;
        };
        let (mut w0, h0) = build_from(tune, &ground, &defs, &start, false);
        set(&mut w0);
        run(&mut w0, tune.entry, &scene.field, 2_000);
        let rest = states_of(&w0, &h0);
        let before = rest[0];
        run(&mut w0, tune.entry, &scene.field, 2_000);
        let (cu, ca, cb) = comps(&before, &states_of(&w0, &h0)[0]);
        let mut cur = rest.clone();
        let (mut line, mut per) = (String::new(), Vec::new());
        for k in 0..5 {
            let (mut w, hs) = build_from(tune, &ground, &defs, &cur, false);
            set(&mut w);
            for i in 0..200 {
                world_forces(&mut w, tune.entry, &scene.field);
                w.step();
                if k == 0 && [0, 1, 2, 3, 5, 10, 20, 50, 199].contains(&i) {
                    let (u, a, b) = comps(&cur[0], &read_state(&w.bodies[hs[0]]));
                    line += &format!(" t{i}: {u:+.3}/{a:+.3}/{b:+.3};");
                }
            }
            let new = states_of(&w, &hs);
            let (u, a, b) = comps(&cur[0], &new[0]);
            per.push(format!("{u:+.3}/{a:+.3}/{b:+.3}"));
            cur = new;
        }
        println!(
            "      {label}: speed at rest {:.1e} m/s; with no rebuild 2000 more ticks move it {cu:+.4}/{ca:+.4}/{cb:+.4}; the first rebuild's trace{line} five rebuilds in a row [{}]",
            rest[0].v.length(),
            per.join(", ")
        );
    }
    // The asleep rebuild on the mesh: when does the engine wake the box again?
    {
        let ground = |w: &mut PhysicsWorld| g.add_to(w, TriMeshFlags::FIX_INTERNAL_EDGES);
        let sleepy = vec![scene.defs[0]];
        let (mut w0, h0) = build_from(tune, &ground, &defs, &start, false);
        run(&mut w0, tune.entry, &scene.field, 2_000);
        let rest: Vec<State> = states_of(&w0, &h0).iter().map(round_state).map(|s| State { v: V::ZERO, w: V::ZERO, ..s }).collect();
        for (label, put_pose, recycle) in [
            ("put back with the record's pose", true, true),
            ("put back to sleep only", false, true),
            ("put back with the pose, the contact recycling off", true, false),
            ("not put back, the contact recycling off", false, false),
        ] {
            let (mut w, hs) = build_from(tune, &ground, &sleepy, &rest, true);
            w.integration_parameters.contact_recycling = recycle;
            let mut line = String::new();
            let mut deepest: f64 = 0.0;
            for i in 0..100 {
                world_forces(&mut w, tune.entry, &scene.field);
                w.step();
                let awake_after_step = !w.bodies[hs[0]].is_sleeping();
                if i == 0 && !(label.starts_with("not put back")) {
                    let b = &mut w.bodies[hs[0]];
                    if put_pose {
                        b.set_position(Pose::from_parts(rest[0].p, rest[0].q), false);
                    }
                    b.sleep();
                }
                if i < 6 {
                    line += &format!(" t{i}: {}", if awake_after_step { "awake" } else { "asleep" });
                }
                deepest = deepest.max(-comps(&rest[0], &read_state(&w.bodies[hs[0]])).0);
            }
            let (u, a, b) = comps(&rest[0], &read_state(&w.bodies[hs[0]]));
            println!("      asleep rebuild, {label}:{line}; deepest {deepest:.3} mm; shift after 100 ticks {u:+.4}/{a:+.4}/{b:+.4}; asleep: {}", w.bodies[hs[0]].is_sleeping());
        }
    }
}

// ------------------------------------------------------------------------------------------------
// The recipe's ground: real chunk meshes.
// ------------------------------------------------------------------------------------------------

struct Chunk {
    /// Body-centred metres.
    verts: Vec<V>,
    tris: Vec<[u32; 3]>,
    centre: V,
    t_sample_us: f64,
    t_extract_us: f64,
    t_pos_us: f64,
}

/// The surface mesh of one chunk column: every radial slab near the surface that holds triangles.
fn load_chunk(body: &BodyDefinition, x: i32, y: i32) -> Chunk {
    let zc = vd_terrain::digest::surface_chunk_z(body, Face::PosX, 0, x, y);
    let mut verts = Vec::new();
    let mut tris = Vec::new();
    let (mut t_sample, mut t_extract, mut t_pos) = (0.0, 0.0, 0.0);
    let mut centre = V::ZERO;
    for z in (zc - 1)..=(zc + 1) {
        let key = ChunkKey { face: Face::PosX, rung: 0, x, y, z };
        let t0 = Instant::now();
        let Some(samples) = vd_terrain::sample_box(body, None, key) else { continue };
        let t1 = Instant::now();
        let mesh = vd_terrain::extract(&samples);
        let t2 = Instant::now();
        if z == zc {
            let half = (CHUNK_EDGE / 2) as i16 * VERTEX_QUANTUM as i16;
            let o = vd_terrain::vertex_position_m(body, &samples, [half, half, half]);
            centre = V::new(o[0], o[1], o[2]);
        }
        if mesh.triangles.is_empty() {
            continue;
        }
        let base = verts.len() as u32;
        for v in &mesh.vertices {
            let p = vd_terrain::vertex_position_m(body, &samples, *v);
            verts.push(V::new(p[0], p[1], p[2]));
        }
        let t3 = Instant::now();
        for t in &mesh.triangles {
            tris.push([t[0] + base, t[1] + base, t[2] + base]);
        }
        t_sample += (t1 - t0).as_secs_f64() * 1e6;
        t_extract += (t2 - t1).as_secs_f64() * 1e6;
        t_pos += (t3 - t2).as_secs_f64() * 1e6;
    }
    Chunk { verts, tris, centre, t_sample_us: t_sample, t_extract_us: t_extract, t_pos_us: t_pos }
}

struct Ground {
    /// Row-major over `y` then `x`; the middle chunk is `chunks[len / 2]`.
    chunks: Vec<Chunk>,
    width: usize,
    /// The surface point on the middle chunk's centre line.
    p0: V,
    up: V,
    r_min: f64,
    /// One mesh of every chunk, in metres from `p0`, for height queries.
    query: TriMesh,
    r_top: f64,
}

impl Ground {
    /// The middle chunk column of face +X.
    fn face_middle(body: &BodyDefinition) -> (i32, i32) {
        let n0 = body.ladder().cells_per_edge(0) as i32;
        let mid = (n0 / CHUNK_EDGE as i32) / 2;
        (mid, mid)
    }

    /// A gentle place: the least relief among 121 chunk columns spread over face +X, among the
    /// columns whose mesh is one sheet (no cave: fewer than three triangles for each column cell).
    fn gentle_place(body: &BodyDefinition, verbose: bool) -> ((i32, i32), f64, usize) {
        let (mid, _) = Self::face_middle(body);
        let mut best = ((mid, mid), f64::MAX, 0usize);
        let mut table = Vec::new();
        for j in -5..=5 {
            for i in -5..=5 {
                let (x, y) = (mid + i * 7_001, mid + j * 7_001);
                let c = load_chunk(body, x, y);
                if c.tris.is_empty() {
                    continue;
                }
                let inward = c
                    .tris
                    .iter()
                    .filter(|t| {
                        let (a, b, d) = (c.verts[t[0] as usize], c.verts[t[1] as usize], c.verts[t[2] as usize]);
                        (b - a).cross(d - a).dot(a) <= 0.0
                    })
                    .count();
                let (lo, hi) = c.verts.iter().fold((f64::MAX, 0.0_f64), |(lo, hi), p| (lo.min(p.length()), hi.max(p.length())));
                table.push((hi - lo, c.tris.len(), inward));
                let one_sheet = c.tris.len() < 3 * CHUNK_EDGE * CHUNK_EDGE;
                if one_sheet && hi - lo < best.1 {
                    best = ((x, y), hi - lo, c.tris.len());
                }
            }
        }
        if verbose {
            table.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
            let relief: Vec<f64> = table.iter().map(|t| t.0).collect();
            let tris: Vec<f64> = table.iter().map(|t| t.1 as f64).collect();
            let inward: Vec<f64> = table.iter().map(|t| t.2 as f64 * 100.0 / t.1 as f64).collect();
            println!(
                "   the scan's {} chunk columns: relief in one column min {:.1}, median {:.1}, p90 {:.1}, max {:.1} m; triangles min {:.0}, median {:.0}, max {:.0}; triangles that face the centre: median {:.1} %, max {:.1} %",
                table.len(),
                relief[0],
                pct(&relief, 0.5),
                pct(&relief, 0.9),
                relief[relief.len() - 1],
                pct(&tris, 0.0),
                pct(&tris, 0.5),
                pct(&tris, 1.0),
                pct(&inward, 0.5),
                pct(&inward, 1.0)
            );
        }
        best
    }

    fn load(body: &BodyDefinition, (cx, cy): (i32, i32), half: i32) -> Self {
        let mut chunks = Vec::new();
        for y in -half..=half {
            for x in -half..=half {
                chunks.push(load_chunk(body, cx + x, cy + y));
            }
        }
        let width = (2 * half + 1) as usize;
        let c0 = chunks[chunks.len() / 2].centre;
        let up = c0.normalize();
        let (mut r_min, mut r_max) = (f64::MAX, 0.0_f64);
        let (mut all_v, mut all_t) = (Vec::new(), Vec::new());
        for c in &chunks {
            let base = all_v.len() as u32;
            for p in &c.verts {
                r_min = r_min.min(p.length());
                r_max = r_max.max(p.length());
                all_v.push(*p - c0);
            }
            for t in &c.tris {
                all_t.push([t[0] + base, t[1] + base, t[2] + base]);
            }
        }
        let query = TriMesh::new(all_v, all_t).expect("the query mesh");
        let mut g = Self { chunks, width, p0: c0, up, r_min, query, r_top: r_max + 10.0 };
        // `p0` becomes the surface point on the middle chunk's centre line.
        g.p0 = up * g.height_from(c0, c0);
        g
    }

    fn height_from(&self, q: V, mesh_origin: V) -> f64 {
        let dir = q.normalize();
        let ray = Ray::new(dir * self.r_top - mesh_origin, -dir);
        let toi = self.query.cast_local_ray(&ray, 1_000.0, false).expect("ground under the point");
        self.r_top - toi
    }

    /// The ground's radius on the radial line through `q`.
    fn height(&self, q: V) -> f64 {
        self.height_from(q, self.chunks[self.chunks.len() / 2].centre)
    }

    /// Whether `p` stands inside rock: the count of mesh crossings on the outward ray is odd. Three
    /// rays, a little apart, vote (a ray through a mesh edge can count twice).
    fn in_rock(&self, p: V) -> bool {
        let origin = self.chunks[self.chunks.len() / 2].centre;
        let (e1, e2) = self.tangent();
        let mut votes = 0;
        for off in [V::ZERO, e1 * 0.013 + e2 * 0.007, e1 * -0.009 + e2 * 0.011] {
            let start = p + off;
            let dir = start.normalize();
            let mut from = 0.0;
            let mut crossings = 0;
            while let Some(toi) =
                self.query.cast_local_ray(&Ray::new(start + dir * from - origin, dir), 2_000.0, false)
            {
                crossings += 1;
                from += toi + 1e-6;
                if crossings > 64 {
                    break;
                }
            }
            if crossings % 2 == 1 {
                votes += 1;
            }
        }
        votes >= 2
    }

    /// Two level directions at `p0`: toward the next chunk in `x`, and across.
    fn tangent(&self) -> (V, V) {
        let mid = self.chunks.len() / 2;
        let d = self.chunks[mid + 1].centre - self.chunks[mid].centre;
        let e1 = (d - self.up * d.dot(self.up)).normalize();
        (e1, self.up.cross(e1))
    }

    fn add_to(&self, w: &mut PhysicsWorld, flags: TriMeshFlags) {
        for c in &self.chunks {
            w.insert_collider(mesh_collider(&c.verts, &c.tris, c.centre, flags), None);
        }
    }

    /// The same triangles cut into square tiles of `tile_m` (by each triangle's middle point), a
    /// mesh for each tile: its vertices (body-centred), its triangles, its origin.
    fn tiles(&self, chunks: &[&Chunk], tile_m: f64) -> Vec<(Vec<V>, Vec<[u32; 3]>, V)> {
        let (e1, e2) = self.tangent();
        let mut out = Vec::new();
        for c in chunks {
            let mut bins: std::collections::BTreeMap<(i64, i64), Vec<[u32; 3]>> = std::collections::BTreeMap::new();
            for t in &c.tris {
                let m = (c.verts[t[0] as usize] + c.verts[t[1] as usize] + c.verts[t[2] as usize]) / 3.0 - c.centre;
                let key = ((m.dot(e1) / tile_m).floor() as i64, (m.dot(e2) / tile_m).floor() as i64);
                bins.entry(key).or_default().push(*t);
            }
            for tris in bins.into_values() {
                let mut map = std::collections::BTreeMap::new();
                let mut verts = Vec::new();
                let mut local = Vec::new();
                for t in &tris {
                    let mut tri = [0u32; 3];
                    for k in 0..3 {
                        tri[k] = *map.entry(t[k]).or_insert_with(|| {
                            verts.push(c.verts[t[k] as usize]);
                            (verts.len() - 1) as u32
                        });
                    }
                    local.push(tri);
                }
                let origin = verts[0];
                out.push((verts, local, origin));
            }
        }
        out
    }
}

fn mesh_collider(verts: &[V], tris: &[[u32; 3]], origin: V, flags: TriMeshFlags) -> ColliderBuilder {
    let local: Vec<V> = verts.iter().map(|p| *p - origin).collect();
    ColliderBuilder::trimesh_with_flags(local, tris.to_vec(), flags)
        .expect("a chunk's mesh")
        .position(Pose::from_translation(origin))
        .friction(MU)
        .restitution(0.0)
}

fn merged(chunks: &[&Chunk]) -> (Vec<V>, Vec<[u32; 3]>) {
    let (mut v, mut t) = (Vec::new(), Vec::new());
    for c in chunks {
        let base = v.len() as u32;
        v.extend_from_slice(&c.verts);
        t.extend(c.tris.iter().map(|x| [x[0] + base, x[1] + base, x[2] + base]));
    }
    (v, t)
}

// ------------------------------------------------------------------------------------------------
// K7: a triangle mesh for each chunk.
// ------------------------------------------------------------------------------------------------

fn k7_cost(body: &BodyDefinition, g: &Ground, place: (i32, i32), name: &str) {
    println!("\n== K7a: what a triangle mesh costs — {name} (9 real chunk columns, medians; the least of 5 rounds for each time)");
    let mut outward = 0usize;
    let mut total = 0usize;
    for c in &g.chunks {
        for t in &c.tris {
            let (a, b, d) = (c.verts[t[0] as usize], c.verts[t[1] as usize], c.verts[t[2] as usize]);
            let n = (b - a).cross(d - a);
            total += 1;
            if n.dot(a) > 0.0 {
                outward += 1;
            }
        }
    }
    let verts: Vec<f64> = g.chunks.iter().map(|c| c.verts.len() as f64).collect();
    let tris: Vec<f64> = g.chunks.iter().map(|c| c.tris.len() as f64).collect();
    let tri_med = median(tris);
    println!(
        "   one chunk column: {:.0} vertices, {tri_med:.0} triangles (median); {:.2} % of the triangles face away from the centre; the relief in the 3x3 block {:.1} m",
        median(verts),
        outward as f64 * 100.0 / total as f64,
        g.r_top - 10.0 - g.r_min
    );
    let (mut s, mut e, mut p) = (Vec::new(), Vec::new(), Vec::new());
    for y in -1..=1 {
        for x in -1..=1 {
            let (mut bs, mut be, mut bp) = (f64::MAX, f64::MAX, f64::MAX);
            for _ in 0..5 {
                let c = load_chunk(body, place.0 + x, place.1 + y);
                bs = bs.min(c.t_sample_us);
                be = be.min(c.t_extract_us);
                bp = bp.min(c.t_pos_us);
            }
            s.push(bs);
            e.push(be);
            p.push(bp);
        }
    }
    println!(
        "   the generator (three radial slabs a column): sample boxes {:.0} us, extraction {:.0} us, vertex places {:.0} us",
        median(s),
        median(e),
        median(p)
    );
    let compact = median(g.chunks.iter().map(|c| (c.verts.len() * 6 + c.tris.len() * 12) as f64).collect());
    println!("   the extractor's own mesh as integers: {:.0} KB a chunk column", compact / 1024.0);
    let measure = |label: &str, meshes: &[(Vec<V>, Vec<[u32; 3]>, V)], flags: TriMeshFlags| {
        let (mut us, mut bytes, mut count) = (Vec::new(), Vec::new(), Vec::new());
        for (v, t, o) in meshes {
            let mut best = f64::MAX;
            let mut kept = 0.0;
            for _ in 0..5 {
                let before = live();
                let t0 = Instant::now();
                let b = mesh_collider(v, t, *o, flags);
                best = best.min(t0.elapsed().as_secs_f64() * 1e6);
                kept = (live() - before) as f64;
                drop(b);
            }
            us.push(best);
            bytes.push(kept);
            count.push(t.len() as f64);
        }
        let tri_total: f64 = count.iter().sum();
        let us_total: f64 = us.iter().sum();
        let bytes_total: f64 = bytes.iter().sum();
        println!(
            "   {label}: {} meshes, {:.0} triangles each (median); build {:.0} us each (median), worst {:.0} us; {:.0} KB each; {:.3} us and {:.0} bytes for each triangle",
            meshes.len(),
            median(count),
            median(us.clone()),
            us.iter().fold(0.0_f64, |a, b| a.max(*b)),
            median(bytes) / 1024.0,
            us_total / tri_total,
            bytes_total / tri_total
        );
    };
    let whole: Vec<(Vec<V>, Vec<[u32; 3]>, V)> =
        g.chunks.iter().map(|c| (c.verts.clone(), c.tris.clone(), c.centre)).collect();
    let all: Vec<&Chunk> = g.chunks.iter().collect();
    measure("a mesh for each chunk column, no flag", &whole, TriMeshFlags::empty());
    measure("a mesh for each chunk column, FIX_INTERNAL_EDGES", &whole, TriMeshFlags::FIX_INTERNAL_EDGES);
    for tile_m in [31.0, 15.5, 7.75] {
        let tiles = g.tiles(&all, tile_m);
        measure(&format!("tiles of {tile_m} m, FIX_INTERNAL_EDGES"), &tiles, TriMeshFlags::FIX_INTERNAL_EDGES);
    }
    // The cost to put nine meshes into a world and to take one step with a body on them.
    let mut w = new_world(MAIN);
    let t0 = Instant::now();
    g.add_to(&mut w, TriMeshFlags::FIX_INTERNAL_EDGES);
    let build = t0.elapsed().as_secs_f64() * 1e6;
    let s = State { p: g.up * (g.p0.length() + 1.0), q: Rotation::IDENTITY, v: V::ZERO, w: V::ZERO };
    let _ = insert(&mut w, &Def { can_sleep: false, ..CRATE }, &s, false);
    let field = Field::Radial { centre: V::ZERO };
    let t0 = Instant::now();
    world_forces(&mut w, MAIN.entry, &field);
    w.step();
    let first = t0.elapsed().as_secs_f64() * 1e6;
    let mut steps = Vec::new();
    for _ in 0..300 {
        world_forces(&mut w, MAIN.entry, &field);
        let t0 = Instant::now();
        w.step();
        steps.push(t0.elapsed().as_secs_f64() * 1e6);
    }
    println!(
        "   nine chunk meshes built and inserted: {build:.0} us; the first step {first:.0} us; a later step with one crate on the mesh {:.1} us (median)",
        median(steps)
    );
}

/// A flat grid of 1 m squares: `cells` along Y from `y0`, 62 across Z, at X = 0, facing +X.
fn flat_grid(y0: f64, cells: usize) -> (Vec<V>, Vec<[u32; 3]>) {
    let (mut v, mut t) = (Vec::new(), Vec::new());
    let nz = 62usize;
    for j in 0..=cells {
        for k in 0..=nz {
            v.push(V::new(0.0, y0 + j as f64, k as f64 - nz as f64 / 2.0));
        }
    }
    let at = |j: usize, k: usize| (j * (nz + 1) + k) as u32;
    for j in 0..cells {
        for k in 0..nz {
            t.push([at(j, k), at(j + 1, k), at(j + 1, k + 1)]);
            t.push([at(j, k), at(j + 1, k + 1), at(j, k + 1)]);
        }
    }
    (v, t)
}

#[derive(Clone, Copy, PartialEq)]
enum Join {
    SplitPlain,
    SplitFixed,
    MergedFixed,
    MergedPlain,
    Slab,
}

const JOINS: [(Join, &str); 5] = [
    (Join::Slab, "one cuboid (the control)"),
    (Join::MergedFixed, "one mesh, FIX_INTERNAL_EDGES"),
    (Join::MergedPlain, "one mesh, no flag"),
    (Join::SplitFixed, "two meshes, FIX_INTERNAL_EDGES each"),
    (Join::SplitPlain, "two meshes, no flag"),
];

fn k7_seam_flat() {
    println!("\n== K7b: a seam between two flat meshes (synthetic, exactly level, no friction)");
    println!("   known answer: the body keeps its speed and its height; any kick is the mesh's artefact");
    let field = Field::Uniform(-V::X * G0);
    let (va, ta) = flat_grid(-62.0, 62);
    let (vb, tb) = flat_grid(0.0, 62);
    let slick = |d: Def| Def { friction: 0.0, can_sleep: false, ..d };
    for (name, def, speed, start_y, secs) in [
        ("capsule at 6 m/s", slick(WALKER), 6.0, -20.0, 6.5),
        ("crate at 6 m/s", slick(CRATE), 6.0, -20.0, 6.5),
        ("hull box at 10 m/s", slick(HULL), 10.0, -30.0, 6.0),
        ("hull box at rest (rock friction)", Def { can_sleep: false, ..HULL }, 0.0, -30.0, 6.0),
        ("crate at rest (rock friction)", Def { can_sleep: false, ..CRATE }, 0.0, -20.0, 6.0),
    ] {
        let lift = match def.shape {
            Shape::Box(h) => h[0],
            Shape::CapsuleX(hh, r) => hh + r,
            Shape::Ball(r) => r,
        };
        println!("   {name}");
        for (join, label) in JOINS {
            let mut w = new_world(MAIN);
            let fixed = TriMeshFlags::FIX_INTERNAL_EDGES;
            let none = TriMeshFlags::empty();
            let add = |w: &mut PhysicsWorld, v: &[V], t: &[[u32; 3]], f: TriMeshFlags| {
                w.insert_collider(
                    ColliderBuilder::trimesh_with_flags(v.to_vec(), t.to_vec(), f)
                        .expect("flat mesh")
                        .friction(def.friction)
                        .restitution(0.0),
                    None,
                );
            };
            match join {
                Join::Slab => add_slab(&mut w, V::ZERO, Rotation::IDENTITY, def.friction),
                Join::SplitPlain => {
                    add(&mut w, &va, &ta, none);
                    add(&mut w, &vb, &tb, none);
                }
                Join::SplitFixed => {
                    add(&mut w, &va, &ta, fixed);
                    add(&mut w, &vb, &tb, fixed);
                }
                Join::MergedFixed | Join::MergedPlain => {
                    let mut v = va.clone();
                    let base = v.len() as u32;
                    v.extend_from_slice(&vb);
                    let mut t = ta.clone();
                    t.extend(tb.iter().map(|x| [x[0] + base, x[1] + base, x[2] + base]));
                    add(&mut w, &v, &t, if join == Join::MergedFixed { fixed } else { none });
                }
            }
            let s = State {
                p: V::new(lift, start_y, 0.3),
                q: Rotation::IDENTITY,
                v: V::Y * speed,
                w: V::ZERO,
            };
            let h = insert(&mut w, &def, &s, false);
            let ticks = (secs / DT) as usize;
            let (mut v_up, mut dz, mut spin, mut v_min, mut v_max) = (0.0_f64, 0.0_f64, 0.0_f64, f64::MAX, 0.0_f64);
            // The first second is the settle onto the contact; the measure starts after it.
            for i in 0..ticks {
                world_forces(&mut w, MAIN.entry, &field);
                w.step();
                let b = &w.bodies[h];
                if i >= 50 {
                    v_up = v_up.max(b.linvel().x.abs());
                    dz = dz.max((b.translation().x - lift).abs());
                    spin = spin.max(b.angvel().length());
                    v_min = v_min.min(b.linvel().y);
                    v_max = v_max.max(b.linvel().y);
                }
            }
            let end = w.bodies[h].translation().y;
            println!(
                "      {label:<38} up-speed max {:.2e} m/s, height off max {:.4} mm, spin max {:.2e} rad/s, speed {:.6}..{:.6} m/s, end at {:+.2} m",
                v_up,
                dz * 1e3,
                spin,
                v_min,
                v_max,
                end
            );
        }
    }
}

/// K7e: a large flat face on a flat mesh. K7b found that the hull's box does not come to rest on a
/// mesh with FIX_INTERNAL_EDGES. This looks for the setting that is quiet at rest AND in a slide.
fn k7_big_face() {
    println!("\n== K7e: a large flat face on a flat mesh (the hull's box; at rest with rock friction, and in a slide at 10 m/s with none)");
    let field = Field::Uniform(-V::X * G0);
    let (va, ta) = flat_grid(-62.0, 124);
    #[derive(Clone, Copy)]
    struct Case {
        label: &'static str,
        flags: TriMeshFlags,
        coulomb: bool,
        substeps: usize,
        skin: f64,
        clustering: bool,
        recycling: bool,
        half: [f64; 3],
        mass: f64,
    }
    let fix = TriMeshFlags::FIX_INTERNAL_EDGES;
    let base = Case {
        label: "",
        flags: fix,
        coulomb: false,
        substeps: 4,
        skin: 0.0,
        clustering: true,
        recycling: true,
        half: [4.0, 15.0, 10.0],
        mass: 200_000.0,
    };
    let cases = [
        Case { label: "hull 20x30 m | FIX_INTERNAL_EDGES (K7b's setting)", ..base },
        Case { label: "hull 20x30 m | no flag", flags: TriMeshFlags::empty(), ..base },
        Case { label: "hull 20x30 m | FIX_INTERNAL_EDGES_TWO_SIDED", flags: TriMeshFlags::FIX_INTERNAL_EDGES_TWO_SIDED, ..base },
        Case { label: "hull 20x30 m | ORIENTED + MERGE (no fix)", flags: TriMeshFlags::ORIENTED.union(TriMeshFlags::MERGE_DUPLICATE_VERTICES), ..base },
        Case { label: "hull 20x30 m | FIX, Coulomb friction", coulomb: true, ..base },
        Case { label: "hull 20x30 m | FIX, 8 substeps", substeps: 8, ..base },
        Case { label: "hull 20x30 m | FIX, contact skin 0.02 m", skin: 0.02, ..base },
        Case { label: "hull 20x30 m | FIX, no contact clustering", clustering: false, ..base },
        Case { label: "hull 20x30 m | FIX, no contact recycling", recycling: false, ..base },
        Case { label: "hull 20x30 m | FIX, no clustering, no recycling", clustering: false, recycling: false, ..base },
        Case { label: "box 6x4 m, 5 t | FIX", half: [1.0, 3.0, 2.0], mass: 5_000.0, ..base },
        Case { label: "box 3x2 m, 1 t | FIX", half: [0.75, 1.5, 1.0], mass: 1_000.0, ..base },
        Case { label: "box 6x4 m, 5 t | no flag", flags: TriMeshFlags::empty(), half: [1.0, 3.0, 2.0], mass: 5_000.0, ..base },
    ];
    for c in cases {
        let mut out = String::new();
        for (speed, friction) in [(0.0, MU), (10.0, 0.0)] {
            let mut w = new_world(Tune { entry: Entry::Force, coulomb: c.coulomb, substeps: c.substeps });
            w.integration_parameters.contact_clustering = c.clustering;
            w.integration_parameters.contact_recycling = c.recycling;
            w.insert_collider(
                ColliderBuilder::trimesh_with_flags(va.clone(), ta.clone(), c.flags)
                    .expect("flat mesh")
                    .friction(friction)
                    .restitution(0.0),
                None,
            );
            let rb = RigidBodyBuilder::dynamic()
                .pose(Pose::from_translation(V::new(c.half[0], -20.0, 0.3)))
                .linvel(V::Y * speed)
                .can_sleep(false);
            let co = ColliderBuilder::cuboid(c.half[0], c.half[1], c.half[2])
                .mass(c.mass)
                .friction(friction)
                .restitution(0.0)
                .contact_skin(c.skin);
            let (h, _) = w.insert(rb, co);
            let (mut v_up, mut dz, mut spin, mut v_lo, mut v_hi) = (0.0_f64, 0.0_f64, 0.0_f64, f64::MAX, f64::MIN);
            let mut step_us = Vec::new();
            for i in 0..300 {
                world_forces(&mut w, Entry::Force, &field);
                let t0 = Instant::now();
                w.step();
                step_us.push(t0.elapsed().as_secs_f64() * 1e6);
                let b = &w.bodies[h];
                if i >= 50 {
                    v_up = v_up.max(b.linvel().x.abs());
                    dz = dz.max((b.translation().x - c.half[0]).abs());
                    spin = spin.max(b.angvel().length());
                    v_lo = v_lo.min(b.linvel().y);
                    v_hi = v_hi.max(b.linvel().y);
                }
            }
            out += &format!(
                " | {}: up-speed {:.1e} m/s, height {:.3} mm, spin {:.1e}, speed {:.3}..{:.3}, step {:.0} us",
                if speed == 0.0 { "rest" } else { "slide" },
                v_up,
                dz * 1e3,
                spin,
                v_lo,
                v_hi,
                median(step_us)
            );
        }
        println!("   {:<52}{out}", c.label);
    }
}

/// K7f (scratch): the face's size against the engine's clustering, and a hull whose box is made
/// of pieces (one collider a piece on one body). Rest with rock friction, a slide at 10 m/s with
/// none, and the sliding acceleration under a tilted pull (45 and 60 degrees).
fn k7_face_sizes() {
    println!("\n== K7f: the face's size and a hull of pieces on a flat mesh (1 m cells, FIX_INTERNAL_EDGES)");
    let (va, ta) = flat_grid(-62.0, 124);
    // A control: the box's place against the mesh's lines (the first runs had the y edges on lines).
    let env_f = |k: &str| std::env::var(k).ok().and_then(|v| v.parse::<f64>().ok()).unwrap_or(0.0);
    let (shift_y, shift_z) = (env_f("SPIKE_SHIFT_Y"), env_f("SPIKE_SHIFT_Z"));
    println!("   the box's shift against the first runs: y {shift_y} m, z {shift_z} m");
    // (label, the whole box's half sizes, the mass, pieces along y, pieces along z)
    let cases: [(&str, [f64; 3], f64, usize, usize); 12] = [
        ("box 6x4 m, one piece", [1.0, 3.0, 2.0], 5_000.0, 1, 1),
        ("box 8x8 m, one piece", [2.0, 4.0, 4.0], 20_000.0, 1, 1),
        ("box 10x10 m, one piece", [2.0, 5.0, 5.0], 30_000.0, 1, 1),
        ("box 12x12 m, one piece", [2.0, 6.0, 6.0], 40_000.0, 1, 1),
        ("box 16x16 m, one piece", [3.0, 8.0, 8.0], 80_000.0, 1, 1),
        ("hull 30x20 m, one piece", [4.0, 15.0, 10.0], 200_000.0, 1, 1),
        ("hull 30x20 m, 6 pieces of 10x10 m", [4.0, 15.0, 10.0], 200_000.0, 3, 2),
        ("hull 30x20 m, 24 pieces of 5x5 m", [4.0, 15.0, 10.0], 200_000.0, 6, 4),
        ("hull 30x20 m, 96 pieces of 2.5x2.5 m", [4.0, 15.0, 10.0], 200_000.0, 12, 8),
        ("hull 30x20 m, 150 pieces of 2x2 m", [4.0, 15.0, 10.0], 200_000.0, 15, 10),
        ("hull 30x20 m, 600 pieces of 1x1 m", [4.0, 15.0, 10.0], 200_000.0, 30, 20),
        ("box 6x4 m, 24 pieces of 1x1 m", [1.0, 3.0, 2.0], 5_000.0, 6, 4),
    ];
    for clustering in [true, false] {
        println!("   -- the engine's contact clustering {}", if clustering { "ON (the default)" } else { "OFF" });
        for (label, half, mass, ny, nz) in cases {
            let mut out = String::new();
            // (the start speed, the friction, the pull's tilt in degrees, the run's ticks)
            for (speed, friction, tilt, ticks) in
                [(0.0, MU, 0.0_f64, 300_usize), (10.0, 0.0, 0.0, 300), (0.0, MU, 45.0, 250), (0.0, MU, 60.0, 200)]
            {
                let th = tilt.to_radians();
                let field = Field::Uniform((-V::X * th.cos() + V::Y * th.sin()) * G0);
                let mut w = new_world(Tune { entry: Entry::Force, coulomb: false, substeps: 4 });
                w.integration_parameters.contact_clustering = clustering;
                w.insert_collider(
                    ColliderBuilder::trimesh_with_flags(va.clone(), ta.clone(), TriMeshFlags::FIX_INTERNAL_EDGES)
                        .expect("flat mesh")
                        .friction(friction)
                        .restitution(0.0),
                    None,
                );
                let rb = RigidBodyBuilder::dynamic()
                    .pose(Pose::from_translation(V::new(half[0], -20.0 + shift_y, 0.3 + shift_z)))
                    .linvel(V::Y * speed)
                    .can_sleep(false);
                let (py, pz) = (half[1] / ny as f64, half[2] / nz as f64);
                let piece_mass = mass / (ny * nz) as f64;
                let mut body = None;
                for iy in 0..ny {
                    for iz in 0..nz {
                        let off = V::new(
                            0.0,
                            -half[1] + py * (2 * iy + 1) as f64,
                            -half[2] + pz * (2 * iz + 1) as f64,
                        );
                        let co = ColliderBuilder::cuboid(half[0], py, pz)
                            .translation(off)
                            .mass(piece_mass)
                            .friction(friction)
                            .restitution(0.0);
                        match body {
                            None => {
                                let (h, _) = w.insert(rb.clone(), co);
                                body = Some(h);
                            }
                            Some(h) => {
                                w.insert_collider(co, Some(h));
                            }
                        }
                    }
                }
                let h = body.expect("a piece");
                let (mut v_up, mut dz, mut spin) = (0.0_f64, 0.0_f64, 0.0_f64);
                let (mut v_mid, mut v_end) = (0.0, 0.0);
                let mut step_us = Vec::new();
                for i in 0..ticks {
                    world_forces(&mut w, Entry::Force, &field);
                    let t0 = Instant::now();
                    w.step();
                    step_us.push(t0.elapsed().as_secs_f64() * 1e6);
                    let b = &w.bodies[h];
                    if i >= 50 {
                        v_up = v_up.max(b.linvel().x.abs());
                        dz = dz.max((b.translation().x - half[0]).abs());
                        spin = spin.max(b.angvel().length());
                    }
                    if i + 1 == ticks / 2 {
                        v_mid = b.linvel().y;
                    }
                    if i + 1 == ticks {
                        v_end = b.linvel().y;
                    }
                }
                if tilt == 0.0 {
                    out += &format!(
                        " | {}: up-speed {:.1e} m/s, height {:.3} mm, spin {:.1e}, step {:.0} us",
                        if speed == 0.0 { "rest" } else { "slide" },
                        v_up,
                        dz * 1e3,
                        spin,
                        median(step_us)
                    );
                } else {
                    let a = (v_end - v_mid) / ((ticks - ticks / 2) as f64 * DT);
                    let want = G0 * (th.sin() - MU * th.cos());
                    let mu_eff = (th.sin() - a / G0) / th.cos();
                    out += &format!(
                        " | {tilt:.0} deg: a {:.4} (law {want:.4}, {:+.2} %), friction {:+.2} %, up-speed {:.1e}",
                        a,
                        (a / want - 1.0) * 100.0,
                        (mu_eff / MU - 1.0) * 100.0,
                        v_up
                    );
                }
            }
            println!("   {label:<38}{out}");
        }
    }
}

/// The legs: a bounded push of the level velocity toward `e · speed` (the spike's own stand-in).
/// It enters as a force, after `world_forces` (which resets the tick's forces).
fn legs(w: &mut PhysicsWorld, h: RigidBodyHandle, up: V, e: V, speed: f64, a_max: f64) {
    let b = &mut w.bodies[h];
    let v = b.linvel();
    let level = v - up * v.dot(up);
    let want = (e - up * e.dot(up)).normalize() * speed;
    let mut dv = want - level;
    let cap = a_max * DT;
    if dv.length() > cap {
        dv *= cap / dv.length();
    }
    let m = b.mass();
    b.add_force(dv * (m / DT), true);
}

fn k7_walk(g: &Ground) {
    println!("\n== K7c: a capsule walks across the edges of meshes on the recipe's relief (gentle ground)");
    println!("   pass: no vertical kick over one fine cell a tick (0.98 mm a tick = 0.049 m/s) at an edge beyond the relief's own");
    let mid = g.chunks.len() / 2;
    let (a, b) = (&g.chunks[mid], &g.chunks[mid + 1]);
    let (e1, _) = g.tangent();
    let field = Field::Radial { centre: V::ZERO };
    // The chunk seam's place along the walk: between the two chunks' vertex sets.
    let along = |p: V| (p - g.p0).dot(e1);
    let a_max = a.verts.iter().map(|p| along(*p)).fold(f64::MIN, f64::max);
    let b_min = b.verts.iter().map(|p| along(*p)).fold(f64::MAX, f64::min);
    let seam = (a_max + b_min) / 2.0;
    println!("   the chunks' seam stands {seam:.2} m along the walk from the middle chunk's centre");
    let fixed = TriMeshFlags::FIX_INTERNAL_EDGES;
    let none = TriMeshFlags::empty();
    #[derive(Clone, Copy)]
    enum Cut {
        One,
        Chunks,
        Tiles(f64),
    }
    for speed in [1.4_f64, 6.0] {
        let mut paths: Vec<(String, Vec<(f64, V, V)>, f64)> = Vec::new();
        for (label, cut, flags) in [
            ("one mesh, FIX_INTERNAL_EDGES".to_string(), Cut::One, fixed),
            ("a mesh for each chunk, FIX_INTERNAL_EDGES".to_string(), Cut::Chunks, fixed),
            ("tiles of 15.5 m, FIX_INTERNAL_EDGES".to_string(), Cut::Tiles(15.5), fixed),
            ("tiles of 7.75 m, FIX_INTERNAL_EDGES".to_string(), Cut::Tiles(7.75), fixed),
            ("a mesh for each chunk, no flag".to_string(), Cut::Chunks, none),
        ] {
            let mut w = new_world(MAIN);
            match cut {
                Cut::One => {
                    let (v, t) = merged(&[a, b]);
                    w.insert_collider(mesh_collider(&v, &t, a.centre, flags), None);
                }
                Cut::Chunks => {
                    w.insert_collider(mesh_collider(&a.verts, &a.tris, a.centre, flags), None);
                    w.insert_collider(mesh_collider(&b.verts, &b.tris, b.centre, flags), None);
                }
                Cut::Tiles(m) => {
                    for (v, t, o) in g.tiles(&[a, b], m) {
                        w.insert_collider(mesh_collider(&v, &t, o, flags), None);
                    }
                }
            }
            let q = g.p0 + e1 * (seam - 14.0);
            let s = State {
                p: q.normalize() * (g.height(q) + 0.95),
                q: Rotation::from_rotation_arc(V::X, q.normalize()),
                v: V::ZERO,
                w: V::ZERO,
            };
            let def = Def { friction: 0.0, can_sleep: false, ..WALKER };
            let h = insert(&mut w, &def, &s, false);
            let ticks = (28.0 / speed / DT) as usize + 100;
            let mut path = Vec::new();
            let mut step_us = Vec::new();
            for _ in 0..ticks {
                world_forces(&mut w, MAIN.entry, &field);
                let up = w.bodies[h].translation().normalize();
                legs(&mut w, h, up, e1, speed, 8.0);
                let t0 = Instant::now();
                w.step();
                step_us.push(t0.elapsed().as_secs_f64() * 1e6);
                let body = &w.bodies[h];
                path.push((along(body.translation()), body.translation(), body.linvel()));
            }
            paths.push((label, path, median(step_us)));
        }
        println!("   walk at {speed} m/s");
        let reference = paths[0].1.clone();
        for (label, path, step_us) in &paths {
            let mut near = Vec::new();
            let mut all = Vec::new();
            let mut gap = Vec::new();
            for k in 50..path.len() {
                let up = path[k].1.normalize();
                let jump = (path[k].2.dot(up) - path[k - 1].2.dot(up)).abs();
                all.push(jump);
                if (path[k].0 - seam).abs() < 1.0 {
                    near.push(jump);
                }
                // The capsule's lowest point over the drawn ground under its centre.
                gap.push(path[k].1.length() - 0.9 - g.height(path[k].1));
            }
            let diff = path
                .iter()
                .zip(&reference)
                .map(|(x, y)| (x.1 - y.1).length())
                .fold(0.0_f64, f64::max);
            println!(
                "      {label:<42} walked {:.2} m; up-speed change a tick: median {:.4}, p95 {:.4}, max {:.4} m/s; within 1 m of the chunks' seam max {:.4} m/s; path off the one-mesh run max {:.3} mm; the capsule's foot over the ground under its centre {:+.3}..{:+.3} m; step {:.1} us",
                path.last().map_or(0.0, |x| x.0) - path[0].0,
                pct(&all, 0.5),
                pct(&all, 0.95),
                all.iter().fold(0.0_f64, |a, b| a.max(*b)),
                near.iter().fold(0.0_f64, |a, b| a.max(*b)),
                diff * 1e3,
                gap.iter().fold(f64::MAX, |a, b| a.min(*b)),
                gap.iter().fold(f64::MIN, |a, b| a.max(*b)),
                step_us
            );
        }
    }
}

fn k7_fast(g: &Ground) {
    println!("\n== K7d: a fast body against the mesh (3x3 chunk meshes, FIX_INTERNAL_EDGES; the engine's automatic sweep against fixed colliders)");
    println!("   pass: no body passes through the surface. For each case 16 launches from 40 m; each tick's path is sampled every 0.5 m.");
    println!("   through = the whole body was inside rock at a sample; touched = the ground changed its velocity; left = it left the 3x3 block; start in rock = launch skipped");
    let (e1, e2) = g.tangent();
    let field = Field::Radial { centre: V::ZERO };
    let colliders: Vec<ColliderBuilder> = g
        .chunks
        .iter()
        .map(|c| mesh_collider(&c.verts, &c.tris, c.centre, TriMeshFlags::FIX_INTERNAL_EDGES))
        .collect();
    let reach = (g.width as f64) * 31.0 - 4.0;
    for (name, def) in [
        ("ball r 0.25 m, 10 kg", Def { shape: Shape::Ball(0.25), mass: 10.0, ..CRATE }),
        ("crate 1 m, 100 kg", CRATE),
        ("hull 20x8x30 m, 200 t", HULL),
    ] {
        for ccd_on in [false, true] {
            println!("   {name} | bullet CCD {}", if ccd_on { "on" } else { "off" });
            for speed in [250.0_f64, 1_000.0, 3_000.0, 7_000.0] {
                let mut line = format!("      {speed:>5.0} m/s:");
                for dive_deg in [90.0_f64, 45.0, 20.0] {
                    let (mut through, mut touched_n, mut left, mut skipped, mut embedded) = (0, 0, 0, 0, 0);
                    let mut worst_depth: f64 = 0.0;
                    for k in 0..16 {
                        let (i, j) = ((k % 4) as f64, (k / 4) as f64);
                        let target = g.p0 + e1 * (i * 7.0 - 10.5 + 0.37) + e2 * (j * 7.0 - 10.5 + 0.21);
                        let surf = target.normalize() * g.height(target);
                        let up = surf.normalize();
                        let th = dive_deg.to_radians();
                        let dir = e1 * th.cos() - up * th.sin();
                        let size = bound_radius(&def);
                        let start = surf - dir * 40.0 + up * size;
                        if g.in_rock(start) || g.in_rock(start - up * size) {
                            skipped += 1;
                            continue;
                        }
                        let mut w = new_world(MAIN);
                        for c in &colliders {
                            w.insert_collider(c.clone(), None);
                        }
                        let d = Def { can_sleep: false, ccd: ccd_on, ..def };
                        let s = State {
                            p: start,
                            q: Rotation::from_rotation_arc(V::X, up),
                            v: dir * speed,
                            w: V::ZERO,
                        };
                        let h = insert(&mut w, &d, &s, false);
                        let mut prev = start;
                        let (mut passed, mut touched, mut gone) = (false, false, false);
                        'run: for _ in 0..150 {
                            world_forces(&mut w, MAIN.entry, &field);
                            w.step();
                            let p = w.bodies[h].translation();
                            let v = w.bodies[h].linvel();
                            if v.length() < 0.9 * speed || v.normalize().dot(dir) < 0.99 {
                                touched = true;
                            }
                            let n = ((p - prev).length() / 0.5).ceil().max(1.0) as usize;
                            for m in 1..=n {
                                let at = prev + (p - prev) * (m as f64 / n as f64);
                                let off = at - g.p0;
                                if (off - g.up * off.dot(g.up)).length() > reach {
                                    gone = true;
                                    break 'run;
                                }
                                if g.in_rock(at) && g.in_rock(at + at.normalize() * (size + 0.5)) {
                                    passed = true;
                                    break 'run;
                                }
                            }
                            prev = p;
                        }
                        if passed {
                            through += 1;
                        } else {
                            if touched {
                                touched_n += 1;
                            }
                            if gone {
                                left += 1;
                            } else {
                                // Where it ends: its centre under the surface means that it is embedded.
                                let p = w.bodies[h].translation();
                                if g.in_rock(p) {
                                    embedded += 1;
                                    worst_depth = worst_depth.max(g.height(p) - p.length());
                                }
                            }
                        }
                    }
                    line += &format!(
                        " [dive {dive_deg:.0} deg: through {through}, touched {touched_n}, left {left}, ends in rock {embedded} ({worst_depth:.2} m), skipped {skipped}]"
                    );
                }
                println!("{line}");
            }
        }
    }
}

// ------------------------------------------------------------------------------------------------
// K2: the same inputs, the same bytes.
// ------------------------------------------------------------------------------------------------

fn k2_run(g: &Ground, tune: Tune) -> (u64, u64, usize) {
    let (e1, e2) = g.tangent();
    let rot = Rotation::from_mat3(&rapier3d_f64::glamx::DMat3::from_cols(g.up, e1, e2));
    let field = Field::Radial { centre: V::ZERO };
    let mut w = new_world(tune);
    g.add_to(&mut w, TriMeshFlags::FIX_INTERNAL_EDGES);
    let mut hs = Vec::new();
    let place = |along: f64, across: f64, lift: f64| {
        let q = g.p0 + e1 * along + e2 * across;
        State { p: q.normalize() * (g.height(q) + lift), q: rot, v: V::ZERO, w: V::ZERO }
    };
    hs.push(insert(&mut w, &HULL, &place(0.0, 0.0, 9.0), false));
    for k in 0..40 {
        let (i, j) = (f64::from(k % 8), f64::from(k / 8));
        let mut s = place(i * 3.1 - 11.0, j * 2.7 - 6.0, 14.0 + f64::from(k % 5) * 1.3);
        s.w = V::new(0.3 * i, -0.2 * j, 0.1);
        hs.push(insert(&mut w, &CRATE, &s, false));
    }
    let walker = insert(&mut w, &Def { friction: 0.0, ..WALKER }, &place(-35.0, 8.0, 1.0), false);
    hs.push(walker);
    let (mut bits, mut record) = (Fnv::new(), Fnv::new());
    let mut contacts = 0usize;
    for _ in 0..600 {
        world_forces(&mut w, tune.entry, &field);
        let up = w.bodies[walker].translation().normalize();
        legs(&mut w, walker, up, e1, 1.4, 3.0);
        w.step();
        for h in &hs {
            let s = read_state(&w.bodies[*h]);
            bits.state_bits(&s);
            record.record(&s);
        }
        contacts += w.contact_pairs().filter(|p| p.has_any_active_contact()).count();
    }
    (bits.0, record.0, contacts)
}

fn k2(g: &Ground) {
    println!("\n== K2: the same inputs twice (hull + 40 tumbling crates + a walker on the recipe's relief, 600 ticks)");
    println!("   pass: zero differing bytes. Run this command in a second process and compare the lines.");
    for tune in [KICK, FORCE] {
        let a = k2_run(g, tune);
        let b = k2_run(g, tune);
        println!(
            "   {:?}: state bits {:016x} / {:016x}; record bytes {:016x} / {:016x}; active contact pairs summed {} -> {}",
            tune.entry,
            a.0,
            b.0,
            a.1,
            b.1,
            a.2,
            if a.0 == b.0 && a.1 == b.1 { "THE SAME" } else { "DIFFERENT" }
        );
    }
}

// ------------------------------------------------------------------------------------------------
// K6: the hand-over between our step and the engine.
// ------------------------------------------------------------------------------------------------

/// The spike's copy of the law for a lone body: the pull, the turning frame, an own push, drag.
#[derive(Clone, Copy)]
struct Law {
    gm: f64,
    centre: V,
    omega: V,
    push: V,
    drag_per_m: f64,
}

impl Law {
    fn acc(&self, x: V) -> V {
        let d = x - self.centre;
        let r2 = d.length_squared();
        -d * (self.gm / (r2 * r2.sqrt())) + self.push - self.omega.cross(self.omega.cross(d))
    }
    fn kick(&self, x: V, v: V, h: f64) -> V {
        v + self.acc(x) * h
    }
    /// The exact Coriolis turn of the velocity over `h`.
    fn turn(&self, v: V, h: f64) -> V {
        let w = self.omega.length();
        if w == 0.0 {
            return v;
        }
        Rotation::from_axis_angle(self.omega / w, -2.0 * w * h) * v
    }
    /// The exact quadratic drag over `h`.
    fn drag(&self, v: V, h: f64) -> V {
        v / (1.0 + self.drag_per_m * v.length() * h)
    }
    /// The first half of a tick's velocity map (before the drift).
    fn first(&self, x: V, v: V, dt: f64) -> V {
        self.drag(self.turn(self.kick(x, v, dt / 2.0), dt / 2.0), dt / 2.0)
    }
    /// The second half of a tick's velocity map (after the drift).
    fn second(&self, x: V, v: V, dt: f64) -> V {
        self.kick(x, self.turn(self.drag(v, dt / 2.0), dt / 2.0), dt / 2.0)
    }
    /// One tick of a lone body: the split step of the design §5.1.
    fn step(&self, x: V, v: V, dt: f64) -> (V, V) {
        let v1 = self.first(x, v, dt);
        let x1 = x + v1 * dt;
        (x1, self.second(x1, v1, dt))
    }
    /// The velocity map between two drifts: the old tick's second half, then the new tick's first half.
    fn between(&self, x: V, v: V, dt: f64) -> V {
        self.first(x, self.second(x, v, dt), dt)
    }
}

#[derive(Clone, Copy, PartialEq, Debug)]
enum Handover {
    /// The engine takes the record's velocity as it is, and the record takes the engine's.
    KickPlain,
    /// The first half map at the entry, the between map at each tick, the second half at the exit.
    KickHalf,
    /// The tick's velocity change as a force; no conversion.
    ForcePlain,
    /// The tick's velocity change as a force. The engine's velocity lags the tick's end by half a
    /// substep of that change, so the edge converts: minus at the entry, plus at the exit.
    ForceHalf,
}

/// `ticks` ticks of one free body inside the engine, from and to our record's convention.
fn engine_leg(law: &Law, mut x: V, mut v: V, ticks: usize, how: Handover) -> (V, V) {
    let force = matches!(how, Handover::ForcePlain | Handover::ForceHalf);
    let tune = if force { FORCE } else { KICK };
    let lag = 1.0 / (2.0 * tune.substeps as f64);
    if how == Handover::ForceHalf && ticks > 0 {
        v -= (law.between(x, v, DT) - v) * lag;
    }
    let mut w = new_world(tune);
    let def = Def { shape: Shape::Ball(0.5), mass: 100.0, friction: MU, lock_rot: false, can_sleep: false, ccd: false };
    let h = insert(&mut w, &def, &State { p: x, q: Rotation::IDENTITY, v, w: V::ZERO }, false);
    for i in 0..ticks {
        let b = &mut w.bodies[h];
        match how {
            Handover::KickPlain => b.set_linvel(law.between(x, v, DT), true),
            Handover::KickHalf => {
                let v_in = if i == 0 { law.first(x, v, DT) } else { law.between(x, v, DT) };
                b.set_linvel(v_in, true);
            }
            Handover::ForcePlain | Handover::ForceHalf => {
                if i == 0 {
                    b.set_linvel(v, true);
                }
                let dv = law.between(x, v, DT) - v;
                b.reset_forces(true);
                b.add_force(dv * (100.0 / DT), true);
            }
        }
        w.step();
        let b = &w.bodies[h];
        x = b.translation();
        v = b.linvel();
    }
    if how == Handover::KickHalf && ticks > 0 {
        v = law.second(x, v, DT);
    }
    if how == Handover::ForceHalf && ticks > 0 {
        v += (law.between(x, v, DT) - v) * lag;
    }
    (x, v)
}

fn k6() {
    println!("\n== K6: the hand-over between our step and the engine (one free body, 10 s, the realm's frame)");
    println!("   pass: no step in velocity beyond rounding; the path difference reported");
    let high = (V::new(R_HOME + 2_000.0, 0.0, 0.0), V::new(-20.0, 150.0, 30.0));
    for (name, law, (x0, v0)) in [
        (
            "the pull alone",
            Law { gm: GM, centre: V::ZERO, omega: V::ZERO, push: V::ZERO, drag_per_m: 0.0 },
            high,
        ),
        (
            "the pull, the home planet's turn, a 5 m/s2 push, drag 0.002 /m",
            Law {
                gm: GM,
                centre: V::ZERO,
                omega: V::new(0.0, 0.0, 2.420_36e-5),
                push: V::new(0.0, 3.0, 4.0),
                drag_per_m: 0.002,
            },
            high,
        ),
        (
            "a stress case: a station's frame that turns at 0.1 rad/s, no pull, a 30 m/s2 push, drag 0.01 /m, 500 m from the axis",
            Law {
                gm: 0.0,
                centre: V::ZERO,
                omega: V::new(0.0, 0.0, 0.1),
                push: V::new(0.0, 18.0, 24.0),
                drag_per_m: 0.01,
            },
            (V::new(500.0, 0.0, 0.0), V::new(-20.0, 30.0, 10.0)),
        ),
    ] {
        println!("   {name}");
        // Our lone step for 500 ticks, and the same law at a 64th of the tick (the reference).
        let (mut x, mut v) = (x0, v0);
        for _ in 0..500 {
            (x, v) = law.step(x, v, DT);
        }
        let (mut xf, mut vf) = (x0, v0);
        for _ in 0..500 * 64 {
            (xf, vf) = law.step(xf, vf, DT / 64.0);
        }
        println!(
            "      our split step at the tick against the same law at 1/64 tick: place {:.3e} m, velocity {:.3e} m/s",
            (x - xf).length(),
            (v - vf).length()
        );
        for how in [Handover::KickPlain, Handover::KickHalf, Handover::ForcePlain, Handover::ForceHalf] {
            // Ten seconds inside the engine.
            let (xe, ve) = engine_leg(&law, x0, v0, 500, how);
            // Our step, the engine, our step, the engine: 100, 150, 100, 150 ticks.
            let (mut xs, mut vs) = (x0, v0);
            for (k, n) in [100usize, 150, 100, 150].into_iter().enumerate() {
                if k % 2 == 0 {
                    for _ in 0..n {
                        (xs, vs) = law.step(xs, vs, DT);
                    }
                } else {
                    (xs, vs) = engine_leg(&law, xs, vs, n, how);
                }
            }
            println!(
                "      {how:?}: in the engine for 10 s: place off our step {:.3e} m, velocity off {:.3e} m/s; switched four times: place off {:.3e} m, velocity off {:.3e} m/s",
                (xe - x).length(),
                (ve - v).length(),
                (xs - x).length(),
                (vs - v).length()
            );
        }
    }
}

// ------------------------------------------------------------------------------------------------
// K8: resting bodies and the tick.
// ------------------------------------------------------------------------------------------------

fn k8() {
    println!("\n== K8: do resting bodies cost tick time? (crates on a flat pad, 5 m apart)");
    println!("   pass: the tick cost does not grow with the count of resting bodies");
    let field = Field::Uniform(-V::X * G0);
    for entry in [Entry::Kick, Entry::Force] {
        for n in [1usize, 100, 600, 2_400] {
            let tune = Tune { entry, coulomb: false, substeps: 4 };
            let side = (n as f64).sqrt().ceil() as usize;
            let build = |can_sleep: bool| {
                let before = live();
                let mut w = new_world(tune);
                add_slab(&mut w, V::ZERO, Rotation::IDENTITY, MU);
                for k in 0..n {
                    let s = State {
                        p: V::new(0.5, (k % side) as f64 * 5.0, (k / side) as f64 * 5.0),
                        q: Rotation::IDENTITY,
                        v: V::ZERO,
                        w: V::ZERO,
                    };
                    let _ = insert(&mut w, &Def { can_sleep, ..CRATE }, &s, false);
                }
                (w, live() - before)
            };
            // Awake: no sleep allowed.
            let (mut w, _) = build(false);
            run(&mut w, entry, &field, 100);
            let mut awake = Vec::new();
            for _ in 0..200 {
                world_forces(&mut w, entry, &field);
                let t0 = Instant::now();
                w.step();
                awake.push(t0.elapsed().as_secs_f64() * 1e6);
            }
            // Asleep: the engine's own sleep.
            let (mut w, bytes) = build(true);
            let mut asleep_at = None;
            for i in 0..500 {
                world_forces(&mut w, entry, &field);
                w.step();
                if asleep_at.is_none() && awake_dynamic(&w).is_empty() {
                    asleep_at = Some(i);
                }
            }
            let (mut asleep, mut ours) = (Vec::new(), Vec::new());
            for _ in 0..200 {
                let t0 = Instant::now();
                world_forces(&mut w, entry, &field);
                let t1 = Instant::now();
                w.step();
                asleep.push(t1.elapsed().as_secs_f64() * 1e6);
                ours.push((t1 - t0).as_secs_f64() * 1e6);
            }
            // One walker awake among the sleepers.
            let s = State { p: V::new(0.9, -3.0, 0.0), q: Rotation::IDENTITY, v: V::ZERO, w: V::ZERO };
            let h = insert(&mut w, &Def { friction: 0.0, can_sleep: false, ..WALKER }, &s, false);
            let mut with_walker = Vec::new();
            for _ in 0..200 {
                world_forces(&mut w, entry, &field);
                // The walker walks along Z beside the first row of crates.
                legs(&mut w, h, V::X, V::Z, 1.4, 3.0);
                let t0 = Instant::now();
                w.step();
                with_walker.push(t0.elapsed().as_secs_f64() * 1e6);
            }
            println!(
                "   {entry:?} | {n:>5} crates: awake {:>8.1} us a step ({:.2} us a crate); all asleep at tick {asleep_at:?}: {:>7.2} us a step + {:.2} us our scan; with one walker awake {:>7.2} us; {:.1} KB a crate",
                median(awake.clone()),
                median(awake) / n as f64,
                median(asleep),
                median(ours),
                median(with_walker),
                bytes as f64 / n as f64 / 1024.0
            );
        }
    }
}

// ------------------------------------------------------------------------------------------------
// The engine's own clamps (found in its source).
// ------------------------------------------------------------------------------------------------

fn clamps() {
    println!("\n== The engine's clamps (read in its source, shown here)");
    for (label, lift_linear, fast_spin) in
        [("the engine's defaults", false, false), ("both clamps lifted", true, true)]
    {
        let mut w = PhysicsWorld::default();
        w.gravity = V::ZERO;
        w.integration_parameters.dt = DT;
        if lift_linear {
            w.integration_parameters.normalized_max_linear_velocity = f64::MAX;
        }
        let rb = RigidBodyBuilder::dynamic()
            .linvel(V::X * 7_000.0)
            .angvel(V::Z * 100.0)
            .can_sleep(false)
            .allow_fast_rotation(fast_spin);
        let (h, _) = w.insert(rb, ColliderBuilder::ball(0.5).mass(100.0));
        w.step();
        let b = &w.bodies[h];
        println!(
            "   {label}: a body enters at 7 000 m/s with a spin of 100 rad/s; after one step: {:.1} m/s, {:.2} rad/s",
            b.linvel().length(),
            b.angvel().length()
        );
    }
}

// ------------------------------------------------------------------------------------------------
// The lone body's step and the record's grids (our own code; the design §3.3 and §5.1).
// ------------------------------------------------------------------------------------------------

fn lone() {
    println!("\n== L1: the lone body's split step and the record's grids (our own code, no engine)");
    let pull = Law { gm: GM, centre: V::ZERO, omega: V::ZERO, push: V::ZERO, drag_per_m: 0.0 };
    // G-FALL: 100 m in the planet's frame at the equator (the turn's centrifugal term included).
    let omega = V::new(0.0, 0.0, 2.420_36e-5);
    let fall = Law { omega, ..pull };
    for dt in [DT, DT / 2.0] {
        let (mut x, mut v) = (V::new(R_HOME + 100.0, 0.0, 0.0), V::ZERO);
        let mut t = 0.0;
        let mut prev = (x, t);
        while x.x > R_HOME {
            prev = (x, t);
            (x, v) = fall.step(x, v, dt);
            t += dt;
        }
        // The crossing time inside the last step, by a straight line between the step's two ends.
        let frac = (prev.0.x - R_HOME) / (prev.0.x - x.x);
        let g_eff = G0 - omega.length_squared() * R_HOME;
        println!(
            "   G-FALL 100 m at dt {dt}: {:.4} s (the closed form sqrt(2h/g_eff) {:.4} s with g_eff {:.4})",
            prev.1 + frac * dt,
            (200.0 / g_eff).sqrt(),
            g_eff
        );
    }
    // G-ORBIT: a circle at 400 km in the inertial frame; one turn; with and without the record's grids.
    let r = R_HOME + 400_000.0;
    let speed = (GM / r).sqrt();
    let period = 2.0 * std::f64::consts::PI * (r * r * r / GM).sqrt();
    println!("   G-ORBIT 400 km: closed form period {period:.1} s, speed {speed:.1} m/s");
    for (label, dt, rounded) in [
        ("at the tick, f64", DT, false),
        ("at the tick, rounded to the record's grids each tick", DT, true),
        ("at half the tick, f64", DT / 2.0, false),
    ] {
        let (mut x, mut v) = (V::new(r, 0.0, 0.0), V::new(0.0, speed, 0.0));
        let ticks = (period / dt).round() as usize;
        let (mut r_min, mut r_max) = (f64::MAX, 0.0_f64);
        for _ in 0..ticks {
            (x, v) = pull.step(x, v, dt);
            if rounded {
                let s = round_state(&State { p: x, q: Rotation::IDENTITY, v, w: V::ZERO });
                x = s.p;
                v = s.v;
            }
            r_min = r_min.min(x.length());
            r_max = r_max.max(x.length());
        }
        let e0 = 0.5 * speed * speed - GM / r;
        let e1 = 0.5 * v.length_squared() - GM / x.length();
        // The place where the closed form puts the body after the stepped time.
        let ang = ticks as f64 * dt / period * 2.0 * std::f64::consts::PI;
        let want = V::new(r * ang.cos(), r * ang.sin(), 0.0);
        println!(
            "      one turn {label}: radius {:+.4}..{:+.4} m off, energy {:+.2e} (relative), place off the closed form {:.4} m",
            r_min - r,
            r_max - r,
            (e1 - e0) / e0.abs(),
            (x - want).length()
        );
    }
}

// ------------------------------------------------------------------------------------------------

fn main() {
    let what = std::env::args().nth(1).unwrap_or_else(|| "all".to_string());
    let wants = |k: &str| what == "all" || what == k;
    println!(
        "spike-physics-rapier: rapier3d-f64 0.36.1, {}; tick {DT} s; both of the engine's clamps lifted (speed, spin); contact clustering {}; load average {}",
        if cfg!(feature = "engine-determinism") {
            "WITH the engine's enhanced-determinism feature"
        } else {
            "WITHOUT the engine's enhanced-determinism feature (the spike's default since the reviews)"
        },
        if clustering_off() { "OFF (SPIKE_CLUSTERING=off)" } else { "on (the engine's default)" },
        load_average()
    );
    if wants("clamps") {
        clamps();
    }
    if wants("lone") {
        lone();
    }
    if wants("k6") {
        k6();
    }
    if wants("k4") {
        k4(V::ZERO, "the realm's own frame (the box stands at 6.4e6 m)");
        k4(-V::X * R_HOME, "a local origin at the box");
        k4_mesh();
    }
    if what == "k4m" {
        k4_mesh();
    }
    if what == "k7f" {
        k7_face_sizes();
    }
    if wants("k8") {
        k8();
    }
    if wants("k7b") || wants("k7") {
        k7_seam_flat();
    }
    if wants("k7e") || wants("k7") {
        k7_big_face();
    }
    if what == "x4" {
        x4();
    }
    let needs_ground = ["all", "k2", "k3", "k7", "k7a", "k7c", "k7d", "x7", "x7t"].contains(&what.as_str());
    if needs_ground {
        let body = vd_terrain::home::home_planet();
        let t0 = Instant::now();
        let (place, relief, tris) = Ground::gentle_place(&body, true);
        println!(
            "\n-- the recipe's ground (rung 0, face +X; the ladder's radius {:.0} m). The scan for gentle ground took {:.1} s: chunk column ({}, {}), relief {relief:.2} m, {tris} triangles",
            body.ladder().radius_m(),
            t0.elapsed().as_secs_f64(),
            place.0,
            place.1
        );
        let g = Ground::load(&body, place, 1);
        if wants("k7a") || wants("k7") {
            k7_cost(&body, &g, place, "gentle ground");
            let steep_place = Ground::face_middle(&body);
            let steep = Ground::load(&body, steep_place, 1);
            k7_cost(&body, &steep, steep_place, "steep ground with caves (the face's middle)");
        }
        if wants("k7c") || wants("k7") {
            k7_walk(&g);
        }
        if wants("k7d") || wants("k7") {
            k7_fast(&g);
        }
        if what == "x7" {
            x7(&g);
        }
        if what == "x7t" {
            x7t(&g);
        }
        if wants("k2") {
            k2(&g);
        }
        if wants("k3") {
            k3(&g);
        }
    }
    if wants("k3") || what == "k3x" {
        k3_detail();
    }
    println!("\nload average at the end: {}", load_average());
}

// =================================================================================================
// THE NUMERICS REVIEWER'S VARIANTS (x4, x7, x7t). The reviewer of Revision 2 wrote them in a scratch copy.
// They are here unchanged since 2026-12-11, so that each number that the design's Revision 3 cites can run again.
// =================================================================================================

fn ground_at(g: &Ground, q: V) -> Option<f64> {
    let origin = g.chunks[g.chunks.len() / 2].centre;
    let dir = q.normalize();
    let ray = Ray::new(dir * g.r_top - origin, -dir);
    g.query.cast_local_ray(&ray, 1_000.0, false).map(|toi| g.r_top - toi)
}

/// The deepest of the body's test points under the ground on its own radial line (m; negative = over the ground).
fn deepest_point(g: &Ground, d: &Def, p: V, q: Rotation) -> Option<f64> {
    let mut pts = Vec::new();
    match d.shape {
        Shape::Box(h) => {
            for sx in [-1.0, 0.0, 1.0] {
                for sy in [-1.0, 0.0, 1.0] {
                    for sz in [-1.0, 0.0, 1.0] {
                        pts.push(p + q * V::new(sx * h[0], sy * h[1], sz * h[2]));
                    }
                }
            }
        }
        Shape::CapsuleX(hh, r) => pts.push(p - q * V::X * hh - p.normalize() * r),
        Shape::Ball(r) => pts.push(p - p.normalize() * r),
    }
    let mut worst: Option<f64> = None;
    for c in pts {
        if let Some(r) = ground_at(g, c) {
            let depth = r - c.length();
            worst = Some(worst.map_or(depth, |w: f64| w.max(depth)));
        }
    }
    worst
}

fn x7(g: &Ground) {
    println!("\n== X7 (reviewer): K7d again with a depth measure at each tick's end, slower speeds and a spin");
    println!("   depth = the deepest of 27 points of a box (or a ball's lowest point) under the ground on its own radial line, at a tick's end (a true pose)");
    println!("   each case: 16 launches; worst and median of each launch's deepest depth; n>5cm = launches deeper than 0.05 m; left = left the block; end = worst depth at the last tick of the launches that stayed");
    let (e1, e2) = g.tangent();
    let field = Field::Radial { centre: V::ZERO };
    let colliders: Vec<ColliderBuilder> = g
        .chunks
        .iter()
        .map(|c| mesh_collider(&c.verts, &c.tris, c.centre, TriMeshFlags::FIX_INTERNAL_EDGES))
        .collect();
    let reach = (g.width as f64) * 31.0 - 4.0;
    let ball = Def { shape: Shape::Ball(0.25), mass: 10.0, ..CRATE };
    let cases: [(&str, Def, [f64; 7], f64); 4] = [
        ("ball r 0.25 m (fast over 6.25 m/s)", ball, [3.0, 6.0, 7.0, 25.0, 250.0, 1_000.0, 7_000.0], 0.0),
        ("crate 1 m (fast over 12.5 m/s)", CRATE, [6.0, 12.0, 14.0, 50.0, 250.0, 1_000.0, 7_000.0], 60.0),
        ("walker capsule (fast over 10 m/s)", WALKER, [5.0, 9.5, 11.0, 30.0, 54.0, 250.0, 1_000.0], 0.0),
        ("hull 20x8x30 m (fast over 100 m/s)", HULL, [50.0, 95.0, 110.0, 250.0, 1_000.0, 3_000.0, 7_000.0], 3.0),
    ];
    for (name, def, speeds, spin_max) in cases {
        let mut modes = vec![(0.0_f64, false), (0.0, true)];
        if spin_max > 0.0 {
            modes.push((spin_max, false));
        }
        for (spin, ccd_on) in modes {
            println!("   {name} | spin {spin} rad/s | bullet CCD {}", if ccd_on { "on" } else { "off" });
            for speed in speeds {
                let mut line = format!("      {speed:>6.1} m/s:");
                for dive_deg in [90.0_f64, 45.0, 20.0] {
                    let (mut left, mut skipped, mut deep_n, mut through) = (0, 0, 0, 0);
                    let mut per_launch = Vec::new();
                    let mut end_worst: f64 = f64::MIN;
                    for k in 0..16 {
                        let (i, j) = ((k % 4) as f64, (k / 4) as f64);
                        let target = g.p0 + e1 * (i * 7.0 - 10.5 + 0.37) + e2 * (j * 7.0 - 10.5 + 0.21);
                        let surf = target.normalize() * g.height(target);
                        let up = surf.normalize();
                        let th = dive_deg.to_radians();
                        let dir = e1 * th.cos() - up * th.sin();
                        let size = bound_radius(&def);
                        // The spike starts 40 m back. A slow body starts nearer (0.4 s of flight at least 3 m).
                        let back = (speed * 0.4).clamp(3.0, 40.0);
                        let start = surf - dir * back + up * size;
                        if g.in_rock(start) || g.in_rock(start - up * size) {
                            skipped += 1;
                            continue;
                        }
                        let mut w = new_world(MAIN);
                        for c in &colliders {
                            w.insert_collider(c.clone(), None);
                        }
                        let d = Def { can_sleep: false, ccd: ccd_on, ..def };
                        let s = State {
                            p: start,
                            q: Rotation::from_rotation_arc(V::X, up),
                            v: dir * speed,
                            w: e2 * spin,
                        };
                        let h = insert(&mut w, &d, &s, false);
                        let mut prev = start;
                        let mut deepest: f64 = f64::MIN;
                        let mut last: Option<f64> = None;
                        let (mut passed, mut gone) = (false, false);
                        'run: for _ in 0..200 {
                            world_forces(&mut w, MAIN.entry, &field);
                            w.step();
                            let p = w.bodies[h].translation();
                            let q = *w.bodies[h].rotation();
                            let off = p - g.p0;
                            if (off - g.up * off.dot(g.up)).length() > reach {
                                gone = true;
                                break 'run;
                            }
                            last = deepest_point(g, &d, p, q);
                            if let Some(x) = last {
                                deepest = deepest.max(x);
                            }
                            // The spike's own test on the sampled path.
                            let n = ((p - prev).length() / 0.5).ceil().max(1.0) as usize;
                            for m in 1..=n {
                                let at = prev + (p - prev) * (m as f64 / n as f64);
                                if g.in_rock(at) && g.in_rock(at + at.normalize() * (size + 0.5)) {
                                    passed = true;
                                }
                            }
                            prev = p;
                        }
                        if passed {
                            through += 1;
                        }
                        if gone {
                            left += 1;
                        } else if let Some(x) = last {
                            end_worst = end_worst.max(x);
                        }
                        if deepest > 0.05 {
                            deep_n += 1;
                        }
                        if deepest > f64::MIN {
                            per_launch.push(deepest);
                        }
                    }
                    let worst = per_launch.iter().fold(f64::MIN, |a, b| a.max(*b));
                    let med = if per_launch.is_empty() { f64::NAN } else { pct(&per_launch, 0.5) };
                    line += &format!(
                        " [dive {dive_deg:.0}: worst {worst:.3} m, median {med:.3} m, n>5cm {deep_n}, left {left}, end {:.3} m, spike-through {through}, skipped {skipped}, sampled {}]",
                        if end_worst > f64::MIN { end_worst } else { f64::NAN },
                        per_launch.len()
                    );
                }
                println!("{line}");
            }
        }
    }
}

/// A flat grid of square cells of `cell` m, turned by `psi` about X, cut to the strip Y in [-30, 250], |Z| <= 31.
fn yaw_grid(psi_deg: f64, cell: f64) -> (Vec<V>, Vec<[u32; 3]>) {
    use std::collections::BTreeMap;
    let (s, c) = psi_deg.to_radians().sin_cos();
    let place = |j: i32, k: i32| {
        let (a, b) = (f64::from(j) * cell, f64::from(k) * cell);
        (a * c - b * s, a * s + b * c)
    };
    let n = (300.0 / cell).ceil() as i32;
    let mut ids: BTreeMap<(i32, i32), u32> = BTreeMap::new();
    let (mut v, mut t) = (Vec::new(), Vec::new());
    let mut id = |j: i32, k: i32, v: &mut Vec<V>| {
        *ids.entry((j, k)).or_insert_with(|| {
            let (y, z) = place(j, k);
            v.push(V::new(0.0, y, z));
            (v.len() - 1) as u32
        })
    };
    for j in -n..n {
        for k in -n..n {
            let (y0, z0) = place(j, k);
            let (y1, z1) = place(j + 1, k + 1);
            let (y, z) = (0.5 * (y0 + y1), 0.5 * (z0 + z1));
            if !(-30.0..=250.0).contains(&y) || z.abs() > 31.0 {
                continue;
            }
            let (a, b, cc, dd) = (id(j, k, &mut v), id(j + 1, k, &mut v), id(j + 1, k + 1, &mut v), id(j, k + 1, &mut v));
            t.push([a, b, cc]);
            t.push([a, cc, dd]);
        }
    }
    (v, t)
}

struct X4 {
    psi: f64,
    cell: f64,
    box_yaw: f64,
    pgs: usize,
    substeps: usize,
    slab: bool,
    coulomb: bool,
}

/// K4's incline with a turned grid, another cell, a turned box, more solver work. Returns the slide (m),
/// the acceleration (m/s2) and the drift across the slope (m).
fn incline_x(x: &X4, theta_deg: f64, def: &Def, secs: f64) -> (f64, f64, f64, f64, f64) {
    let th = theta_deg.to_radians();
    let p0 = V::X * R_HOME;
    let rot = Rotation::from_rotation_z(th);
    let n = rot * V::X;
    let t = rot * V::Y;
    let field = Field::Radial { centre: V::ZERO };
    let Shape::Box(half) = def.shape else { panic!("a box") };
    let mut w = new_world(MAIN);
    w.integration_parameters.num_internal_pgs_iterations = x.pgs;
    w.integration_parameters.num_solver_iterations = x.substeps;
    if x.coulomb {
        w.integration_parameters.friction_model = FrictionModel::Coulomb;
    }
    if x.slab {
        add_slab(&mut w, p0, rot, MU);
    } else {
        let (v, tr) = yaw_grid(x.psi, x.cell);
        let verts: Vec<V> = v.iter().map(|q| p0 + rot * *q).collect();
        w.insert_collider(mesh_collider(&verts, &tr, p0, TriMeshFlags::FIX_INTERNAL_EDGES), None);
    }
    let start = p0 + n * half[0] + t * 0.37 + V::Z * 0.29;
    let q = rot * Rotation::from_rotation_x(x.box_yaw.to_radians());
    let h = insert(&mut w, def, &State { p: start, q, v: V::ZERO, w: V::ZERO }, false);
    let ticks = (secs / DT).round() as usize;
    let (mut vt_mid, mut vt_end) = (0.0, 0.0);
    for i in 0..ticks {
        world_forces(&mut w, MAIN.entry, &field);
        w.step();
        let b = &w.bodies[h];
        if i + 1 == ticks / 2 {
            vt_mid = b.linvel().dot(t);
        }
        if i + 1 == ticks {
            vt_end = b.linvel().dot(t);
        }
    }
    let b = &w.bodies[h];
    let d = b.translation() - start;
    // The turn about the plane's normal since the start (deg) and the yaw rate at the end (rad/s).
    let dq = *b.rotation() * q.inverse();
    let (axis, angle) = dq.to_axis_angle();
    let yaw = (angle * axis.dot(n)).to_degrees();
    (d.dot(t), (vt_end - vt_mid) / ((ticks - ticks / 2) as f64 * DT), d.dot(V::Z), yaw, b.angvel().dot(n))
}

fn x4() {
    println!("\n== X4 (reviewer): K4 on a mesh with the grid turned, another cell, the box turned, more solver work");
    println!("   mu_eff = (g sin - a) / (g cos); the law's mu = {MU}; the hold angle = atan(mu_eff at 45 deg)");
    let awake = |d: &Def| Def { can_sleep: false, ..*d };
    let box64 = Def { shape: Shape::Box([1.0, 3.0, 2.0]), mass: 5_000.0, ..CRATE };
    let base = X4 { psi: 0.0, cell: 1.0, box_yaw: 0.0, pgs: 1, substeps: 4, slab: false, coulomb: false };
    let variants: Vec<(&str, X4)> = vec![
        ("slab (control)", X4 { slab: true, ..base }),
        ("slab, box turned 30 deg", X4 { slab: true, box_yaw: 30.0, ..base }),
        ("slab, box turned 45 deg", X4 { slab: true, box_yaw: 45.0, ..base }),
        ("slab, box turned 20 deg", X4 { slab: true, box_yaw: 20.0, ..base }),
        ("slab, box turned 30 deg, 4 inner iterations", X4 { slab: true, box_yaw: 30.0, pgs: 4, ..base }),
        ("slab, box turned 30 deg, 8 substeps", X4 { slab: true, box_yaw: 30.0, substeps: 8, ..base }),
        ("slab, box turned 30 deg, Coulomb model", X4 { slab: true, box_yaw: 30.0, coulomb: true, ..base }),
        ("slab, box turned 2 deg", X4 { slab: true, box_yaw: 2.0, ..base }),
        ("grid 0 deg, Coulomb model", X4 { coulomb: true, ..base }),
        ("grid 0 deg, 1 m (the spike's case)", X4 { ..base }),
        ("grid 15 deg", X4 { psi: 15.0, ..base }),
        ("grid 30 deg", X4 { psi: 30.0, ..base }),
        ("grid 45 deg", X4 { psi: 45.0, ..base }),
        ("grid 90 deg", X4 { psi: 90.0, ..base }),
        ("grid 135 deg", X4 { psi: 135.0, ..base }),
        ("cell 0.5 m", X4 { cell: 0.5, ..base }),
        ("cell 0.25 m", X4 { cell: 0.25, ..base }),
        ("cell 2 m", X4 { cell: 2.0, ..base }),
        ("box turned 30 deg", X4 { box_yaw: 30.0, ..base }),
        ("box turned 45 deg", X4 { box_yaw: 45.0, ..base }),
        ("grid 30 deg, box turned 20 deg, cell 0.5 m", X4 { psi: 30.0, box_yaw: 20.0, cell: 0.5, ..base }),
        ("4 inner iterations", X4 { pgs: 4, ..base }),
        ("8 substeps", X4 { substeps: 8, ..base }),
    ];
    for (name, def) in [("crate 1 m, 100 kg", CRATE), ("box 6x4 m, 5 t", box64), ("hull 20x8x30 m, 200 t", HULL)] {
        println!("   {name}");
        let is_hull = name.starts_with("hull");
        for (label, x) in &variants {
            if let Ok(only) = std::env::var("X4_ONLY") {
                if !label.contains(&only) {
                    continue;
                }
            } else if is_hull && !(label.starts_with("grid 0") || label.starts_with("grid 45") || label.starts_with("slab") || label.starts_with("grid 30 deg, box")) {
                continue;
            }
            let mut line = format!("      {label:<44}");
            let mut mu45 = 0.0;
            for th in [42.0_f64, 45.0, 60.0] {
                if is_hull && th == 42.0 {
                    continue;
                }
                let (_, a, drift, yaw, wn) = incline_x(x, th, &awake(&def), 10.0);
                let (s, c) = th.to_radians().sin_cos();
                let want = G0 * (s - MU * c);
                let mu = (G0 * s - a) / (G0 * c);
                if th == 45.0 {
                    mu45 = mu;
                }
                line += &format!(" {th:.0}: a {a:.4} ({:+.2} %), mu {mu:.5}, drift {:+.3} m, turn {yaw:+.2} deg, rate {wn:+.4};", (a / want - 1.0) * 100.0, drift);
            }
            let secs = if is_hull { 10.0 } else { 60.0 };
            let (c40, _, _, _, _) = incline_x(x, 40.0, &awake(&def), secs);
            line += &format!(" 40.0 deg slide in {secs:.0} s {:+.3} mm; hold angle {:.2} deg", c40 * 1e3, mu45.atan().to_degrees());
            println!("{line}");
        }
    }
}

fn x7t(g: &Ground) {
    let (e1, e2) = g.tangent();
    let field = Field::Radial { centre: V::ZERO };
    let ball = Def { shape: Shape::Ball(0.25), mass: 10.0, ..CRATE };
    for (name, def, speed) in [("ball", ball, 1_000.0_f64), ("ball", ball, 3.0), ("hull", HULL, 50.0), ("crate", CRATE, 250.0)] {
        for k in [0usize, 5, 10] {
            let (i, j) = ((k % 4) as f64, (k / 4) as f64);
            let target = g.p0 + e1 * (i * 7.0 - 10.5 + 0.37) + e2 * (j * 7.0 - 10.5 + 0.21);
            let surf = target.normalize() * g.height(target);
            let up = surf.normalize();
            let dir = -up;
            let size = bound_radius(&def);
            let back = (speed * 0.4).clamp(3.0, 40.0);
            let start = surf - dir * back + up * size;
            let mut w = new_world(MAIN);
            g.add_to(&mut w, TriMeshFlags::FIX_INTERNAL_EDGES);
            let d = Def { can_sleep: false, ..def };
            let h = insert(&mut w, &d, &State { p: start, q: Rotation::from_rotation_arc(V::X, up), v: dir * speed, w: V::ZERO }, false);
            let mut line = format!("   {name} {speed} m/s launch {k}:");
            for t in 1..=400 {
                world_forces(&mut w, MAIN.entry, &field);
                w.step();
                let b = &w.bodies[h];
                if [1, 2, 3, 4, 5, 6, 8, 10, 15, 25, 50, 100, 200, 400].contains(&t) {
                    let dp = deepest_point(g, &d, b.translation(), *b.rotation()).unwrap_or(f64::NAN);
                    line += &format!(" t{t}: {dp:+.3} m, {:.2} m/s;", b.linvel().length());
                }
            }
            println!("{line}");
        }
    }
}
