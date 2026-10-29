//! ★ A FAST FLIGHT OVER THE GROUND (the speed work, 2026-10-22; the owner: "Please do all checks on the super fast speed
//! flights. Before without speed optimisations we had loading artifacts as white spaces. Also, different rungs … when
//! loading, it felt like a wave"): a test hull planted beside a stand, boarded at the foot share, pushed along its level
//! nose to a speed and let coast, the ground read every sample — the band's gap (wanted ground in its own territory not
//! resident), the hole columns, the rough ground and its upgrades — and four consecutive frames recorded every two
//! seconds for the probe's holes, the rising ground and the pop detector (`pop_run`).
//!
//! ```text
//! plant (the cluster DOWN): fast_flight plant <slot realms dir> <spawn entry> <push m/s²>
//!     builds hull seq 7 forty metres along the planet's +x from the spawn, parked in the spawn's LEVEL attitude, and
//!     prints the spawn entry to log in with (the same place, the nose level)
//! fly   (the cluster UP):   fast_flight fly <devctl port> <speed m/s> <push m/s²> <coast s> <samples.jsonl> <label>
//! glide (the cluster UP):   fast_flight glide <devctl port> <stick share> <secs> <samples.jsonl> <label>
//! read  (after):            fast_flight read <samples.jsonl>
//! ```
//!
//! ★ THE GLIDE (ruling B157, the water's flights): a hull planted 1 000 m over the open sea was never boarded (the walk to
//! its berth never reached the hull's realm; the cause not chased), and a flight low over the sea needs no hull: the glide
//! moves the logged-in eye itself (the walker, whose law B146 parks) along its facing at a share of the stick for `secs`,
//! with the same samples and recordings as `fly`.
//!
//! The hull flies a straight line along its nose: over a round body the ground falls away under it as `d²/2R` (at 20 km/s
//! for 20 s from 3.2 km, ~16 km up at the end). The rating is the test hull's own (a fact of what it is); the live ambient
//! has no pull and no drag, so a push of `v / a` seconds is a speed of `v`, read back from the stamp's eye speed.
//!
//! **Example.** `fast_flight fly 7562 10000 2000 20 flight.jsonl v10k` boards, pushes five seconds, coasts twenty, and
//! writes about two hundred samples and ten recordings.

use std::io::Write as _;
use std::time::{Duration, Instant};

use vd_client_harness::capture::{capture_rel_path, probe_rel_for};
use vd_client_harness::manifest::CaptureKind;
use vd_client_harness::probe::{
    PROBE_BIT_OLD, PROBE_BIT_STILL, PROBE_KIND_TERRAIN, decode_probe, ground_holes,
};
use vd_core::glam::{DMat3, DQuat, DVec3};
use vd_devproto::{DevRequest, DevResponse, DevState};

/// The test hull's serial (the shipyard stand-in's `--seq`).
const HULL_SEQ: u64 = 7;
/// A sample of the ground's counters, and how often four consecutive frames are recorded.
const SAMPLE: Duration = Duration::from_millis(100);
const RECORD_EVERY: Duration = Duration::from_secs(2);
const RECORD_FRAMES: u32 = 4;
const RECORD_FPS: u32 = 60;
/// The boarding's stick share (a few metres a second at the dev cluster's move speed) and its deadline.
const BOARDING_SHARE: f32 = 0.01;
const BOARDING_DEADLINE: Duration = Duration::from_secs(300);
/// How long the ground may take to settle before a boarding and before a push.
const SETTLE_DEADLINE: Duration = Duration::from_secs(600);
/// The stamp's fields a sample keeps.
const KEEP: [&str; 17] = [
    "chunks_urgent",
    "chunks_revealed",
    "urgent_frames",
    "urgent_per_rung",
    "hole_columns",
    "margin_missing",
    "rough_resident",
    "rough_builds",
    "rough_upgrades",
    "chunks_pending",
    "chunks_drawn",
    "built_chunks",
    "harvested",
    "frames",
    "eye_speed_mps",
    "altitude_m",
    "awaiting_artifact",
];

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        Some("plant") => plant(&args[1..]),
        Some("fly") => fly(&args[1..]),
        Some("glide") => glide(&args[1..]),
        Some("read") => read(&args[1..]),
        _ => panic!("usage: fast_flight plant|fly|glide|read …"),
    }
}

/// The spawn entry's parts: `<account>=Planet(<seed>):x,y,z@qx,qy,qz,qw`.
fn parse_spawn(entry: &str) -> (String, DVec3, DQuat) {
    let (head, pose) = entry.split_once(':').expect("<account>=<realm>:<pose>");
    let (at, q) = pose.split_once('@').expect("x,y,z@qx,qy,qz,qw");
    let n = |s: &str| -> Vec<f64> {
        s.split(',')
            .map(|x| x.trim().parse().expect("a number"))
            .collect()
    };
    let (p, q) = (n(at), n(q));
    (
        head.to_owned(),
        DVec3::new(p[0], p[1], p[2]),
        DQuat::from_xyzw(q[0], q[1], q[2], q[3]).normalize(),
    )
}

/// The same pose turned level: its nose (−Z) laid into the ground's plane, its up the place's own vertical.
fn level(p: DVec3, q: DQuat) -> DQuat {
    let up = p.normalize();
    let nose = q * DVec3::NEG_Z;
    let forward = (nose - up * nose.dot(up)).normalize();
    let right = forward.cross(up).normalize();
    DQuat::from_mat3(&DMat3::from_cols(right, up, -forward)).normalize()
}

fn plant(args: &[String]) {
    let dir = std::path::Path::new(&args[0]);
    let (head, p, q) = parse_spawn(&args[1]);
    let push_mps2: f64 = args[2].parse().expect("push m/s²");
    let facing = level(p, q);
    let berth = p + DVec3::new(vd_bins::flight::BERTH_OFFSET_M, 0.0, 0.0);
    let realm = head
        .split_once('=')
        .and_then(|(_, r)| r.strip_prefix("Planet("))
        .and_then(|r| r.strip_suffix(')'))
        .and_then(|s| s.parse::<u64>().ok())
        .expect("a planet's spawn");
    let parent = vd_bins::realm_store_path(dir, vd_core::pose::RealmId::Planet(realm));
    let hull = vd_core::pose::RealmId::Ship(vd_core::ids::EntityId::pack(
        vd_core::entity_kind::EntityKind::Ship,
        1,
        HULL_SEQ,
        0,
    ));
    let ship = vd_bins::realm_store_path(dir, hull);
    let tool = std::env::current_exe()
        .expect("own path")
        .parent()
        .and_then(|p| p.parent())
        .expect("target/<profile>")
        .join("vd-build-ship");
    let owner = head.split_once('=').map_or("1000", |(a, _)| a).to_owned();
    let out = std::process::Command::new(&tool)
        .args([
            "--parent-store",
            &parent,
            "--ship-store",
            &ship,
            "--owner",
            &owner,
            "--seq",
            &HULL_SEQ.to_string(),
            "--max-push-micro-mps2",
            &((push_mps2 * 1.0e6).round() as i64).to_string(),
            "--berth-x-m",
            &berth.x.to_string(),
            "--berth-y-m",
            &berth.y.to_string(),
            "--berth-z-m",
            &berth.z.to_string(),
            "--berth-facing-x",
            &facing.x.to_string(),
            "--berth-facing-y",
            &facing.y.to_string(),
            "--berth-facing-z",
            &facing.z.to_string(),
            "--berth-facing-w",
            &facing.w.to_string(),
        ])
        .output()
        .expect("vd-build-ship runs");
    println!("{}", String::from_utf8_lossy(&out.stdout).trim());
    assert!(
        out.status.success(),
        "vd-build-ship: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    println!(
        "SPAWN {head}:{},{},{}@{},{},{},{}",
        p.x, p.y, p.z, facing.x, facing.y, facing.z, facing.w
    );
}

fn poll(port: u16) -> Option<DevState> {
    match vd_bins::dev_roundtrip(port, &DevRequest::State).ok()? {
        DevResponse::State { state } => Some(state),
        _ => None,
    }
}

fn send(port: u16, request: &DevRequest) -> Option<DevResponse> {
    vd_bins::dev_roundtrip(port, request).ok()
}

/// Wait until the ground in view is complete: nothing pending and no gap, on three samples running.
fn settle(port: u16, what: &str) {
    let started = Instant::now();
    let mut calm = 0;
    while calm < 3 {
        assert!(
            started.elapsed() < SETTLE_DEADLINE,
            "{what}: the ground never settled"
        );
        std::thread::sleep(Duration::from_millis(500));
        let quiet = poll(port).and_then(|s| s.terrain_stamp).is_some_and(|t| {
            (t.chunks_pending == 0) & (t.chunks_urgent == 0) & (t.chunks_drawn > 0)
        });
        calm = if quiet { calm + 1 } else { 0 };
    }
    println!(
        "{what}: settled after {:.1} s",
        started.elapsed().as_secs_f64()
    );
}

fn sample_line(t: f64, phase: &str, state: &DevState) -> serde_json::Value {
    let wall = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0.0, |d| d.as_secs_f64());
    let mut row =
        serde_json::json!({ "t": t, "wall": wall, "phase": phase, "location": state.location });
    if let Some(stamp) = &state.terrain_stamp
        && let Ok(serde_json::Value::Object(all)) = serde_json::to_value(stamp)
    {
        for k in KEEP {
            if let Some(v) = all.get(k) {
                row[k] = v.clone();
            }
        }
    }
    row
}

/// ★ THE GLIDE: the eye along its facing at `share` of the stick for `secs`, sampled and recorded as [`fly`]'s coast is.
fn glide(args: &[String]) {
    let port: u16 = args[0].parse().expect("devctl port");
    let share: f32 = args[1].parse().expect("stick share");
    let span = Duration::from_secs_f64(args[2].parse().expect("secs"));
    let mut out = std::fs::File::create(&args[3]).expect("samples file");
    let label = args[4].clone();
    settle(port, "the stand");
    let started = Instant::now();
    let _ = send(
        port,
        &DevRequest::Move {
            axes: [share, 0.0, 0.0],
        },
    );
    let mut next_record = Instant::now() + RECORD_EVERY;
    let mut k = 0u32;
    while started.elapsed() < span {
        if let Some(state) = poll(port) {
            let row = sample_line(started.elapsed().as_secs_f64(), "glide", &state);
            writeln!(out, "{row}").expect("write");
        }
        if Instant::now() >= next_record {
            next_record += RECORD_EVERY;
            let rec = format!("{label}-{k:02}");
            k += 1;
            let reply = send(
                port,
                &DevRequest::Record {
                    fps: RECORD_FPS,
                    secs: f64::from(RECORD_FRAMES) / f64::from(RECORD_FPS),
                    label: Some(rec.clone()),
                    consecutive: true,
                    around_swap: None,
                },
            );
            if let Some(DevResponse::Recorded { path, frames }) = reply {
                let row = serde_json::json!({ "t": started.elapsed().as_secs_f64(), "record": rec, "path": path, "frames": frames });
                writeln!(out, "{row}").expect("write");
            }
        }
        std::thread::sleep(SAMPLE);
    }
    let _ = send(
        port,
        &DevRequest::Move {
            axes: [0.0, 0.0, 0.0],
        },
    );
    println!("glided {:.1} s", started.elapsed().as_secs_f64());
}

fn fly(args: &[String]) {
    let port: u16 = args[0].parse().expect("devctl port");
    let speed: f64 = args[1].parse().expect("speed m/s");
    let push_mps2: f64 = args[2].parse().expect("push m/s²");
    let coast = Duration::from_secs_f64(args[3].parse().expect("coast s"));
    let mut out = std::fs::File::create(&args[4]).expect("samples file");
    let label = args[5].clone();
    settle(port, "the stand");
    // BOARD (the moving-eye gate's own way): walk to the berth at a small share of the stick, park there, and wait out the
    // crossing's commit — a pilot that only passes through the hull leaves it before the crossing commits.
    let me = poll(port)
        .and_then(|s| {
            let own = s.own_entity.clone()?;
            s.entities
                .iter()
                .find(|r| r.entity == own)
                .map(|r| DVec3::from_array(r.pos))
        })
        .expect("the pilot's own pose");
    let berth = me + DVec3::new(vd_bins::flight::BERTH_OFFSET_M, 0.0, 0.0);
    let hull = vd_core::pose::RealmId::Ship(vd_core::ids::EntityId::pack(
        vd_core::entity_kind::EntityKind::Ship,
        1,
        HULL_SEQ,
        0,
    ));
    let want = vd_core::pose::frame_for_realm(hull, None)
        .expect("a hull has a frame")
        .label();
    vd_bins::flight::cross_leg_at(
        port,
        "into the hull",
        move |_| berth,
        &want,
        BOARDING_DEADLINE,
        BOARDING_SHARE,
    );
    println!("aboard: {:?}", poll(port).and_then(|s| s.location));
    settle(port, "aboard");
    // The hull's own frame is the window's now: its nose is −Z, and the pilot's push follows the pilot's facing.
    let looked = send(
        port,
        &DevRequest::LookAt {
            target: [0.0, 0.0, -100_000.0],
            align_epsilon: 0.002,
            max_ticks: 600,
        },
    );
    println!(
        "look along the nose: {:?}",
        looked.map(|r| matches!(r, DevResponse::State { .. }))
    );
    let started = Instant::now();
    let push_s = speed / push_mps2;
    let _ = send(
        port,
        &DevRequest::Move {
            axes: [1.0, 0.0, 0.0],
        },
    );
    let mut next_record = Instant::now() + RECORD_EVERY;
    let mut released = false;
    let mut k = 0u32;
    while started.elapsed() < coast + Duration::from_secs_f64(push_s) {
        let t = started.elapsed().as_secs_f64();
        if !released && t >= push_s {
            let _ = send(
                port,
                &DevRequest::Move {
                    axes: [0.0, 0.0, 0.0],
                },
            );
            released = true;
        }
        if let Some(state) = poll(port) {
            let phase = if released { "coast" } else { "push" };
            let row = sample_line(t, phase, &state);
            writeln!(out, "{row}").expect("write");
        }
        if released && Instant::now() >= next_record {
            next_record += RECORD_EVERY;
            let rec = format!("{label}-{k:02}");
            k += 1;
            let reply = send(
                port,
                &DevRequest::Record {
                    fps: RECORD_FPS,
                    secs: f64::from(RECORD_FRAMES) / f64::from(RECORD_FPS),
                    label: Some(rec.clone()),
                    consecutive: true,
                    around_swap: None,
                },
            );
            if let Some(DevResponse::Recorded { path, frames }) = reply {
                let row = serde_json::json!({ "t": started.elapsed().as_secs_f64(), "record": rec, "path": path, "frames": frames });
                writeln!(out, "{row}").expect("write");
            }
        }
        std::thread::sleep(SAMPLE);
    }
    let _ = send(
        port,
        &DevRequest::Move {
            axes: [0.0, 0.0, 0.0],
        },
    );
    println!("flown {:.1} s", started.elapsed().as_secs_f64());
}

/// Per recorded frame: the probe's hole pixels (no ground under ground in a column) and blocks, and among the ground's
/// pixels the share MOVING against its body (a band's morph or sink, or a ramp under way) and the share NEW this frame.
fn read(args: &[String]) {
    let text = std::fs::read_to_string(&args[0]).expect("samples file");
    let base = std::path::Path::new(&args[0])
        .parent()
        .expect("a folder")
        .to_path_buf();
    for line in text.lines() {
        let row: serde_json::Value = serde_json::from_str(line).expect("json");
        let (Some(rec), Some(path)) = (row["record"].as_str(), row["path"].as_str()) else {
            continue;
        };
        let run = {
            let p = std::path::Path::new(path);
            if p.is_absolute() {
                p.to_path_buf()
            } else {
                base.join(p)
            }
        };
        for i in 0..RECORD_FRAMES {
            let rel = capture_rel_path(CaptureKind::Frame, &format!("{rec}-{i:04}"));
            let Ok(img) = image::open(run.join(probe_rel_for(&rel))) else {
                println!(
                    "{rec} #{i}: no probe at {}",
                    run.join(probe_rel_for(&rel)).display()
                );
                continue;
            };
            let probe = img.to_rgba8();
            let (w, h) = probe.dimensions();
            let holes = ground_holes(probe.as_raw(), w as usize, h as usize);
            let (mut ground, mut moving, mut new) = (0u64, 0u64, 0u64);
            for px in probe.as_raw().chunks_exact(4) {
                if decode_probe([px[0], px[1], px[2]]).kind == PROBE_KIND_TERRAIN {
                    ground += 1;
                    moving += u64::from(px[3] & PROBE_BIT_STILL == 0);
                    new += u64::from(px[3] & PROBE_BIT_OLD == 0);
                }
            }
            let share = |n: u64| 100.0 * n as f64 / ground.max(1) as f64;
            println!(
                "{rec} #{i}: t {:.1} s, holes {} px ({} in blocks), ground {ground} px, moving {:.2} %, new {:.2} %",
                row["t"].as_f64().unwrap_or(0.0),
                holes.pixels,
                holes.blocks,
                share(moving),
                share(new)
            );
        }
    }
}
