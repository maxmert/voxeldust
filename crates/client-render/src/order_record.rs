//! ★ THE WINDOW'S ORDER RECORD (the move to Bevy 0.20, UP3 items 9–10; ruling B175; the migration design §4.6): under
//! `VD_ORDER_RECORD=<folder>` the client writes, once at its tenth frame, every BUILT schedule of the main world
//! (`client-main.order`) and of the render world (`client-render.order`): each schedule's systems in the order they run,
//! then every pair whose access conflicts with no stated order between them (Bevy's own report), names and pairs sorted —
//! the same form as the server's record (`vd_node::app::order_record`), which the client may not link. A build with the
//! `order-record` feature carries the systems' names (Bevy's `debug` names). The record before the window's move and
//! after it must read the same, or each changed line is a cause to name (R13, R27, R43).
//!
//! The schedule that is running when the recorder runs (`Last` in the main world, `ExtractSchedule` in the render
//! world) is not in its world's `Schedules` and is not recorded; a schedule that never ran is not built and is skipped.
//!
//! **Example.** `input_system` and `place_camera` both write the camera's state with no stated order: the main record
//! lists them in Bevy 0.18's order and names the pair, so Bevy 0.20 running them the other way round is a changed line.

use std::collections::BTreeMap;

use bevy::ecs::schedule::{Schedule, Schedules, SystemKey};
use bevy::prelude::*;

/// The switch: a folder to write the records into.
const ORDER_RECORD_ENV: &str = "VD_ORDER_RECORD";
/// The frame the main world's record is written at: every plugin's systems are in by then.
const RECORD_FRAME: u32 = 10;

/// One built schedule's lines: `system <rank> <name>` in run order, then `conflict <a> | <b>`.
fn schedule_lines(schedule: &Schedule) -> Option<String> {
    let systems = schedule.systems().ok()?;
    let mut names: BTreeMap<SystemKey, String> = BTreeMap::new();
    let mut out = String::new();
    for (rank, (key, system)) in systems.enumerate() {
        let name = system.name().to_string();
        out.push_str(&format!("system {rank} {name}\n"));
        names.insert(key, name);
    }
    let mut pairs: Vec<String> = schedule
        .graph()
        .conflicting_systems()
        .0
        .iter()
        .map(|(a, b, _)| {
            let mut two = [
                names.get(a).cloned().unwrap_or_default(),
                names.get(b).cloned().unwrap_or_default(),
            ];
            two.sort();
            format!("conflict {} | {}\n", two[0], two[1])
        })
        .collect();
    pairs.sort();
    out.extend(pairs);
    Some(out)
}

/// Every built schedule of `world`, each under its label, the labels sorted.
fn world_record(world: &World) -> String {
    let Some(schedules) = world.get_resource::<Schedules>() else {
        return String::new();
    };
    let mut parts: Vec<(String, String)> = schedules
        .iter()
        .filter_map(|(label, schedule)| Some((format!("{label:?}"), schedule_lines(schedule)?)))
        .collect();
    parts.sort();
    parts
        .into_iter()
        .map(|(label, lines)| format!("== {label}\n{lines}"))
        .collect()
}

/// Write `record` as `<folder>/<name>.order`; a failed write is logged, never fatal.
fn write(folder: &str, name: &str, record: &str) {
    let path = std::path::Path::new(folder).join(format!("{name}.order"));
    match std::fs::create_dir_all(folder).and_then(|()| std::fs::write(&path, record)) {
        Ok(()) => info!(path = %path.display(), "the order record is written"),
        Err(e) => {
            warn!(path = %path.display(), error = %e, "the order record could not be written")
        }
    }
}

/// The main world's recorder, in `Last`: once, at [`RECORD_FRAME`].
fn record_main(world: &mut World, mut frame: Local<u32>) {
    *frame += 1;
    if *frame != RECORD_FRAME {
        return;
    }
    if let Ok(folder) = std::env::var(ORDER_RECORD_ENV) {
        write(&folder, "client-main", &world_record(world));
    }
}

/// The render world's recorder, in `ExtractSchedule`: once, at [`RECORD_FRAME`].
fn record_render(world: &mut World, mut frame: Local<u32>) {
    *frame += 1;
    if *frame != RECORD_FRAME {
        return;
    }
    if let Ok(folder) = std::env::var(ORDER_RECORD_ENV) {
        write(&folder, "client-render", &world_record(world));
    }
}

/// Both recorders (they do nothing without the switch); added after `DefaultPlugins`, so the render world exists.
pub(crate) struct OrderRecordPlugin;

impl Plugin for OrderRecordPlugin {
    fn build(&self, app: &mut App) {
        app.add_systems(Last, record_main);
        if let Some(render_app) = app.get_sub_app_mut(bevy::render::RenderApp) {
            render_app.add_systems(bevy::render::ExtractSchedule, record_render);
        }
    }
}
