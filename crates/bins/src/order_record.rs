//! ★ THE ORDER RECORD'S WRITER (the move to Bevy 0.20, phase UP3; ruling B175; the migration design §4.6 items 2–3): under
//! `VD_ORDER_RECORD=<folder>` each server binary writes `vd_node::app::order_record` of its built schedule to
//! `<folder>/<binary>.order` once, right before its first tick, so every boot-time registration is in it. Absent, nothing
//! is written. A build with the `order-record` feature carries the systems' names.
//!
//! **Example.** `VD_ORDER_RECORD=/tmp/rec scripts/dev-cluster.sh up` on the Bevy 0.18 build writes `shard.order`,
//! `gateway.order` and `orchestrator.order`; the same on the moved build, then `diff` — an empty diff says no tick moved.

use bevy_ecs::prelude::{Schedule, World};

/// Write the record for `binary` when `VD_ORDER_RECORD` names a folder; a failed write is logged, never fatal.
pub fn write_if_asked(binary: &str, world: &mut World, schedule: &mut Schedule) {
    let Ok(folder) = std::env::var("VD_ORDER_RECORD") else {
        return;
    };
    let record = vd_node::app::order_record(world, schedule);
    let path = std::path::Path::new(&folder).join(format!("{binary}.order"));
    match std::fs::create_dir_all(&folder).and_then(|()| std::fs::write(&path, record)) {
        Ok(()) => tracing::info!(path = %path.display(), "the order record is written"),
        Err(e) => {
            tracing::warn!(path = %path.display(), error = %e, "the order record could not be written")
        }
    }
}
