//! StubShard simulation systems: points in empty space (P1–P3 proving ground;
//! `docs/design/sealed_shards.md` §stub, roadmap P1). NO voxels, NO physics, NO
//! rendering — the point of a stub shard is that the CONNECTION and (later)
//! TRANSFER machinery around it is real.
//!
//! Binding behaviors encoded here:
//! - The shard NEVER sees a ticket: it acts on `(SessionId, Fence)` handed over the
//!   gateway↔shard flow, and drops stale-fence input with a logged reason — the
//!   stale-gateway drop branch exists (and is covered) from day one even though it
//!   cannot fire with a single gateway.
//! - Every avatar `EntityId` is minted HERE (`EntityId::pack`, seed-derived entropy,
//!   never time-derived — R7).
//! - Every applied or discarded input lands in [`InputLog`] — the ground truth the
//!   INPUT-CONSERVATION oracle audits against what the fabric delivered.
//! - Frames are emitted only while the shard HOLDS its realm authority (fence
//!   granted via the Directory seam), stamped with that fence.
//!
//! THE MODULE TREE (one lane per file; each file states what it owns and what it does not):
//! `config` dials + derived budgets · `stats` the honesty counters · `dot` the occupant and its
//! input · `session` the gateway lane · `realm_head` the directory round-trip · `greeting` a
//! demand-spawned shard making itself reachable · `regions` the containment forest · `placement`
//! the one placement writer · `placing` the steps that wait for their head · `containment` the crossing scan ·
//! `handoff` the hold ledger · `saga_arms` demote/promote/re-home · `crossing_receive` the destination adopt ·
//! `conversion` the boundary pose conversion · `ghost` the retained ghost · `transient` the batch lane ·
//! `frames` the client snapshot · `window` the window lane · `relay` the sealed up-relay ·
//! `aoi` area of interest · `register` the world build and inbound dispatch.
//!
//! The whole surface is re-exported here, so `vd_sim::stub::X` resolves exactly as it did when
//! this was one file.

pub mod almanac;
mod aoi;
pub mod artifact_ship;
pub mod authored;
mod beat;
mod beside;
pub mod built_store;
mod config;
mod containment;
mod conversion;
// ★ F7-9b (ruling PH76; the step 1 plan's §3.106): the book of copies and its index by the thing.
mod copy_book;
mod crossing_receive;
mod dot;
pub mod drive;
pub mod exterior;
pub mod fine_ship;
mod frames;
mod ghost;
mod greeting;
pub mod grid;
mod handed;
mod handoff;
pub mod interest;
mod kinds;
// ★ F8-16b (rule 6): the inputs that wait for their steps.
mod late_inputs;
pub mod lease_asks;
pub mod lineage;
mod lives;
pub mod loose;
mod loose_book;
/// ★ F8-16c (rule B-13): the children that move, found where their realm wrote them.
mod movers;
/// ★ F8-17b (rule (n)): the windows that stand open on this realm, and whom each gateway hears of.
pub mod open_windows;
pub mod pause;
mod placement;
mod placing;
pub mod ranges;
pub mod reach;
mod realm_head;
mod regions;
mod register;
pub mod relay;
pub mod rest_rows;
mod saga_arms;
mod session;
/// ★ F7-6 (ruling PH71; the step 1 plan's §3.101 item 3 (a)): a silent copy asks for its session's head.
mod silent_copy;
mod stale;
/// ★ F8-7 (ruling PH77; the step 1 plan's §3.107): a picture copy whose registrar can end it no more becomes a tombstone.
mod stale_picture;
pub mod stand;
mod stats;
pub mod told;
mod transient;
/// ★ F7-9 (ruling PH75; the step 1 plan's §3.105): the copies that wait for the directory and the tombstones.
mod waiting;
pub mod walker;
mod walls;
pub mod weather;
mod window;

#[cfg(test)]
mod tests;

pub use aoi::*;
pub use config::*;
pub use containment::*;
pub use conversion::*;
pub use copy_book::CopyBook;
pub use crossing_receive::*;
pub use dot::*;
pub(crate) use frames::*;
pub use ghost::*;
pub use greeting::*;
pub use handed::{Handed, HandsOver, WentOn};
pub use handoff::*;
pub use loose_book::*;
pub use open_windows::{OpenWindows, PutRight};
pub use placement::*;
pub use placing::PlacingSteps;
pub use realm_head::*;
pub use regions::*;
pub use register::*;
pub use relay::*;
pub(crate) use saga_arms::*;
pub use session::*;
pub use stats::*;
pub(crate) use transient::*;
pub use window::*;
