//! THE INTEREST: which of this shard's occupants each observer is shipped (D-9, foundation slice 2,
//! owner-approved 2026-09-05).
//!
//! Owns: the cell grid over the shard's own frame, the per-observer hold with its hysteresis, the
//! per-tick plan — one body per cell, and the observers that hold that cell — and the order in which the
//! bodies of a tick go out ([`first_body`]). Pure: ticks and positions in, a plan out.
//! ★ An occupant that left an observer's interest is told to nobody (F8-16c, ruling PH83; the step 1 plan's §3.125, rule
//! B-2; it amends D-9's slice 2): the observer's client sees by itself that the pictures leave it out.
//!
//! Does NOT own: the rows (frames.rs restates them), the wire (frames.rs ships the plan), or the
//! reach formula (`vd_core::geometry::visibility_reach_m`, the one every realm's reach reads) and
//! the drawable angle (`vd_core::geometry::drawable_theta_min_rad`).
//!
//! THE RULE. An occupant is shipped to an observer inside the occupant's reach — its look at THE
//! DRAWABLE ANGLE, one pixel at the reference view (owner 2026-09-06: a person is worth a row long
//! before a planet is worth a shard, so the wake angle is the wrong bar here) — plus a lead that
//! grows with the closing speed: the fastest row's speed plus the observer's own, over the
//! interpolation buffer plus one tick. The realm's occupants are sorted into cubes of one reach; an observer TAKES every cube
//! within its step count, and KEEPS a cube one step further out while it holds an occupant the
//! observer was shown last tick — so nobody flaps at a boundary, and a figure you were shown stays
//! shown until it is clearly out of reach.
//!
//! Example: three hundred people at a station. The pilot at the far dock stands in one cube; the
//! twelve people near the dock stand in it or next to it; those twelve are the rows the pilot
//! receives, in one body shared with the eleven others standing there.
//!
//! COST. Sorting is one pass over the occupants. Each observer then reads the cubes in a slab of
//! the key order around itself; with occupants spread over many cubes that is the slab's width,
//! never the whole realm. ★ And no pass is over the occupants for each observer (F8-16c): the state held per observer is
//! its cubes, a handful, so a thousand people in one hall cost a thousand steps a tick and not a million.

use std::collections::{BTreeMap, BTreeSet};

use bevy_ecs::prelude::Resource;
use vd_core::glam::DVec3;
use vd_core::{EntityId, NodeId, SessionId};

/// One cube of the interest grid, by its integer coordinates in the shard's own frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct CellKey(pub i64, pub i64, pub i64);

/// The cube a position falls in, for cubes of side `side_m`.
#[must_use]
pub fn cell_of(pos_m: DVec3, side_m: f64) -> CellKey {
    CellKey(
        (pos_m.x / side_m).floor() as i64,
        (pos_m.y / side_m).floor() as i64,
        (pos_m.z / side_m).floor() as i64,
    )
}

/// The distance between two cubes in steps: the largest axis difference (a cube one step away
/// touches, by a face, an edge or a corner).
#[must_use]
pub fn cell_steps(a: CellKey, b: CellKey) -> i64 {
    (a.0 - b.0)
        .abs()
        .max((a.1 - b.1).abs())
        .max((a.2 - b.2).abs())
}

/// The interest geometry, all derived — the cube side is one reach, the horizon is the time a row
/// must be shipped ahead of the moment it comes within reach.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct InterestRule {
    /// One reach: the largest occupant look's visibility reach at the drawable angle.
    pub side_m: f64,
    /// The interpolation buffer plus one tick, in seconds.
    pub horizon_s: f64,
}

/// Derive the rule from the largest look an occupant of this realm draws as and the tick.
#[must_use]
pub fn interest_rule(max_look_extent_m: f64, tick_dt_s: f64) -> InterestRule {
    let side_m = vd_core::geometry::visibility_reach_m(
        max_look_extent_m,
        vd_core::geometry::drawable_theta_min_rad(),
    );
    let horizon_s = vd_wire::channels::INTERP_BUFFER_MS / 1000.0 + tick_dt_s;
    InterestRule { side_m, horizon_s }
}

/// How many steps an observer takes around its own cube: one for the reach itself, plus what the
/// closing speed covers within the horizon. Example: a standing crowd closes at zero and takes one
/// step; an observer walking at a kilometre a second toward a runner at the same speed, with an
/// 870 m cube, takes one more.
#[must_use]
pub fn take_steps(rule: InterestRule, closing_speed_mps: f64) -> i64 {
    1 + ((closing_speed_mps * rule.horizon_s) / rule.side_m).ceil() as i64
}

/// One observer this tick: the session its client rides, its gateway, its cube and its speed.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Observer {
    pub session: SessionId,
    pub gateway: NodeId,
    pub cell: CellKey,
    pub speed_mps: f64,
}

/// One placed row this tick: which occupant, in which cube, at what speed.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PlacedRow {
    pub entity: EntityId,
    pub cell: CellKey,
    pub speed_mps: f64,
}

/// The hold, carried tick to tick, which is the hysteresis (a shown figure is kept one step further out).
///
/// ★ It is kept by CUBES (F8-16c, ruling PH83): an observer was shown a figure in the last tick exactly where it held the
/// cube that the figure stood in. Before, each observer had a set of all the figures that it was shown, made again at each
/// tick: a thousand people who see each other were a million entries.
#[derive(Resource, Debug, Default, PartialEq)]
pub struct InterestHeld {
    /// The cube side the hold was computed for; a different side re-keys every cube, so the hold
    /// is cleared and counted when it changes.
    pub side_m: f64,
    /// The cubes that each observer held in the last tick.
    pub cubes: BTreeMap<SessionId, BTreeSet<CellKey>>,
    /// The cube in which each figure stood in the last tick.
    pub stood: BTreeMap<EntityId, CellKey>,
}

/// What one tick ships: per cube, the observers that hold it (sorted by session).
#[derive(Debug, Default, PartialEq, Eq)]
pub struct InterestPlan {
    pub recipients: BTreeMap<CellKey, Vec<SessionId>>,
}

/// ★ WITH WHICH OF ITS `bodies` TICK `frame` BEGINS (F8-16c, ruling PH83; the step 1 plan's §3.125, rule B-1): the order turns from
/// tick to tick by the golden part of the round.
///
/// A line that is too slow for a tick loses the same place of each tick's order, for as long as it is full. With one order for
/// ever, the figures of one cube would never come, and the client would take them for gone after five seconds. With this
/// turn a line that carries one body in twenty brings each cube at least once in 55 ticks.
///
/// **Example.** Four thousand people stand in a square, and a player's line carries a fifth of them. Each person moves on the
/// screen once in five ticks on average, and at the latest in the thirteenth. Before, every fifth person moved at each tick,
/// and the other ones never.
#[must_use]
pub fn first_body(frame: u64, bodies: usize) -> usize {
    /// 2³² over the golden ratio.
    const GOLDEN: u32 = 2_654_435_769;
    let turn = (frame as u32).wrapping_mul(GOLDEN);
    ((u64::from(turn) * bodies as u64) >> 32) as usize
}

/// THE PLAN. Monomorphic; every branch is covered in `tests/interest.rs`.
#[must_use]
pub fn plan_interest(
    rule: InterestRule,
    observers: &[Observer],
    rows: &[PlacedRow],
    held: &mut InterestHeld,
) -> InterestPlan {
    // The cubes that hold rows this tick, each with the cubes that its rows stood in at the last one, and the fastest row
    // (the closing speed's other half).
    let mut cells: BTreeMap<CellKey, BTreeSet<CellKey>> = BTreeMap::new();
    let mut stands: BTreeMap<EntityId, CellKey> = BTreeMap::new();
    let mut fastest_row = 0.0_f64;
    for row in rows {
        let came_from = cells.entry(row.cell).or_default();
        came_from.extend(held.stood.get(&row.entity));
        stands.insert(row.entity, row.cell);
        fastest_row = fastest_row.max(row.speed_mps);
    }
    held.stood = stands;
    // (An observer that left the shard takes its hold with it: its client is gone or crossed, and the realm it stands in
    // now ships it what it sees.)
    let last = std::mem::take(&mut held.cubes);
    let mut plan = InterestPlan::default();
    for obs in observers {
        let take = take_steps(rule, obs.speed_mps + fastest_row);
        let drop = take + 1;
        let held_last = last.get(&obs.session);
        let was_shown = |came_from: &BTreeSet<CellKey>| {
            held_last.is_some_and(|cubes| !cubes.is_disjoint(came_from))
        };
        // Held: every cube with rows within `take` steps, and every cube within `drop` steps that
        // holds an occupant this observer was shown last tick — read from the slab of keys whose
        // first coordinate is within `drop`, never the whole map.
        let near = cells.range(
            CellKey(obs.cell.0 - drop, i64::MIN, i64::MIN)
                ..=CellKey(obs.cell.0 + drop, i64::MAX, i64::MAX),
        );
        let near = near.filter(|(cell, came_from)| {
            let steps = cell_steps(**cell, obs.cell);
            (steps <= take) | ((steps <= drop) & was_shown(came_from))
        });
        let now_held: BTreeSet<CellKey> = near.map(|(cell, _)| *cell).collect();
        for cell in &now_held {
            plan.recipients.entry(*cell).or_default().push(obs.session);
        }
        held.cubes.insert(obs.session, now_held);
    }
    plan
}
