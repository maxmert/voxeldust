//! The follower side of universe time: the clock of every other computer than the orchestrator goes on by the time that
//! passed, and the orchestrator's `ClockSync` broadcasts correct it (`FollowerClock`; ★ F8-16b, ruling PH83). Backward slew
//! is REJECTED AS DATA and counted, never applied (`docs/design/identity_persistence.md` §clock; R7).

use bevy_ecs::prelude::{Res, ResMut, Resource, Schedule, World};
use vd_core::NodeId;
use vd_sim::io::{Inbound, MsgClass};
use vd_sim::rlm::ClockBounds;
use vd_sim::runtime::{ClockSample, InboundBox, LeaseClock};
use vd_wire::intershard::InterShardFlow;
use vd_wire::seams::directory::DirectoryOp;

use crate::universe_clock::{FollowerClock, SyncOutcome};

/// The follower clamp (None until the first sync arrives) plus its honesty
/// counters — anomalies are counted on a metric, never silently swallowed.
#[derive(Resource, Debug)]
pub struct FollowerState {
    pub clock: Option<FollowerClock>,
    /// ★ WHO DRIVES THIS NODE'S CLOCK, and who answers the questions of its peer book ([`crate::peer_book`]): the
    /// orchestrator, by its number in the boot's configuration (F8-15b, ruling PH83; the step 1 plan's §3.119 item 3
    /// (g)). Before, it was whoever had sent the last clock message. `None`: a rig whose node follows no clock.
    pub orchestrator: Option<NodeId>,
    /// ★ How far this node's clock goes on by itself (F8-16b).
    pub bounds: ClockBounds,
    /// The words that were older than one before them: the line brought them in another order.
    pub rejected_backward: u64,
    /// Syncs carrying a different epoch than the one first observed (a wiped or
    /// rolled universe) — fail-safe ignored, loudly counted.
    pub epoch_mismatches: u64,
    /// Membership-class frames that did not decode to a `ClockSync` (a malformed
    /// payload or an unexpected arm on the membership class). Ignored, but counted
    /// so the failure is observable rather than log-only (ROB-E2E-1). 0 in any
    /// healthy run.
    pub undecodable: u64,
    /// The messages on the clock's class that another node than the orchestrator sent. Each one is refused: a clock
    /// never goes back, so one foreign word would move this node ahead of the universe for good.
    pub foreign: u64,
}

impl FollowerState {
    /// The state of a node that heard no word yet. `orchestrator`: who drives its clock.
    #[must_use]
    pub fn new(orchestrator: Option<NodeId>, bounds: ClockBounds) -> FollowerState {
        FollowerState {
            clock: None,
            orchestrator,
            bounds,
            rejected_backward: 0,
            epoch_mismatches: 0,
            undecodable: 0,
            foreign: 0,
        }
    }
}

/// Install the clock-follower system (shards and gateways). `orchestrator` drives the clock of this node, which goes on by
/// itself within `bounds`.
pub fn register_clock_follower(
    world: &mut World,
    schedule: &mut Schedule,
    orchestrator: NodeId,
    bounds: ClockBounds,
) {
    world.insert_resource(FollowerState::new(Some(orchestrator), bounds));
    // ★ F8-16c (ruling PH83; the step 1 plan's §3.126, rule C-5): the clock that the age of a lease is read on.
    world.insert_resource(LeaseClock::default());
    schedule.add_systems(observe_clock_syncs);
}

/// ★ ONE TICK OF THIS NODE'S CLOCK (F8-16b): it goes on by the periods that passed, and then the words of the orchestrator
/// that came correct it.
///
/// ★ F8-16c (ruling PH83; the step 1 plan's §3.126, rule C-5): each word also goes to the clock that a lease is read on, in the order of
/// its coming. And a word that is further ahead than any new start of the orchestrator explains says that this machine stood
/// ([`LeaseClock::stood`]): the missed periods count as a hang from here on ([`ClockSample::own_time`]), so the next tick reads the age of
/// its lease with them.
fn observe_clock_syncs(
    inbox: Res<InboundBox>,
    mut state: ResMut<FollowerState>,
    mut sample: ResMut<ClockSample>,
    mut leases: ResMut<LeaseClock>,
) {
    let before = state.clock.map(|clock| clock.now());
    if let Some(clock) = &mut state.clock {
        clock.goes_on(sample.passed);
    }
    let bounds = state.bounds;
    for msg in &inbox.0 {
        let Inbound::Wire { from, class, bytes } = msg else {
            continue;
        };
        if *class != MsgClass::Membership {
            continue;
        }
        if Some(*from) != state.orchestrator {
            state.foreign += 1;
            if state.foreign == 1 {
                tracing::error!(
                    from = from.0,
                    "A MESSAGE ON THE CLOCK'S CLASS came from a node that is not the orchestrator. It is refused, and \
                     so is each later one (counted): the orchestrator alone drives the clock of this node"
                );
            }
            continue;
        }
        let Ok(InterShardFlow::Directory(DirectoryOp::ClockSync {
            universe_tick,
            epoch,
        })) = postcard::from_bytes::<InterShardFlow>(bytes)
        else {
            state.undecodable += 1;
            tracing::error!("undecodable membership-class message");
            continue;
        };
        match &mut state.clock {
            None => {
                state.clock = Some(FollowerClock::new(epoch, universe_tick, bounds));
            }
            Some(clock) => {
                if clock.epoch() != epoch {
                    state.epoch_mismatches += 1;
                    continue;
                }
                if let SyncOutcome::RejectedBackward { .. } = clock.observe(universe_tick) {
                    state.rejected_backward += 1;
                }
            }
        }
        let stood = leases.stood(universe_tick, sample.own_time(), bounds.window_ticks);
        if stood > 0 {
            tracing::warn!(
                periods = stood,
                "THIS MACHINE STOOD: the universe went on for so long, and the clock of this machine did not"
            );
        }
        sample.passed += stood;
        sample.hung += stood;
        leases.hears(universe_tick, &sample);
    }
    if let Some(clock) = &state.clock {
        (sample.universe_tick, sample.epoch) = (clock.now(), clock.epoch());
        sample.elapsed = before.map_or(0, |before| clock.now().0 - before.0);
    }
    // RLM Step 2 (D-Finding-1 / L2): set the synced gate ONCE the clock exists, at fn EXIT — NOT inside
    // the loop (which fires only on delivery ticks → a sync-flap the run-condition would inherit). Once
    // `state.clock` is `Some` it never resets, so every subsequent tick reads `synced = true`.
    if !sample.synced && state.clock.is_some() {
        tracing::debug!("CLOCK SYNCED: first ClockSync applied — the gated authors run from here");
    }
    sample.synced = state.clock.is_some();
}

#[cfg(test)]
mod goes_on;
#[cfg(test)]
mod lease_clock;
#[cfg(test)]
mod tests {
    use super::*;
    use bevy_ecs::prelude::World;
    use vd_core::{EpochId, MsgId, NodeId, UniverseTick};

    /// The orchestrator, by its number in the boot's configuration.
    const ORCH: NodeId = NodeId(1);

    fn sync_bytes(tick: u64, epoch: u64) -> Vec<u8> {
        postcard::to_allocvec(&InterShardFlow::Directory(DirectoryOp::ClockSync {
            universe_tick: UniverseTick(tick),
            epoch: EpochId(epoch),
        }))
        .expect("encode")
    }

    fn rig() -> (World, Schedule) {
        let mut world = World::new();
        world.insert_resource(InboundBox::default());
        world.insert_resource(ClockSample::default());
        let mut schedule = vd_sim::schedule::tick_schedule();
        register_clock_follower(&mut world, &mut schedule, ORCH, crate::universe_clock::GAME);
        (world, schedule)
    }

    fn observe(world: &mut World, schedule: &mut Schedule, inbound: Vec<Inbound>) {
        world.resource_mut::<InboundBox>().0 = inbound;
        schedule.run(world);
    }

    fn wire(class: MsgClass, bytes: Vec<u8>) -> Inbound {
        wire_of(ORCH, class, bytes)
    }

    fn wire_of(from: NodeId, class: MsgClass, bytes: Vec<u8>) -> Inbound {
        let bytes = bytes.into();
        Inbound::Wire { from, class, bytes }
    }

    /// ★ G-CLOCK-SOURCE (F8-15b, ruling PH83; the step 1 plan's §3.119 item 4): THE ORCHESTRATOR ALONE DRIVES A CLOCK.
    /// A player's program says a time a million ticks ahead, once before the orchestrator's first word and once after
    /// it, and a planet's computer says garbage on the clock's class. Required: this node stands at the orchestrator's
    /// time after each of its words and refuses none of them; each foreign word is counted, and no other error is. (★ RESTATED
    /// by F8-16b: the orchestrator's own word of the third tick is lost, and this node goes on by itself.)
    /// PREDICTED on the code before: FAILS (a clock never goes back, so this node stays a million ticks ahead of the
    /// universe for good).
    ///
    /// **Example.** A player with a changed game client sends one clock message to the gateway. Before, the gateway
    /// was 14 hours ahead of every star system from then on, and nobody could play over it.
    #[test]
    fn g_clock_source_the_orchestrator_alone_drives_a_clock() {
        const PLAYER: NodeId = NodeId(101);
        const PLANET: NodeId = NodeId(1_007);
        let (mut world, mut schedule) = rig();
        let ahead = || wire_of(PLAYER, MsgClass::Membership, sync_bytes(1_000_000, 7));
        let garbage = wire_of(PLANET, MsgClass::Membership, vec![0xFF, 0x00]);
        let ticks = [
            vec![ahead()],
            vec![wire(MsgClass::Membership, sync_bytes(10, 7))],
            vec![ahead(), garbage],
            vec![wire(MsgClass::Membership, sync_bytes(12, 7))],
        ];
        let stands = ticks.map(|inbound| {
            observe(&mut world, &mut schedule, inbound);
            let sample = world.resource::<ClockSample>();
            (sample.synced, sample.universe_tick.0)
        });
        let state = world.resource::<FollowerState>();
        assert_eq!(
            (
                stands,
                state.foreign,
                state.rejected_backward,
                state.undecodable
            ),
            ([(false, 0), (true, 10), (true, 11), (true, 12)], 3, 0, 0),
            "[G-CLOCK-SOURCE] (whether the clock runs, and its time, after each tick; the foreign words; the refused \
             words of the orchestrator; the words that nobody can read)"
        );
    }

    #[test]
    fn first_sync_initializes_then_advances_monotonically() {
        let (mut world, mut schedule) = rig();
        observe(
            &mut world,
            &mut schedule,
            vec![wire(MsgClass::Membership, sync_bytes(10, 7))],
        );
        let sample = *world.resource::<ClockSample>();
        assert_eq!(sample.universe_tick, UniverseTick(10));
        assert_eq!(sample.epoch, EpochId(7));

        // Forward and equal observations apply cleanly.
        observe(
            &mut world,
            &mut schedule,
            vec![
                wire(MsgClass::Membership, sync_bytes(12, 7)),
                wire(MsgClass::Membership, sync_bytes(12, 7)),
            ],
        );
        assert_eq!(
            world.resource::<ClockSample>().universe_tick,
            UniverseTick(12)
        );
        assert_eq!(world.resource::<FollowerState>().rejected_backward, 0);
    }

    #[test]
    fn backward_slew_is_rejected_and_counted_never_applied() {
        let (mut world, mut schedule) = rig();
        observe(
            &mut world,
            &mut schedule,
            vec![
                wire(MsgClass::Membership, sync_bytes(20, 7)),
                wire(MsgClass::Membership, sync_bytes(5, 7)),
            ],
        );
        assert_eq!(
            world.resource::<ClockSample>().universe_tick,
            UniverseTick(20),
            "time never rewinds"
        );
        assert_eq!(world.resource::<FollowerState>().rejected_backward, 1);
    }

    #[test]
    fn epoch_mismatch_is_failsafe_ignored_and_counted() {
        let (mut world, mut schedule) = rig();
        observe(
            &mut world,
            &mut schedule,
            vec![
                wire(MsgClass::Membership, sync_bytes(20, 7)),
                wire(MsgClass::Membership, sync_bytes(30, 8)),
            ],
        );
        let sample = *world.resource::<ClockSample>();
        assert_eq!(
            sample.universe_tick,
            UniverseTick(20),
            "foreign epoch ignored"
        );
        assert_eq!(sample.epoch, EpochId(7));
        assert_eq!(world.resource::<FollowerState>().epoch_mismatches, 1);
    }

    #[test]
    fn non_sync_traffic_is_ignored() {
        let (mut world, mut schedule) = rig();
        observe(
            &mut world,
            &mut schedule,
            vec![
                // Wrong class.
                wire(MsgClass::Control, sync_bytes(10, 7)),
                // Right class, undecodable.
                wire(MsgClass::Membership, vec![0xFF, 0x00]),
                // Right class, wrong directory op.
                wire(
                    MsgClass::Membership,
                    postcard::to_allocvec(&InterShardFlow::Directory(DirectoryOp::HeadRead {
                        key: vd_wire::seams::directory::DirectoryKey::Session(vd_core::SessionId(
                            1,
                        )),
                    }))
                    .expect("encode"),
                ),
                // Non-wire inbound.
                Inbound::NodeUnreachable {
                    to: NodeId(9),
                    class: MsgClass::Membership,
                    undelivered: MsgId(0),
                },
            ],
        );
        assert_eq!(world.resource::<FollowerState>().clock, None);
        assert_eq!(
            world.resource::<ClockSample>().universe_tick,
            UniverseTick(0)
        );
        // Both membership frames that did not yield a ClockSync — the undecodable
        // garbage AND the valid-but-wrong directory op — are COUNTED (ROB-E2E-1);
        // the wrong-class frame is skipped before decode, so it adds nothing.
        assert_eq!(world.resource::<FollowerState>().undecodable, 2);
    }
}
