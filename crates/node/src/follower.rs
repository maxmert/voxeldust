//! The follower side of universe time: every non-orchestrator node observes the
//! orchestrator's `ClockSync` broadcasts through a monotonic clamp
//! (`FollowerClock`) — backward slew is REJECTED AS DATA and counted, never
//! applied (`docs/design/identity_persistence.md` §clock; R7).

use bevy_ecs::prelude::{Res, ResMut, Resource, Schedule, World};
use vd_core::NodeId;
use vd_sim::io::{Inbound, MsgClass};
use vd_sim::runtime::{ClockSample, InboundBox};
use vd_wire::intershard::InterShardFlow;
use vd_wire::seams::directory::DirectoryOp;

use crate::universe_clock::{FollowerClock, SyncOutcome};

/// The follower clamp (None until the first sync arrives) plus its honesty
/// counters — anomalies are counted on a metric, never silently swallowed.
#[derive(Resource, Debug, Default)]
pub struct FollowerState {
    pub clock: Option<FollowerClock>,
    /// ★ WHO DRIVES THIS NODE'S CLOCK, and who answers the questions of its peer book ([`crate::peer_book`]): the
    /// orchestrator, by its number in the boot's configuration (F8-15b, ruling PH83; the step 1 plan's §3.119 item 3
    /// (g)). Before, it was whoever had sent the last clock message. `None`: a rig whose node follows no clock.
    pub orchestrator: Option<NodeId>,
    /// Backward-slew observations rejected by the clamp.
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

/// Install the clock-follower system (shards and gateways). `orchestrator` drives the clock of this node.
pub fn register_clock_follower(world: &mut World, schedule: &mut Schedule, orchestrator: NodeId) {
    world.insert_resource(FollowerState {
        orchestrator: Some(orchestrator),
        ..FollowerState::default()
    });
    schedule.add_systems(observe_clock_syncs);
}

fn observe_clock_syncs(
    inbox: Res<InboundBox>,
    mut state: ResMut<FollowerState>,
    mut sample: ResMut<ClockSample>,
) {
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
                state.clock = Some(FollowerClock::new(epoch, universe_tick));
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
        let clock = state.clock.as_ref().expect("set above");
        sample.universe_tick = clock.now();
        sample.epoch = clock.epoch();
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
        register_clock_follower(&mut world, &mut schedule, ORCH);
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
    /// time after each of its words and refuses none of them; each foreign word is counted, and no other error is.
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
            vec![wire(MsgClass::Membership, sync_bytes(11, 7))],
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
            ([(false, 0), (true, 10), (true, 10), (true, 11)], 3, 0, 0),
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
