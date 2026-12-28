//! ★ THE STEPS THAT WAIT FOR THEIR HEAD (slice 2's part 2d; ruling PH49; the step 1 plan's §3.65 item 2; the track's
//! decisions under PH30): a step that places a thing here, with no row and no state guard, waits for the directory's
//! head of its subject. The orchestrator sends that head right after the step, on the same lane, so the head normally
//! comes in the step's own delivery.
//!
//! The steps: a crossing's envelope that lands a child (`kinds::land`), and a re-home (`saga_arms::on_re_home`). Each
//! carries the fence of the directory's commit, and the orchestrator sends each one only after that commit. So at a
//! first delivery the head names this shard at the step's fence, and at a late copy it names another node or a newer
//! fence. The head's verdict ([`verdict`]):
//! - it names this shard at the step's fence: the step applies (journaled and acknowledged, as before);
//! - it is newer than the step, it names another node at the step's fence, or it holds no record: the step is refused,
//!   counted (`placing_steps_refused`), with no row and no acknowledgement;
//! - it is older than the step: the step waits on.
//!
//! A step that still waits at the end of its drain asks for its head once (`DirectoryOp::HeadRead`); a step that waits
//! W ticks (`StubConfig::rows_life_ticks`) leaves, counted (`placing_steps_waited_out`). A live saga sends its step
//! again.
//!
//! Owns: the book of waiting steps, the verdict, the asks and the wait-out. Does NOT own: what a step does when it
//! applies (the table of kinds and the re-home's arm do that), or what a thing is: the book keys a step by its
//! subject's directory key and never reads its bytes (HR2).
//!
//! **Example.** A copy of a hull's envelope into System 7 at fence 7 comes after the hull left for the galaxy at fence
//! 9. System 7 holds no row and no lease of the hull, so the envelope waits here. System 7 asks for the hull's head,
//! which names the galaxy at fence 9, so System 7 refuses the envelope, and the hull flies on in the galaxy only.
//!
//! Cost: one entry for each waiting step; one head read only where the head did not come in the step's delivery; the
//! wait-out reads the due entries only. Crash: a restarted shard loses the book (RAM); a live saga sends its step again.

use super::exterior::AdoptSide;
use super::lives::{InWait, Lives, is_over, step_in_wait};
use super::{
    AppliedSteps, Dots, GhostColliderRegistration, Handed, PendingCrossings, RealmRegions,
    StubConfig, StubStats, placed_again,
};
use crate::io::MsgClass;
use crate::runtime::{ClockSample, OutboundBox};
use bevy_ecs::prelude::Resource;
use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet};
use vd_core::glam::DVec3;
use vd_core::placement::PlacementLedger;
use vd_core::pose::{RealmId, StampedPose};
use vd_core::{EntityId, Fence, NodeId, TransferId};
use vd_wire::intershard::{InterShardFlow, ReHomeCmd};
use vd_wire::seams::directory::{AuthorityRef, DirectoryKey, DirectoryOp, OwnerRecord};

/// An envelope's arrival, held while it waits: its pose and spin already placed in this realm's frame when it came
/// (the receiver's one conversion), its bytes as they came. It lands by its row of the table of kinds when its head
/// applies it.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct HeldArrival {
    pub transfer: TransferId,
    pub step_id: u32,
    pub fence: Fence,
    pub entity: EntityId,
    pub to_realm: RealmId,
    pub pose: StampedPose,
    pub spin: DVec3,
    /// ★ The record as it came: a head that comes later than the window places the thing once more (F8-16a).
    pub came: Handed,
    pub state: Vec<u8>,
}

impl HeldArrival {
    /// The arrival that the table of kinds lands, borrowed from this held one.
    pub(crate) fn as_arrival(&self) -> super::kinds::Arrival<'_> {
        super::kinds::Arrival {
            transfer: self.transfer,
            step_id: self.step_id,
            fence: self.fence,
            entity: self.entity,
            to_realm: self.to_realm,
            pose: self.pose,
            spin: self.spin,
            came: self.came,
            state: &self.state,
        }
    }
}

/// A step that places a thing here and waits for its head.
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum PlacingStep {
    /// A crossing's envelope, placed when it came.
    Arrival(Box<HeldArrival>),
    /// A re-home, as its command came.
    ReHome(Box<ReHomeCmd>),
}

impl PlacingStep {
    /// The hand-over that sent the step.
    pub(crate) fn transfer(&self) -> TransferId {
        match self {
            PlacingStep::Arrival(held) => held.transfer,
            PlacingStep::ReHome(cmd) => cmd.transfer,
        }
    }

    /// The fence of the directory's commit that the step carries.
    pub(crate) fn fence(&self) -> Fence {
        match self {
            PlacingStep::Arrival(held) => held.fence,
            PlacingStep::ReHome(cmd) => cmd.new_fence,
        }
    }
}

/// ★ THE BOOK OF STEPS THAT WAIT FOR THEIR HEAD (slice 2's part 2d): at most one step for each subject (the step with the
/// larger fence stays), the lives of the waits for the wait-out ([`Lives`]), and the subjects to ask for at the end of
/// the drain. RAM only, as the rows are.
#[derive(Resource, Debug, Default)]
pub struct PlacingSteps {
    waiting: BTreeMap<DirectoryKey, PlacingStep>,
    lives: Lives<DirectoryKey>,
    to_ask: BTreeSet<DirectoryKey>,
}

/// What a head says to the step that waits for it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Verdict {
    /// The head names this shard at the step's fence: the step applies.
    Apply,
    /// The head is newer, names another node at the step's fence, or holds no record: the step is refused.
    Refuse,
    /// The head is older than the step: the step waits on.
    Wait,
}

/// ★ THE HEAD'S VERDICT on a waiting step at `step` (the fence of its commit), for this shard `self_node`. Monomorphic
/// (HR5). Example: a re-home of a player into System 7 at fence 4 meets the head at fence 5 on the galaxy's shard: the
/// player left System 7 after that re-home, so the copy is refused.
pub(crate) fn verdict(step: Fence, record: Option<&OwnerRecord>, self_node: NodeId) -> Verdict {
    match record.map(|r| {
        (
            r.fence.cmp(&step),
            r.authority == AuthorityRef::Shard(self_node),
        )
    }) {
        None | Some((Ordering::Greater, _) | (Ordering::Equal, false)) => Verdict::Refuse,
        Some((Ordering::Less, _)) => Verdict::Wait,
        Some((Ordering::Equal, true)) => Verdict::Apply,
    }
}

impl PlacingSteps {
    /// ★ A STEP WAITS for the head of `key`, from the local tick `now`, by the one rule that the waiting crossings have too
    /// ([`step_in_wait`]):
    /// - a second delivery of the waiting step (the same hand-over at the same fence) keeps the wait and its start;
    /// - a step with a smaller fence than the waiting one is refused, counted;
    /// - another step with an equal or larger fence takes the place of the waiting one, which is refused, counted.
    ///
    /// ★ A STEP IS ITS HAND-OVER AND ITS FENCE (the step 1 plan's §3.67 item 3): a saga re-homes one thing again with its
    /// own id at a newer fence. Example: a saga re-homes a hull to System 7 at fence 8 and then at fence 9; the step at
    /// fence 9 takes the place of the one at fence 8, so the head at fence 9 lands the hull at once.
    ///
    /// In each case the shard asks for the head at the end of this drain, unless the head comes first.
    pub(crate) fn park(
        &mut self,
        key: DirectoryKey,
        step: PlacingStep,
        now: u64,
        stats: &mut StubStats,
    ) {
        let held = self.waiting.get(&key).map(|w| (w.fence(), w.transfer()));
        match step_in_wait(held, (step.fence(), step.transfer())) {
            InWait::Same => {}
            InWait::Older => stats.placing_steps_refused += 1,
            InWait::Takes => {
                let gave_place = self.waiting.insert(key, step).is_some();
                stats.placing_steps_refused += u64::from(gave_place);
                self.lives.start(key, now);
            }
        }
        self.to_ask.insert(key);
    }

    /// ★ THE HEAD OF `key` DECIDES ITS WAITING STEP, before the head does what it does: returns the step to apply when
    /// the head names this shard at the step's fence; a refused step leaves the book, counted; an older head leaves it
    /// waiting. A head with no waiting step returns `None`.
    pub(crate) fn decide(
        &mut self,
        key: DirectoryKey,
        record: Option<&OwnerRecord>,
        self_node: NodeId,
        stats: &mut StubStats,
    ) -> Option<PlacingStep> {
        let fence = self.waiting.get(&key)?.fence();
        match verdict(fence, record, self_node) {
            Verdict::Wait => None,
            Verdict::Refuse => {
                let _ = self.take(key);
                stats.placing_steps_refused += 1;
                None
            }
            Verdict::Apply => self.take(key),
        }
    }

    /// The waiting step of `key`, out of the book.
    fn take(&mut self, key: DirectoryKey) -> Option<PlacingStep> {
        self.lives.end(key);
        self.waiting.remove(&key)
    }

    /// ★ THE END OF THE DRAIN at the local tick `now`: each step that waited `life` ticks leaves, counted
    /// (`placing_steps_waited_out`); then each subject whose step came in this drain and still waits asks for its head
    /// once (`DirectoryOp::HeadRead` to the orchestrator). `life` 0 is disarmed (unit rigs only): no step leaves. The
    /// wait-out reads the due entries only.
    pub(crate) fn end_of_drain(
        &mut self,
        now: u64,
        life: u32,
        orchestrator: NodeId,
        stats: &mut StubStats,
        outbox: &mut OutboundBox,
    ) {
        while let Some((_, key)) = self
            .lives
            .first()
            .filter(|(since, _)| is_over(*since, now, life))
        {
            let _ = self.take(key);
            stats.placing_steps_waited_out += 1;
        }
        for key in std::mem::take(&mut self.to_ask) {
            if self.waiting.contains_key(&key) {
                outbox.push_flow(
                    orchestrator,
                    MsgClass::Saga,
                    &InterShardFlow::Directory(DirectoryOp::HeadRead { key }),
                );
            }
        }
    }

    /// How many steps wait for their head (the census).
    #[must_use]
    pub fn len(&self) -> usize {
        self.waiting.len()
    }

    /// Whether no step waits.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.waiting.is_empty()
    }
}

/// ★ The book and the tick that a step which may wait needs where it lands: `decided` is set when the step's head has
/// already applied it, so the step lands at once.
pub(crate) struct WaitSide<'a> {
    pub book: &'a mut PlacingSteps,
    pub now: u64,
    pub decided: bool,
}

/// The stores that a waiting step lands in when its head applies it.
pub(crate) struct ApplySide<'a> {
    pub config: &'a StubConfig,
    pub clock: &'a ClockSample,
    pub self_node: NodeId,
    /// The fence of this shard's realm lease, where it holds one: a re-home applies only then, as at its arrival.
    pub realm_held: Option<Fence>,
    pub regions: &'a mut RealmRegions,
    pub placements: &'a PlacementLedger,
    pub dots: &'a mut Dots,
    pub applied: &'a mut AppliedSteps,
    pub pending: &'a mut PendingCrossings,
    pub registration: &'a mut GhostColliderRegistration,
    pub adopt: AdoptSide<'a>,
    pub stats: &'a mut StubStats,
    pub outbox: &'a mut OutboundBox,
}

/// ★ A HEAD DECIDES THE STEP THAT WAITS FOR IT (slice 2's part 2d; the step 1 plan's §3.65 item 2.3), before the head
/// does what it does: a step that the head applies lands by its own path, with `decided` set (an envelope by the table
/// of kinds, a re-home by its arm); a re-home applies only where this shard holds its realm's lease, else it leaves,
/// counted as at its arrival (`re_home_without_realm`). Monomorphic (HR5).
///
/// ★ An envelope whose head comes later than the window is placed once more before it lands (F8-16a; [`placed_again`]).
///
/// **Example.** A hull's envelope into the galaxy at fence 7 waits here, and the hull's head comes right after it,
/// naming the galaxy's shard at fence 7: the galaxy adopts the hull and acknowledges the envelope, and then the head
/// affirms the hull's lease, as it did before part 2d.
pub(crate) fn decide_at_head(
    key: DirectoryKey,
    record: Option<&OwnerRecord>,
    book: &mut PlacingSteps,
    side: ApplySide<'_>,
) {
    let decided = book.decide(key, record, side.self_node, side.stats);
    let waits = WaitSide {
        book,
        now: side.clock.local_tick.0,
        decided: true,
    };
    match (decided, side.realm_held) {
        (None, _) => {}
        (Some(PlacingStep::Arrival(mut held)), _) => {
            let again = placed_again(
                &held.came,
                held.pose.universe_tick,
                side.config,
                side.regions,
                side.placements,
                side.stats,
            );
            (held.pose, held.spin) = again.unwrap_or((held.pose, held.spin));
            super::kinds::land(
                held.as_arrival(),
                super::kinds::Landing {
                    config: side.config,
                    regions: side.regions,
                    adopt: side.adopt,
                    dots: side.dots,
                    applied: side.applied,
                    pending: side.pending,
                    tick: side.clock.universe_tick,
                    stats: side.stats,
                    outbox: side.outbox,
                    waits,
                },
            );
        }
        (Some(PlacingStep::ReHome(cmd)), Some(realm_fence)) => super::on_re_home(
            *cmd,
            side.config,
            side.regions,
            side.placements,
            side.self_node,
            realm_fence,
            side.clock,
            side.dots,
            side.adopt,
            side.applied,
            side.registration,
            waits,
            side.stats,
            side.outbox,
        ),
        (Some(PlacingStep::ReHome(_)), None) => side.stats.re_home_without_realm += 1,
    }
}
