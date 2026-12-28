//! ★ F8-3, THE PAUSE (ruling PH62; the step 1 plan's §3.92; the track's decisions under PH30, NOT A RULING): a realm
//! that cannot confirm its lease PAUSES and keeps its things, and the directory's word resumes it or releases it.
//!
//! Owns: the resource [`RealmPause`] (the realm's own mark, the copies of players that the pause stopped, the tick of
//! the last resume, the picture's wait), the pause ([`pause_realm`]), the resume and the release at the realm's own
//! head ([`resume_realm`], [`release_realm`]), the answers to each paused thing's own head after the resume
//! ([`paused_copy_at_head`], [`paused_hull_at_head`], [`paused_copy_reads`]), and the picture's wait for those answers
//! ([`PictureWait`]).
//!
//! Does NOT own: the lease's timing (`crate::directory::lease_self_fence_due`), the states of a copy's authority
//! (`crate::authority`), the hulls' paused set (the motion book, `stub::authored::MovingChildren`), nor the loose book
//! (`stub::loose_book`). It names no kind of thing and no kind of realm: a copy, a child and a loose thing are each kept
//! by the one rule, and each is resumed or released by its own key's head.
//!
//! ★ WHY A PAUSE (§3.92 items 1 and 2): before F8-3 a realm whose lease went unconfirmed past its grace dropped its loose
//! things (a counted loss, D-7) and kept its other things owned; so an outage of the orchestrator of about 3 s lost the
//! crates of every realm (N8), a realm cut off kept a player or a hull that the orchestrator moved elsewhere (N10), and
//! nothing told a stopped thing whether it was still its own. Now a pause keeps every thing where it is, nothing steps
//! and no owner act leaves the realm, and the directory's word decides each thing (identity_persistence §1 rule 4, §9:
//! "a brief realm freeze").
//!
//! **Example.** The galaxy's computer loses its link to the orchestrator for 6 s. After 3 s its realm pauses: the walker
//! in the galaxy, a ship that flies there and a crate that floats there stop where they are. When the link comes back,
//! the galaxy's realm head names the galaxy's computer again: the crate goes on at once, and the walker and the ship go
//! on when their own heads answer, each from where it stopped. If the orchestrator had moved the ship to System 7 in
//! the meantime, the ship's head names System 7, and the galaxy lets its copy go.

use crate::authority::{Authority, AuthorityCmd};
use crate::stub::authored::MovingChildren;
use crate::stub::{
    CoHostedAuthority, Dot, ExteriorAuthority, OwnedTransients, RealmAuthority, StubStats,
    self_fence_drop_transients,
};
use bevy_ecs::prelude::Resource;
use std::collections::BTreeSet;
use vd_core::ids::UniverseTick;
use vd_core::pose::RealmId;
use vd_core::{EntityId, Fence, NodeId, TickId};
use vd_wire::seams::directory::{AuthorityRef, DirectoryKey, DirectoryOp, OwnerRecord};

/// ★ THE PAUSE OF THIS SHARD'S REALM (F8-3; the step 1 plan's §3.92 item 3). Empty in the steady state: no mark, no
/// paused copy. Each part is a short list of the things that the pause stopped, never a set over the realm's things.
#[derive(Resource, Debug, Default)]
pub struct RealmPause {
    /// The realm's own pause: `Some` from the pause until a head of the realm names this shard again.
    pub mark: Option<PauseMark>,
    /// Each copy of a player that a pause stopped, by its thing: from the pause until its own key's head answers, or until
    /// the copy leaves by another way (a demote, a removal). ★ By the thing alone (F8-16c, rule B-8; the step 1 plan's
    /// §3.125): a body that a re-home landed with no client gets the session of its player later, also in a pause, so the
    /// session at the pause does not find it.
    pub copies: BTreeSet<EntityId>,
    /// The universe tick of the last resume (nought before the first): a loose thing counts its gap from it, so it does
    /// not catch up the paused time (item 3 (e)).
    pub resumed_at: UniverseTick,
    /// ★ The shard's local tick of the last resume, `None` before the first (F8-13, ADDED after the review of its code;
    /// the step 1 plan's §3.114 item 9 (f)): at that tick the realm says what it says at a beat
    /// ([`resumes_at`](Self::resumes_at)).
    pub resumed_tick: Option<TickId>,
    /// ★ The picture's wait after the last resume (item 8): the paused copies that have had no answer of their head.
    pub picture: PictureWait,
    /// ★ F7-2 (ruling PH64; the step 1 plan's §3.94 item 3 (a)): the keys of the paused things of a released realm
    /// whose own head has not answered since the release. Empty in the steady state and after each answer; emptied at a
    /// resume.
    pub asking: BTreeSet<DirectoryKey>,
}

/// ★ THE PICTURE RESUMES WITH ITS COPIES (the step 1 plan's §3.92 item 8; found by G-PAUSE-COST; the track's decision
/// under PH30): at the realm's resume each paused copy waits for its own head, and the realm sends its gateways no
/// frame until each copy has had one answer, at most one cadence after the resume. Before this wait the resume's
/// first frame carried no paused copy (a paused copy does not simulate, so it emits no row), and the gateway was told
/// that each paused player left each observer's interest: every client saw the realm's players vanish for one round
/// trip and come back. A short list of the copies that a pause stopped, never a set over the realm's things; empty in
/// the steady state.
///
/// **Example.** The galaxy's computer comes back after an outage of 6 s with 40 players paused. Their 40 heads answer
/// one round trip later; until then each client keeps the picture of the pause, and then the 40 players move on
/// together.
///
/// ★ F8-13 (ruling PH83; the step 1 plan's §3.114 part (b); D-PHYS-1 (vvvvvv)): THE WINDOW FRAMES AND THE RELAY WAIT
/// FOR THE PAUSED CHILDREN ([`lanes_wait`](Self::lanes_wait)), at most the same one cadence. The realm's window frames
/// and its relay to its parent state where each child that can be paused is. Before F8-13 they stated a paused child
/// before its own head answered, so a realm whose child had moved to another realm drew it for one round trip beside
/// its new holder.
/// Example: the orchestrator brought a ship back to System 7 while the galaxy was cut off; at the heal the galaxy sends
/// no window frame until the ship's head names System 7, and then none of its frames holds the ship.
#[derive(Debug, Default)]
pub struct PictureWait {
    /// The paused copies that have had no answer of their own head since the resume.
    copies: BTreeSet<EntityId>,
    /// The shard's local tick at which the picture stops waiting.
    until: TickId,
}

impl PictureWait {
    /// The paused copy of `entity` had its own head's answer (any answer), or it left the paused list.
    pub(crate) fn answered(&mut self, entity: EntityId) {
        self.copies.remove(&entity);
    }

    /// Whether the picture waits at the shard's local tick `now`. At the wait's end with a copy still waiting the wait
    /// goes, counted once: a copy with no answer then leaves the picture (it may be a zombie) until its answer comes.
    pub(crate) fn holds(&mut self, now: TickId, stats: &mut StubStats) -> bool {
        if self.copies.is_empty() {
            return false;
        }
        if now < self.until {
            return true;
        }
        self.copies.clear();
        stats.picture_wait_ended_unanswered += 1;
        false
    }

    /// ★ F8-13: whether the window frames and the relay wait at the shard's local tick `now`: a child is still paused
    /// (its own head has not resumed or released it), and the wait has not ended. After the wait's end they state a
    /// paused child where it stands, as before F8-13. In the steady state the wait's end is past, so this reads two
    /// words.
    pub(crate) fn lanes_wait(&self, now: TickId, driven: &MovingChildren) -> bool {
        (now < self.until) & driven.has_paused()
    }
}

/// ★ THE MARK OF A PAUSED REALM (§3.92 item 3 (a)): the lease that this shard held when it paused, the shard's own tick
/// of the pause, and whether a head that names another holder released the realm's loose things.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PauseMark {
    /// The fence of the realm's lease that this shard held when it paused.
    pub fence: Fence,
    /// The shard's local tick of the pause.
    pub since: TickId,
    /// Whether a head that names another holder released the realm's loose things (D-7's declared loss).
    pub released: bool,
}

impl RealmPause {
    /// Whether this shard's realm is paused.
    #[must_use]
    pub fn is_paused(&self) -> bool {
        self.mark.is_some()
    }

    /// ★ The fence of the realm's lease, `held` now or held when the realm paused (F8-16c; ruling PH83; the step 1 plan's
    /// §3.125, rule B-9). The names of a loose thing's hand-overs are made with it, and a pause changes no name.
    ///
    /// **Example.** System 7's computer hears in its pause that a crate's hand-over took the crate nowhere. It finds the
    /// hand-over's name with the lease that it held when it paused.
    pub(crate) fn lease_or(&self, held: Option<Fence>) -> Option<Fence> {
        held.or(self.mark.map(|mark| mark.fence))
    }

    /// ★ A RESUME IS A BEAT (F8-13, ADDED after the review of its code; the step 1 plan's §3.114 item 9 (f)): whether the
    /// realm resumed at the shard's local tick `now`. A pause longer than two beats is longer than the realm's parent and
    /// its children keep its word (the occupancy bit up, the interest down), so the realm says both at its first tick,
    /// not up to one beat later.
    ///
    /// **Example.** The home planet's computer comes back after an outage of 6 s with a player beside a city. At its first
    /// tick the planet tells its star system that somebody is there, and it tells the city that somebody looks at it.
    pub(crate) fn resumes_at(&self, now: TickId) -> bool {
        self.resumed_tick == Some(now)
    }

    /// ★ A THING THAT THE LAST PAUSE LEFT BEHIND (F8-16b, rule 5): its place speaks at the tick `at`, no later than the last
    /// resume, and the universe went on since: the thing did not live the ticks from there on. `before` is the tick of the
    /// realm's pass before this one, at which the place of each thing that lives speaks. (A clock that stands in the pause
    /// makes the tick of the pause and the tick of the resume ONE tick.)
    ///
    /// **Example.** The orchestrator hangs for eight seconds, so the universe stands at the tick 194. System 7 pauses at the
    /// tick 194 and resumes at the tick 194; then the clock goes on to 200. A player whose own lease comes back at the tick
    /// 201 stands at the tick 194: seven ticks behind the planet.
    pub(crate) fn left_behind(&self, at: UniverseTick, before: UniverseTick) -> bool {
        let since = self.resumed_at.max(before);
        self.resumed_tick.is_some() & (at <= self.resumed_at) & (at < since)
    }

    /// ★ THE TICK OF THE PAUSE IS LIVED (F8-16b, rule 5): whether the pause began in this shard's tick `now`. The hulls of the
    /// realm took their step of that tick before anything paused it, so each other thing takes its own too.
    pub(crate) fn began_at(&self, now: TickId) -> bool {
        self.mark.is_some_and(|mark| mark.since == now)
    }

    /// ★ Whether a word of the directory in this tick (`now`) stopped the copy `dot` before its step of that tick (FOUND by a
    /// reader): the pause began now, and the copy's place speaks at the tick `before` of the realm's last pass. A copy that
    /// an earlier pause stopped speaks at an older tick: it waits for its own lease, and lives none.
    ///
    /// **Example.** The orchestrator lost its record of the star system and says so. The star system pauses in that tick, and
    /// a player stops beside the ship that flies with them. Before, the player stopped one tick of the ship's way behind it:
    /// 375 m in a low orbit.
    pub(crate) fn stops_it_now(&self, dot: &Dot, now: TickId, before: UniverseTick) -> bool {
        self.began_at(now) & is_paused(&dot.authority) & (dot.pose.universe_tick >= before)
    }

    /// ★ F7-2 (ruling PH64; the step 1 plan's §3.94): whether a head that names another holder released this paused
    /// realm.
    #[must_use]
    pub fn is_released(&self) -> bool {
        self.mark.is_some_and(|mark| mark.released)
    }

    /// ★ F7-2: the realm's state, as a paused thing's own head reads it.
    pub(crate) fn state(&self) -> RealmState {
        match self.mark {
            None => RealmState::Unpaused,
            Some(mark) if mark.released => RealmState::Released,
            Some(_) => RealmState::Paused,
        }
    }
}

/// ★ F7-2 (ruling PH64; the step 1 plan's §3.94 item 3): the state of this shard's realm, as a paused thing's own head
/// reads it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RealmState {
    /// No pause: the realm holds its lease, or a boot has not taken it yet.
    Unpaused,
    /// Paused, and no head has named another holder: each paused thing waits for the realm's own answer.
    Paused,
    /// Paused, and a head named another holder (the release): each paused thing's own head decides its end.
    Released,
}

/// The stores that a pause changes, bundled so each caller stays legible.
pub(crate) struct PauseSide<'a> {
    pub(crate) dots: &'a mut crate::stub::CopyBook,
    pub(crate) driven: &'a mut MovingChildren,
    pub(crate) exterior: &'a mut ExteriorAuthority,
    pub(crate) cohosted: &'a mut CoHostedAuthority,
}

/// ★ THE PAUSE (§3.92 item 3 (a)): a realm that holds its lease drops its authority and keeps each thing that it holds.
/// Each owned copy of a player goes `Paused` at its fence; each hull whose lease the realm holds goes into the paused
/// set of its children with that lease's fence; each loose thing stays in its book; the co-hosted realms' leases go
/// (they are asked for again after the resume). A realm that holds no lease has nothing to pause. One pass over the
/// realm's copies and its leased children, once a pause: never at a tick.
///
/// **Example.** System 7's lease goes unconfirmed for 3 s: a player in System 7 stops in mid-stride, a ship on its way
/// to the planet stops, and a crate that floats beside it stops. Nothing of them is lost.
pub(crate) fn pause_realm(
    since: TickId,
    authority: &mut RealmAuthority,
    pause: &mut RealmPause,
    side: PauseSide<'_>,
    stats: &mut StubStats,
) {
    let Some(fence) = authority.0.take() else {
        return;
    };
    for dot in side.dots.values_mut() {
        pause_copy(dot, &mut pause.copies, stats);
    }
    for (child, lease) in std::mem::take(&mut side.exterior.0) {
        side.driven.pause_child(child, lease);
        // ★ F8-13 (ruling PH83; the step 1 plan's §3.114 part (a)): the child waits for its lease, and asks at the
        // first pass after the resume.
        side.exterior.1.child_waits(child, since.0);
        stats.hulls_paused += 1;
    }
    side.cohosted.0.clear();
    pause.mark = Some(PauseMark {
        fence,
        since,
        released: false,
    });
    stats.realm_paused += 1;
    tracing::warn!(
        ?fence,
        "REALM PAUSED: its lease is not confirmed; its things wait where they are"
    );
}

/// One copy at a pause: an owned copy stops at its fence and joins the paused copies; any other copy is left as it is
/// (a ghost, a frozen copy in its demote, a copy that waits for its grant).
fn pause_copy(dot: &mut Dot, copies: &mut BTreeSet<EntityId>, stats: &mut StubStats) {
    if !dot.authority.simulates() {
        return;
    }
    dot.authority = dot
        .authority
        .apply(AuthorityCmd::Pause)
        .expect("an owned copy pauses at its own fence");
    dot.ends_its_wait();
    copies.insert(dot.entity);
    stats.copies_paused += 1;
}

/// ★ THE RESUME (§3.92 item 3 (c)): the realm's head names this shard again, and the caller holds the lease at the
/// record's fence. The mark goes, and the loose things count their gap from `now` (item 3 (e): no catch-up of the paused
/// time). A realm that was not paused changes nothing. The paused copies and children wait for their own heads.
pub(crate) fn resume_realm(
    now: UniverseTick,
    local: TickId,
    wait_ticks: u64,
    pause: &mut RealmPause,
    stats: &mut StubStats,
) {
    if pause.mark.take().is_some() {
        pause.resumed_at = now;
        pause.resumed_tick = Some(local);
        // ★ F7-2 (the step 1 plan's §3.94 item 3 (b)): after a resume each paused thing asks by F8-3's rule.
        pause.asking.clear();
        pause.picture = PictureWait {
            copies: pause.copies.clone(),
            until: TickId(local.0 + wait_ticks),
        };
        stats.realm_resumed += 1;
        tracing::info!(?now, "REALM RESUMED: its head names this shard again");
    }
}

/// ★ THE RELEASE (§3.92 item 3 (c)): the realm's head names another holder while this realm is paused, so its loose
/// things are dropped (D-7's declared loss, now only where another holder took the realm), once a pause. The realm stays
/// paused, so its durable things stay paused and keep their state until their own heads answer.
///
/// **Example.** The launcher gives System 7 to the spare while System 7's own computer is cut off: when the link comes
/// back, System 7's head names the spare, and the cut-off computer drops its crates (the spare holds the realm now).
pub(crate) fn release_realm(
    pause: &mut RealmPause,
    owned: &mut OwnedTransients,
    stats: &mut StubStats,
) {
    let Some(mark) = pause.mark.as_mut().filter(|mark| !mark.released) else {
        return;
    };
    mark.released = true;
    self_fence_drop_transients(owned, stats);
    stats.realm_released += 1;
    tracing::warn!("REALM RELEASED: another holder has the realm; its loose things are dropped");
}

/// ★ F7-2, THE RELEASE'S READS (ruling PH64; the step 1 plan's §3.94 item 3 (a)): at the release each copy that the
/// pause stopped and each hull in the paused set asks for its own key's head (a player's `Entity` key, a hull's `Ship`
/// key), and its key waits in `asking` until its answer comes. One pass over the paused things, once a release.
///
/// **Example.** The launcher gives System 7 to the spare while System 7's computer is cut off with a walker and a ship
/// paused in it. When the link comes back, the head of System 7 names the spare, and the cut-off computer reads the
/// walker's head and the ship's head.
pub(crate) fn ask_at_release(pause: &mut RealmPause, driven: &MovingChildren) -> Vec<DirectoryOp> {
    pause.asking = pause
        .copies
        .iter()
        .map(|entity| DirectoryKey::Entity(*entity))
        .chain(
            driven
                .paused()
                .filter_map(|(child, _)| DirectoryKey::exterior_of(child)),
        )
        .collect();
    release_reads(pause)
}

/// ★ F7-2: the reads of the paused things of a released realm whose answer has not come (empty in the steady state).
pub(crate) fn release_reads(pause: &RealmPause) -> Vec<DirectoryOp> {
    pause
        .asking
        .iter()
        .map(|key| DirectoryOp::HeadRead { key: *key })
        .collect()
}

/// ★ EACH PAUSED COPY ASKS FOR ITS OWN KEY'S HEAD (§3.92 item 3 (d)), at each recheck while the realm holds its lease.
/// The list is the paused copies alone: empty in the steady state, so a recheck reads one empty set.
pub(crate) fn paused_copy_reads(pause: &RealmPause) -> impl Iterator<Item = DirectoryOp> + '_ {
    pause.copies.iter().map(|entity| DirectoryOp::HeadRead {
        key: DirectoryKey::Entity(*entity),
    })
}

/// ★ A PAUSED COPY'S OWN HEAD (§3.92 item 3 (d)): a head that names this shard at the copy's fence or a newer one makes it
/// `Owned` at the record's fence; a head that names another holder at a newer fence makes it a ghost of that holder (the
/// zombie fences itself); a head at the copy's fence or an older one leaves it paused, and it asks again. Whether the head
/// was a paused copy's answer: where it was not, the caller goes on as before F8-3. A copy that left the paused state by
/// another way (a demote, a removal) leaves the list here.
///
/// ★ F7-2 (ruling PH64; the step 1 plan's §3.94 item 3 (a)): at a released realm (`realm_held` false) this shard has
/// no lease to resume a copy with, so a head that names this shard keeps it paused, as a fence that is not newer does:
/// the only copy that the directory knows (counted, `release_heads_kept`).
///
/// ★ THE COPY IS FOUND BY ITS THING (F8-16c, rule B-8; the step 1 plan's §3.125; D-PHYS-1 (mmmmmmmmmmmmm); FOUND by the sweep
/// of random faults): the player's input slot takes a body that has no client also in a pause, and the body gets the
/// player's session then. Before, the pause named the session of the body's own key, so the head's answer found no copy
/// there: the copy left the list and stayed paused for good, and no stick moved the player.
///
/// **Example.** The orchestrator took a walker from a cut-off System 7 into the planet at fence 4 while System 7 held its
/// copy paused at fence 3. When the link comes back, the walker's head names the planet at fence 4: System 7's copy
/// becomes a ghost, and only the planet's copy moves the walker.
#[allow(clippy::too_many_arguments)]
pub(crate) fn paused_copy_at_head(
    entity: EntityId,
    record: &OwnerRecord,
    self_node: NodeId,
    at_tick: TickId,
    realm_held: bool,
    // ★ F8-16a: the crossings in flight here and the holds of this shard, which a copy that is fenced here ends and opens
    // (`stale::ends_at_the_head`).
    in_flight: &mut crate::stub::RequestInFlight,
    holds: crate::stub::stale::SourceHolds<'_>,
    pause: &mut RealmPause,
    dots: &mut crate::stub::CopyBook,
    // ★ F7-9 (ruling PH75; the step 1 plan's §3.105 item 3 (b)): a copy fenced here is a tombstone.
    tombs: &mut crate::stub::waiting::Tombstones,
    stats: &mut StubStats,
) -> bool {
    // Any head of the copy after the resume is its answer for the picture's wait (item 8).
    pause.picture.answered(entity);
    if !pause.copies.contains(&entity) {
        return false;
    }
    let paused = dots
        .copies_of(entity)
        .find(|(_, dot)| is_paused(&dot.authority))
        .map(|(session, _)| session);
    let Some(session) = paused else {
        pause.copies.remove(&entity);
        return false;
    };
    let dot = dots.get_mut(&session).expect("this copy was just found");
    let ours = record.authority == AuthorityRef::Shard(self_node);
    if ours & !realm_held {
        stats.release_heads_kept += 1;
        return true;
    }
    let answer = if ours {
        dot.authority.apply(AuthorityCmd::Resume {
            fence: record.fence,
        })
    } else {
        dot.authority.apply(AuthorityCmd::Demote {
            new_owner_fence: record.fence,
            at_tick,
        })
    };
    let Ok(next) = answer else {
        *kept_counter(realm_held, stats) += 1;
        return true;
    };
    pause.copies.remove(&entity);
    dot.authority = next;
    if ours {
        // The copy holds its lease at the record's fence (its own or a newer one), as a grant gives it.
        dot.entity_fence = record.fence;
        stats.paused_copies_resumed += 1;
    } else {
        // ★ F7-9: the fenced copy holds nothing of its thing, and its life as a tombstone starts. ★ CORRECTED after the
        // build's first runs (the step 1 plan's §3.105 item 9, correction B), and by F8-16a: but where this shard's flush
        // handed the thing over. That copy is the crossing's seam copy: its hold opens, its crossing ends here, and the
        // new owner's delete ends it.
        let at = (record.fence, at_tick);
        crate::stub::stale::ends_at_the_head(session, dot, at, in_flight, holds, tombs, stats);
        stats.paused_copies_fenced += 1;
    }
    true
}

/// ★ F7-2: the counter of a head that left a paused copy paused: F8-3's while the realm holds its lease, the release's
/// at a released realm. Monomorphic (HR5).
fn kept_counter(realm_held: bool, stats: &mut StubStats) -> &mut u64 {
    if realm_held {
        &mut stats.paused_copies_kept
    } else {
        &mut stats.release_heads_kept
    }
}

/// Whether a copy is paused. Monomorphic (HR5).
fn is_paused(authority: &Authority) -> bool {
    matches!(authority, Authority::Paused { .. })
}

/// ★ WHAT A PAUSED HULL'S OWN HEAD DOES (§3.92 item 3 (d)): the caller's answer at the hull's head.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PausedHull {
    /// The hull is not paused here: the caller goes on as before F8-3.
    NotPaused,
    /// The head names this shard: the hull leaves the paused set, and the caller's lease rule gives the lease.
    Resumed,
    /// The head names another holder at a fence newer than the paused lease: the caller releases the hull.
    Released,
    /// No record, or another holder at the paused lease's fence or an older one: the hull stays paused and asks again.
    Stays,
}

/// ★ A PAUSED HULL'S OWN HEAD (§3.92 item 3 (d)), after the realm's resume: a head that names this shard takes the hull
/// out of the paused set; a head that names another holder at a fence newer than the paused lease says to release it;
/// any other head, and any head while the realm is still paused, leaves it paused. A hull that is not paused here is not
/// this rule's. ★ F7-2 (ruling PH64; the step 1 plan's §3.94 item 3 (a)): at a released realm a head that names another
/// holder at a newer fence says to release it, and any other head leaves it paused, the only copy that the directory
/// knows (counted, `release_heads_kept`).
///
/// **Example.** The galaxy held a ship's lease at fence 5 when it paused; the orchestrator brought the ship back to
/// System 7 at fence 6. When the link comes back, the ship's head names System 7 at fence 6, and the galaxy releases its
/// copy of the ship: one realm moves the ship.
pub(crate) fn paused_hull_at_head(
    child: RealmId,
    record: Option<&OwnerRecord>,
    self_node: NodeId,
    realm: RealmState,
    driven: &mut MovingChildren,
    stats: &mut StubStats,
) -> PausedHull {
    let Some(lease) = driven.paused_fence(child) else {
        return PausedHull::NotPaused;
    };
    match realm {
        // While the realm itself is paused, no paused child is resumed or released: each asks after the resume.
        RealmState::Paused => PausedHull::Stays,
        RealmState::Released => hull_at_release(record, self_node, lease, stats),
        RealmState::Unpaused => hull_after_resume(child, record, self_node, lease, driven, stats),
    }
}

/// ★ F7-2: a paused hull's own head at a released realm. Monomorphic (HR5).
fn hull_at_release(
    record: Option<&OwnerRecord>,
    self_node: NodeId,
    lease: Fence,
    stats: &mut StubStats,
) -> PausedHull {
    let newer_holder =
        record.is_some_and(|r| (r.authority != AuthorityRef::Shard(self_node)) & (r.fence > lease));
    if newer_holder {
        stats.paused_hulls_released += 1;
        return PausedHull::Released;
    }
    stats.release_heads_kept += 1;
    PausedHull::Stays
}

/// A paused hull's own head after the realm's resume (F8-3's rule). Monomorphic (HR5).
fn hull_after_resume(
    child: RealmId,
    record: Option<&OwnerRecord>,
    self_node: NodeId,
    lease: Fence,
    driven: &mut MovingChildren,
    stats: &mut StubStats,
) -> PausedHull {
    let Some(record) = record else {
        return PausedHull::Stays;
    };
    if record.authority == AuthorityRef::Shard(self_node) {
        driven.unpause(child);
        stats.paused_hulls_resumed += 1;
        return PausedHull::Resumed;
    }
    if record.fence > lease {
        stats.paused_hulls_released += 1;
        return PausedHull::Released;
    }
    PausedHull::Stays
}
