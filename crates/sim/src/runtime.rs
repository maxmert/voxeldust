//! The per-tick runtime resources every node's systems read and write — the pure
//! half of the drain → run → flush tick shape (`vd-node` owns the phases; systems
//! see only these resources, never the transport — sealed shards).
//!
//! Lives in `vd-sim` so feature systems (sim) and gateway systems
//! (`vd-connection-plane`) share one vocabulary without depending on `vd-node`
//! (dependency law: bins → node → sim → wire → core).

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use bevy_ecs::prelude::Resource;
use vd_core::{EpochId, NodeId, TickId, UniverseTick};

use crate::capability::NodeKind;
use crate::io::{Bytes, Inbound, MsgClass};

/// Messages drained from the transport this tick, readable by systems.
#[derive(Resource, Debug, Default)]
pub struct InboundBox(pub Vec<Inbound>);

/// ★ THE COMPUTERS WHOSE END THIS NODE HEARD IN THIS TICK (F8-15b, ruling PH83; the step 1 plan's §3.119 item 3 (c)).
/// The node runtime writes it before the schedule runs, and the game drops what it kept about them. The word is
/// certain: the launcher that started the process says that it ended, and its number never comes again.
///
/// **Example.** A ship's computer ended. The gateway takes it off the list of the computers whose words it reads.
#[derive(Resource, Debug, Default, PartialEq, Eq)]
pub struct EndedPeers(pub Vec<NodeId>);

/// ★ THE COMPUTERS THAT LOST A WORD SINCE THE LAST TICK (F8-15e, ruling PH83; the step 1 plan's §3.123 item 3 (e)), and
/// how. The flush writes the book anew in each tick, the next tick's notices of the transport come on top, and the game
/// reads it then. A word is said once, so from there on such a computer can know something wrong for good.
///
/// **Example.** A player's line carries almost nothing, and four thousand words wait for the player's client. The
/// oldest one says that a hull took the player on board, and it goes. The gateway finds the client here.
#[derive(Resource, Debug, Default, PartialEq, Eq)]
pub struct LostWords(pub BTreeMap<NodeId, LostWord>);

/// How a word was lost ([`LostWords`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LostWord {
    /// So much waited for the peer that the flush dropped a reliable word ([`OutboundStagingCap`]).
    LineTooSlow,
    /// The word was longer than any frame, so the transport refused it for good ([`crate::io::ShedReason::Unframable`]).
    TooLong,
}

/// Messages systems want sent; flushed to the transport at tick end. A refusal
/// (`QueueFull`) is never a loss — the refused payload is returned and stays queued
/// for the next tick. The carried-over backlog is itself BOUNDED by
/// [`OutboundStagingCap`] (a peer that stays congested while systems keep producing
/// toward it would otherwise grow this `Vec` without limit — an OOM vector at load);
/// the node's flush sheds the oldest staged frames past the cap with a loud counted
/// drop. The transport's own per-peer capacity bounds what it *accepts*, not what
/// this staging buffer *holds* — those are distinct ceilings.
///
/// The second field counts THE FORGOTTEN FRAMES (2026-09-05, the vanished-client wedge; made
/// immediate 2026-09-06): frames dropped from this box because the consumer that produced them has
/// ended its relationship with their peer (a gateway closing a dead client's session). Without the
/// forget a dead peer's backlog sat in this box until the cap shed it, and the shed took every other
/// peer's reliable frames with it. Written through [`OutboundBox::forget_peer`], taken by the flush
/// for its report.
///
/// ★ The third field counts THE BULK BYTES THAT WAIT FOR EACH PEER (F8-15a, ruling PH83; the step 1 plan's §3.118
/// item 3 (n)): what the transport still held at the last flush, and what was staged since. [`OutboundBox::push_bulk`]
/// adds to it, the flush writes it again ([`OutboundBox::count_bulk`]), and a producer of tiles reads it
/// ([`OutboundBox::bulk_room`]). A peer for which nothing waits has no row.
///
/// ★ The fourth field names THE PEERS THAT ARE BEHIND WITH THEIR WORDS (F8-15e, ruling PH83; the step 1 plan's §3.123
/// item 3 (e)): each of them was told a whole picture ([`OutboundBox::push_picture`]), and [`WORDS_AHEAD_BYTES`] or
/// more of its words still waited at the last flush ([`OutboundBox::count_words`]).
///
/// ★ The fifth field holds THE WORDS THAT GO BEHIND EACH OTHER WORD OF THE TICK (F8-15e, a review's finding; the step 1
/// plan's §3.123 item 3 (h)): [`OutboundBox::push_behind`] adds to it, and the last system of the tick puts them at the
/// end of the first field ([`OutboundBox::close_the_tick`]).
///
/// ★ The sixth field names THE PEERS OF THE CLOCK (F8-16c, ruling PH83; the step 1 plan's §3.126, rule C-5): in the tick each peer
/// that was told the clock's word or was to be told it ([`OutboundBox::push_clock`]), and behind the flush each of them for which
/// [`CLOCK_WORDS_AHEAD`] words of the clock still wait ([`OutboundBox::count_clock`]).
#[derive(Resource, Debug, Default)]
pub struct OutboundBox(
    pub Vec<(NodeId, MsgClass, Bytes, crate::io::Durability)>,
    pub usize,
    pub BTreeMap<NodeId, usize>,
    pub BTreeSet<NodeId>,
    pub Vec<(NodeId, MsgClass, Bytes, crate::io::Durability)>,
    pub BTreeSet<NodeId>,
);

/// ★ HOW MUCH OF THE BULK LANE MAY WAIT FOR ONE PEER, in bytes (F8-15a, ruling PH83; the step 1 plan's §3.118 item 3
/// (n)): two and a half megabytes, what one beat of half a second carries at the ruled pace of about 5 MiB a second for
/// a session (ruling B86 item 8). A producer fills the lane up to this number and no further, so the one number is the
/// pace on a fast line and the brake on a slow one. On a line of 10 Mbit a second, the slowest one of that ruling, it
/// is 2.1 s of tiles. The mesh's window of one lane (4 MiB) has room for it and for one more message.
///
/// **Example.** A player lands over the slowest line. The gateway has 100 MB of ground for the player. At each beat it
/// adds what the line carried since the last one, about 0.6 MB, and never more than 2.5 MiB wait.
pub const BULK_AHEAD_BYTES: usize = 80 * 32 * 1024;

/// ★ What the smallest Bulk frame counts for while it waits. A part of a tile can be some hundred bytes long. With this
/// floor at most 2 560 frames of tiles wait for one peer.
pub const BULK_FRAME_FLOOR_BYTES: usize = 1024;

/// ★ FROM HOW MANY WAITING BYTES ON A PEER IS BEHIND WITH ITS WORDS (F8-15e, ruling PH83; the step 1 plan's §3.123 item
/// 3 (e)): 64 KiB. The slowest line of ruling B86 item 8 (10 Mbit a second) carries them in a twentieth of a second, so
/// a line that holds them for half a second is slower than any line that the game is made for.
pub const WORDS_AHEAD_BYTES: usize = 64 * 1024;

/// ★ HOW MANY WORDS OF THE UNIVERSE'S CLOCK WAIT FOR ONE PEER AT MOST (F8-16c, ruling PH83; the step 1 plan's §3.126, rule C-5 (a)):
/// four. The orchestrator says the clock's next word to a computer only where fewer of them waited at its last flush, and the lease
/// clock of that computer ([`LeaseClock`]) reads each word by this same number. So both ends count with one constant, and the orchestrator
/// takes a build that changes it first.
///
/// Two computers of one place acknowledge a word in less than a tick, so one waits. Four leaves room for a way of some ticks there and back.
/// More of them would make each lease read older and each start longer, by one word for each.
pub const CLOCK_WORDS_AHEAD: usize = 4;

/// What a Bulk frame of `len` bytes counts for while it waits.
#[must_use]
pub fn bulk_weight(len: usize) -> usize {
    len.max(BULK_FRAME_FLOOR_BYTES)
}

/// The most that a node carries over from tick to tick for ONE PEER (per peer since 2026-09-05), while a lane of that peer
/// takes no more. Past it the flush drops that peer's oldest droppable frames first: a newer snapshot or input takes the
/// place of an older one. A RELIABLE frame goes only where no droppable one is left, and that loss has its own `error!`
/// line and its own count. This is the reliability-aware rule of [`crate::io::BoundedInbox`] applied to what goes out: a
/// loud sign of overload, never a silent growth.
///
/// ★ F8-17c (ruling PH86; the step 1 plan's §3.129): IT COUNTS BYTES, as the lanes do ([`crate::io::waiting_weight`]). It was
/// a number of frames before, 4 096. The game says the words of one tick all in one moment, so a number of frames is a
/// bound on what one tick may say. Ten thousand questions of one tick that found a full lane lost six thousand of them, on
/// a cluster where nothing was wrong.
///
/// ★ F8-15a: the ground's tiles never bring a peer here, because their producers ask for room
/// ([`OutboundBox::bulk_room`]). So a peer that reaches the cap takes none of the game's own words for a long time: it
/// is silent, and the lease machinery and the end of its link judge it.
///
/// ★ F8-15d (ruling PH83; the step 1 plan's §3.122): a PASSING word ([`Durability::Passing`](crate::io::Durability)) is
/// droppable too, because the next one of its kind replaces it. And A FRAME OF THE BULK LANE IS NEVER DROPPED HERE, nor
/// counted: the realm's shard and the gateway send each tile once, so a tile that was dropped would lack for ever. What
/// waits there has its own bound, in bytes, at its producer.
///
/// **Example.** A gateway's computer takes nothing for a long time. Eighty parts of the home planet's ground wait for it,
/// and then four megabytes of words of the game. The oldest views go. No part of the ground does.
///
/// Operational param with ONE home (this `Default`, never an inline literal at the
/// flush site — HR "no magic numbers"); it folds into `TransportTuning` when that
/// struct reaches the node tier (P1, alongside the existing `wire::framing` /
/// `io-prod` tuning notes). Tests/bins override by inserting a different value.
#[derive(Resource, Clone, Copy, Debug, PartialEq, Eq)]
pub struct OutboundStagingCap {
    /// Bytes, each frame with the weight of its keeping ([`crate::io::waiting_weight`]).
    pub bytes: usize,
}

impl Default for OutboundStagingCap {
    fn default() -> Self {
        // As much as one lane of the mesh holds. A lane takes what one tick says, so on a healthy cluster nothing waits
        // here. In an outage thirty thousand of the smallest words wait, and the flush walks them in a quarter of a
        // millisecond (MEASURED).
        OutboundStagingCap {
            bytes: 4 * 1024 * 1024,
        }
    }
}

impl OutboundBox {
    /// Forget every frame staged toward `node` — NOW, not at the flush. Example: the gateway learns
    /// that the pilot's client process died; the levels and beats it queued for that process are
    /// for nobody, so it forgets the peer and they are dropped instead of the cap shedding them.
    ///
    /// ★ IMMEDIATE, never deferred (2026-09-06, measured in k3d): a `Hello` from a client's NEW
    /// process replaces its live session — the old session's frames are forgotten and the new
    /// `Welcome` is staged, in the SAME tick. A forget applied at the flush dropped that `Welcome`
    /// with the corpse's frames, and the new client waited for it forever. What is staged at the
    /// moment of the forget is the ended relationship's; what comes after is the next one's.
    pub fn forget_peer(&mut self, node: NodeId) {
        let before = self.0.len() + self.4.len();
        self.0.retain(|(to, _, _, _)| *to != node);
        self.4.retain(|(to, _, _, _)| *to != node);
        self.1 += before - self.0.len() - self.4.len();
    }

    /// ★ SAY A WORD BEHIND EACH OTHER WORD OF THIS TICK (F8-15e, a review's finding): one lane keeps its order, so who
    /// hears this word has heard all that the tick said on the lane before it.
    ///
    /// **Example.** A player lands in the galaxy. In the same tick the galaxy's computer finds System 7 in the player's
    /// range, and states where it stands. The gateway hears that first, and "the player is here" last.
    pub fn push_behind(&mut self, to: NodeId, class: MsgClass, bytes: Bytes) {
        let durability = crate::io::Durability::Ephemeral;
        self.4.push((to, class, bytes, durability));
    }

    /// ★ THE TICK HAS SAID ITS OTHER WORDS: the ones that go behind them ([`push_behind`](Self::push_behind)) take their
    /// place now.
    pub fn close_the_tick(&mut self) {
        self.0.append(&mut self.4);
    }

    /// ★ THE ONE DOOR OF THE BULK LANE (F8-15a, ruling PH83; the step 1 plan's §3.118 item 3 (n)): stage one message of
    /// the ground, the stars or the weather toward `to`, and count it with what waits there. A producer that has more
    /// than one message asks [`bulk_room`](Self::bulk_room) before each of them.
    pub fn push_bulk(&mut self, to: NodeId, bytes: Bytes) {
        *self.2.entry(to).or_default() += bulk_weight(bytes.len());
        let durability = crate::io::Durability::Ephemeral;
        self.0.push((to, MsgClass::Bulk, bytes, durability));
    }

    /// ★ HOW MANY BYTES MORE the Bulk lane toward `to` takes now: [`BULK_AHEAD_BYTES`] less what waits for `to`. A
    /// message that starts inside the room still goes whole, so what waits passes the number by less than one message.
    ///
    /// **Example.** Two megabytes of tiles wait for a player on a slow line, so the room is half a megabyte. For the
    /// player beside, on a fast line, nothing waits, and the room is two and a half.
    #[must_use]
    pub fn bulk_room(&self, to: NodeId) -> usize {
        BULK_AHEAD_BYTES.saturating_sub(self.2.get(&to).copied().unwrap_or_default())
    }

    /// ★ WHAT WAITS IS COUNTED AGAIN: the node's flush calls it after the tick's frames went out. `held` says what the
    /// transport holds on a peer's Bulk lane, and the frames that stay staged come on top.
    pub fn count_bulk(&mut self, held: &dyn Fn(NodeId) -> usize) {
        let peers = std::mem::take(&mut self.2).into_keys();
        let mut waits: BTreeMap<NodeId, usize> = peers.map(|peer| (peer, held(peer))).collect();
        for (to, class, bytes, _) in &self.0 {
            if *class == MsgClass::Bulk {
                *waits.entry(*to).or_insert_with(|| held(*to)) += bulk_weight(bytes.len());
            }
        }
        waits.retain(|_, bytes| *bytes > 0);
        self.2 = waits;
    }

    /// ★ TELL A CLIENT THE WHOLE PICTURE (F8-15e, ruling PH83; the step 1 plan's §3.123 item 3 (e)): stage the largest
    /// word that a gateway says, and let the flush ask whether `to` is behind with its words
    /// ([`count_words`](Self::count_words)).
    pub fn push_picture(&mut self, to: NodeId, bytes: Bytes) {
        let _ = self.3.insert(to);
        let durability = crate::io::Durability::Ephemeral;
        self.0.push((to, MsgClass::Control, bytes, durability));
    }

    /// ★ Whether the client `to` is behind with its words: [`WORDS_AHEAD_BYTES`] or more of them waited at the last
    /// flush. Such a client is not told the whole picture again, because each word after it would wait longer.
    ///
    /// **Example.** A hundred ships stand round a player, and the whole picture has 100 000 bytes. The gateway says it
    /// again twice a second, and the player's line carries half of that. So the player is told at each second beat.
    #[must_use]
    pub fn is_behind(&self, to: NodeId) -> bool {
        self.3.contains(&to)
    }

    /// ★ WHO IS BEHIND IS COUNTED AGAIN: the node's flush calls it after the tick's frames went out, for each client that
    /// was told a whole picture in this tick or was behind before it. `held` says what the transport holds of a peer's
    /// words, and the words that stay staged come on top. A client that has caught up is asked about no more.
    pub fn count_words(&mut self, held: &dyn Fn(NodeId) -> usize) {
        let peers = std::mem::take(&mut self.3);
        self.3 = self.behind(peers, MsgClass::Control, held, 0, WORDS_AHEAD_BYTES);
    }

    /// Each of `peers` for which `most` bytes or more wait on `class`: what the transport holds (`held`), and the frames that stay
    /// staged on top, each with its payload and `frame` bytes.
    fn behind(
        &self,
        peers: BTreeSet<NodeId>,
        class: MsgClass,
        held: &dyn Fn(NodeId) -> usize,
        frame: usize,
        most: usize,
    ) -> BTreeSet<NodeId> {
        let peers = peers.into_iter();
        let mut waits: BTreeMap<NodeId, usize> = peers.map(|peer| (peer, held(peer))).collect();
        for (to, _, bytes, _) in self.0.iter().filter(|(_, staged, ..)| *staged == class) {
            if let Some(waits) = waits.get_mut(to) {
                *waits += bytes.len() + frame;
            }
        }
        let behind = waits.into_iter().filter(|(_, bytes)| *bytes >= most);
        behind.map(|(peer, _)| peer).collect()
    }

    /// Encode one `InterShardFlow` and enqueue it to `to` on `class` — the ONE
    /// encode-and-push for every shard-bound flow (DRY-1: was hand-rolled at four sites —
    /// the saga runtime, the stub, and two orchestrator inlines). `class` is a PARAMETER,
    /// never hardcoded, so each caller states its message class deliberately (lease/CAS
    /// ride `Saga`; the clock broadcast rides `Membership`). The closed wire enums encode
    /// infallibly; the body is an `Arc`-backed `Bytes`.
    pub fn push_flow(
        &mut self,
        to: NodeId,
        class: MsgClass,
        flow: &vd_wire::intershard::InterShardFlow,
    ) {
        // The DEFAULT: Ephemeral (every re-driven flow — the common case), and Passing for the few that their sender says
        // again at its next beat ([`lasts`]). A producer-less one-shot uses
        // [`push_flow_durable`](Self::push_flow_durable) with `Retained`; that exception is enforced by the
        // `durability_class` conformance test, so the 99% of pushes stay a clean 3-arg call (DRY).
        self.push_flow_durable(to, class, flow, lasts(flow));
    }

    /// [`push_flow`](Self::push_flow) with an explicit [`Durability`](crate::io::Durability) — the producer-
    /// less one-shots (`TransientBatch`, `GhostFlow::Despawn`, `GhostFlow::SpawnV2`, per `FlowDurabilityClass`) pass `Retained` so
    /// the R-6d durable outbox mirrors + replays them across a source crash (D-6 #1).
    pub fn push_flow_durable(
        &mut self,
        to: NodeId,
        class: MsgClass,
        flow: &vd_wire::intershard::InterShardFlow,
        durability: crate::io::Durability,
    ) {
        let bytes = encoded(class, flow, durability);
        self.0.push((to, class, bytes, durability));
    }

    /// ★ F8-14c (ruling PH83; the step 1 plan's §3.117 item 3 (e)): ONE MESSAGE TO MANY PEERS, ENCODED ONCE. Each peer of
    /// `peers` gets what [`push_flow_durable`](Self::push_flow_durable) gives it, and all of them share the one encoding
    /// (`Bytes` is counted by reference), so a peer costs a pointer.
    ///
    /// **Example.** The orchestrator tells 1 000 shards the tick. It writes the message once, and 1 000 sends carry the
    /// same bytes. Before, it wrote the message 1 000 times, 20 times a second.
    pub fn push_flow_to(
        &mut self,
        peers: &mut dyn Iterator<Item = NodeId>,
        class: MsgClass,
        flow: &vd_wire::intershard::InterShardFlow,
        durability: crate::io::Durability,
    ) {
        let bytes = encoded(class, flow, durability);
        let sends = peers.map(|to| (to, class, bytes.clone(), durability));
        self.0.extend(sends);
    }

    /// ★ SAY THE CLOCK'S NEXT WORD (F8-16c, ruling PH83; the step 1 plan's §3.126, rule C-5 (a)): `flow` goes to each peer of `peers` that is
    /// not behind with the clock's words ([`count_clock`](Self::count_clock)), in their order, encoded once for all of them.
    ///
    /// A word of the clock is worth nothing once the next one is said, so who is not told this one lacks nothing: behind the words that
    /// wait it hears the newest one. And no backlog of old ones can come that a computer would take for the time of now.
    ///
    /// **Example.** The cable toward the planet's computer is out for ten seconds. Four words of the clock wait for it, and behind the
    /// heal the fifth one is the word of that moment. Before, two hundred words came first.
    pub fn push_clock(
        &mut self,
        peers: &mut dyn Iterator<Item = NodeId>,
        flow: &vd_wire::intershard::InterShardFlow,
    ) {
        let behind = std::mem::take(&mut self.5);
        let peers: Vec<NodeId> = peers.collect();
        let mut told = peers.iter().copied().filter(|peer| !behind.contains(peer));
        let durability = crate::io::Durability::Ephemeral;
        self.push_flow_to(&mut told, MsgClass::Membership, flow, durability);
        self.5 = peers.into_iter().collect();
    }

    /// ★ WHO IS BEHIND WITH THE CLOCK'S WORDS IS COUNTED AGAIN: the node's flush calls it after the tick's frames went out, for each
    /// peer of the clock. A peer is behind where the frames of the clock's class that wait for it weigh as much as
    /// [`CLOCK_WORDS_AHEAD`] of the smallest ones: `held` says what the transport holds, each frame with its
    /// [`WAITING_FRAME_BYTES`](crate::io::WAITING_FRAME_BYTES), and the frames that stay staged come on top. A word of the clock weighs a
    /// little more than the smallest frame, so never more than that many of them wait.
    pub fn count_clock(&mut self, held: &dyn Fn(NodeId) -> usize) {
        let frame = crate::io::WAITING_FRAME_BYTES;
        let peers = std::mem::take(&mut self.5);
        self.5 = self.behind(
            peers,
            MsgClass::Membership,
            held,
            frame,
            CLOCK_WORDS_AHEAD * frame,
        );
    }

    /// D-3 lease-liveness heartbeat: push one `LeaseRenew{key, fence}` per held key toward the
    /// orchestrator. A BRANCHLESS generic shim (HR5) — no `if`/`match`/`?`; ALL cadence + key-selection
    /// logic lives in the monomorphic callers (the gateway feeds its `Session` keys, the shard feeds its
    /// `Realm` + granted `Entity` keys — ONE mechanism, never a match-on-shard-kind, HR3). Renewals are
    /// idempotent-by-fence at `DirectoryCore::renew` and loss-tolerant (the next heartbeat covers a drop).
    pub fn push_renewals<I>(&mut self, keys: I, orchestrator: NodeId)
    where
        I: IntoIterator<Item = (vd_wire::seams::directory::DirectoryKey, vd_core::Fence)>,
    {
        for (key, fence) in keys {
            self.push_flow(
                orchestrator,
                MsgClass::Saga,
                &vd_wire::intershard::InterShardFlow::Directory(
                    vd_wire::seams::directory::DirectoryOp::LeaseRenew { key, fence },
                ),
            );
        }
    }
}

/// ★ WHAT THE NEXT ONE OF ITS KIND REPLACES, read off the flow (F8-17c, ruling PH86; the step 1 plan's §3.129): a question
/// to the directory, a renewal and a wish. Whoever says one says it again at the next beat, whatever became of this one. So
/// where too much waits for one computer, the node's staging throws the oldest of these away first
/// ([`OutboundStagingCap`]), and the words of the hand-overs stay.
///
/// **Example.** A hundred pilots fly beside a port with ten thousand parked ships. Twice a second the computer of their star
/// system asks the orchestrator who serves each ship. The cable toward the orchestrator is cut for three seconds while a
/// player goes aboard. The older questions go. The word of the hand-over stays, and it is there when the cable is whole.
fn lasts(flow: &vd_wire::intershard::InterShardFlow) -> crate::io::Durability {
    use vd_wire::intershard::InterShardFlow as Flow;
    use vd_wire::seams::directory::DirectoryOp as Op;
    match flow {
        Flow::Directory(Op::HeadRead { .. } | Op::LeaseRenew { .. }) | Flow::RealmDemand(_) => {
            crate::io::Durability::Passing
        }
        _ => crate::io::Durability::Ephemeral,
    }
}

/// The one encoding of a flow, with the two checks that stand at each push (F8-14c: the two pushes share it).
fn encoded(
    class: MsgClass,
    flow: &vd_wire::intershard::InterShardFlow,
    durability: crate::io::Durability,
) -> Bytes {
    // R-6d2b HARDENING (post-impl review): with `send`/`push_flow` defaulting `Ephemeral`, a producer-less
    // reliable flow (`FlowDurabilityClass::ProducerLessReliable`) pushed WITHOUT `Retained` is silently
    // lost on a source crash (D-6 #1). This fires at the push site on EVERY such push in EVERY debug/test
    // build — so a forgotten marker (incl. on a future P9-Signal / P6-BlockEdit producer-less flow) fails
    // LOUD immediately, not on manual test-authoring discipline. Debug-only (release hot path untouched);
    // it forces the CORRECT durability, a guard stronger than the vetted explicit-4-arg (which forced only
    // that SOME value be stated). The compile-time nested tripwires (`intershard_closed.rs`) are the twin.
    debug_assert!(
        !(flow.durability_class()
            == vd_wire::intershard::FlowDurabilityClass::ProducerLessReliable
            && durability != crate::io::Durability::Retained),
        "producer-less-reliable flow pushed Ephemeral (needs Retained — D-6 #1 silent-loss): {flow:?}"
    );
    // interplay-01 (2026-07-11 holistic audit): the SYMMETRIC half of the HR1 send seam. The durability guard
    // above forbids a producer-less-reliable flow riding `Ephemeral`; THIS forbids a SIDE-EFFECTING flow
    // (authority-gating, non-idempotent — Transfer/Saga/SagaAck/side-effecting Directory ops) riding an
    // UNRELIABLE carrier (Snapshot/Input/GhostDelta), where datagram loss would SILENTLY drop an
    // authority-gating message with a green suite. FireAndForget flows (ghost pose deltas) MAY ride Unreliable
    // — loss is correct there. Debug-only (release hot path untouched); it fires at EVERY offending push, so a
    // future P9-Signal / P6-BlockEdit / PvP-fire push on the wrong class fails LOUD the moment it is written —
    // the send-time twin of the compile-time `intershard_closed.rs` classifiers.
    debug_assert!(
        !(matches!(
            flow.effect_class(),
            vd_wire::intershard::EffectClass::SideEffecting { .. }
        ) && class.reliability() == crate::io::Reliability::Unreliable),
        "side-effecting flow pushed on an Unreliable carrier (needs a Reliable MsgClass — datagram loss \
         would silent-drop an authority-gating message): class={class:?} flow={flow:?}"
    );
    crate::io::bytes(postcard::to_allocvec(flow).expect("closed wire enums serialize infallibly"))
}

/// This node's identity + kind, readable by systems.
#[derive(Resource, Clone, Copy, Debug, PartialEq, Eq)]
pub struct NodeIdentity {
    pub node_id: NodeId,
    pub kind: NodeKind,
}

/// This node's current view of time, updated each tick by the node shell (local
/// tick) and by clock-sync observation (analytic clock — the FollowerClock's
/// monotonic clamp lives in `vd-node`; systems only read the sample).
#[derive(Resource, Clone, Copy, Debug, PartialEq, Eq)]
pub struct ClockSample {
    pub local_tick: TickId,
    pub universe_tick: UniverseTick,
    pub epoch: EpochId,
    /// ★ How many of this computer's periods passed since its last tick (F8-16b, ruling PH83; the step 1 plan's §3.124 part
    /// A2): one on schedule, and more where it hung.
    pub passed: u64,
    /// ★ By how many ticks the universe went on in this tick ([`ClockSample::universe_tick`]): one in a healthy cluster, none
    /// where this computer's clock stands, and more behind a hang. Each thing takes so many steps of its law.
    pub elapsed: u64,
    /// ★ In how many of its periods this computer took no tick, since its program began: the sum of its hangs (F8-16b;
    /// [`ClockSample::own_time`]).
    pub hung: u64,
    /// Whether this shard has received its FIRST `ClockSync` (RLM Step 2, D-Finding-1). `universe_tick`
    /// defaults to 0 — a VALID synced tick — so a `!= 0` test is wrong; this bit is the authoritative
    /// "the clock is live" gate. Set by `observe_clock_syncs` = `clock.is_some()` (never resets once
    /// `Some`). The author paths (`emit_realm_frames`/`evaluate_realm_boundaries`/`evaluate_realm_aoi`)
    /// `.run_if(has_synced)`, so a fresh shard authors NOTHING pre-sync (determinism).
    pub synced: bool,
}

impl ClockSample {
    /// ★ THIS COMPUTER'S OWN TIME, in its periods (F8-16b, ruling PH83; the step 1 plan's §3.124 part A2): its ticks, and the
    /// periods that passed while it hung. It goes on whether anybody speaks to this computer or not. The age of a lease is
    /// read on it.
    ///
    /// **Example.** A planet's computer hangs for ten seconds between its ticks 40 and 41. At the tick 41 its own time is
    /// 240, so it knows that nobody has confirmed its lease for ten seconds.
    #[must_use]
    pub fn own_time(&self) -> TickId {
        TickId(self.local_tick.0 + self.hung)
    }

    /// ★ The earliest moment of [`own_time`](Self::own_time) at which a word that this tick reads can have come. Behind a
    /// hang it waited in the line, and nobody knows for how long.
    #[must_use]
    pub fn heard_since(&self) -> TickId {
        let waited = self.passed.saturating_sub(1);
        TickId(self.own_time().0.saturating_sub(waited))
    }

    /// ★ WHETHER A BEAT COMES IN THIS TICK (F8-17b, rule (m); ruling PH83; the step 1 plan's §3.128): each `beat` periods of this computer's OWN TIME
    /// ([`own_time`](Self::own_time)) have one. A tick that covers several periods has the beats of all of them, once. A beat of nought never comes: its
    /// cadence is switched off. (The time in which the whole machine was suspended is told behind the tick that covers it, so its beats come in no tick. The next one comes within one beat.)
    ///
    /// **Why not a number of its ticks.** What a computer says once in a beat counts for some beats at another one, and that one counts the time that passes
    /// there. A computer that is too slow takes one tick in ten periods. By its ticks it said each such word once in a hundred periods: its lease ran out in
    /// between, and the orchestrator stopped the realms that it had asked for.
    ///
    /// **Example.** A thousand pilots fight in System 7, and each tick of its computer takes as long as ten. It renews its lease in each of its ticks, so once in
    /// half a second, as always.
    #[must_use]
    pub fn beats(&self, beat: u64) -> bool {
        self.turns(beat, 0)
    }

    /// ★ The same for one of many that have each a turn of their own in the beat, by the number `turn`, so that they do not all speak in one tick (F8-17b).
    #[must_use]
    pub fn turns(&self, beat: u64, turn: u64) -> bool {
        let at = self.own_time().0.wrapping_add(turn);
        crate::directory::due_within(beat, at, self.passed)
    }

    /// ★ The same for a beat that began to count at the moment `since` of this computer's own time: none at that moment itself (F8-17b).
    #[must_use]
    pub fn beats_since(&self, beat: u64, since: TickId) -> bool {
        let gone = self.own_time().0.saturating_sub(since.0);
        (gone != 0) & crate::directory::due_within(beat, gone, self.passed)
    }
}

/// ★ THE CLOCK THAT A LEASE IS READ ON (F8-16c, ruling PH83; the step 1 plan's §3.126, rule C-5): where the universe is now, for the
/// age of a lease. The directory says in each answer when it last heard the holder of a lease, as a tick of the universe. The holder
/// reads the age of its lease from there, so an answer that waited in a line is as old as its wait.
///
/// **Why not the world's clock** ([`ClockSample::universe_tick`]). That one must never lead the universe, so it stands where no word
/// comes. This one must never be behind the universe, because a holder that takes its lease for younger than it is holds a realm that
/// another computer has. So it goes on by this computer's own periods, also where no word comes.
///
/// ★ CAUSE AND EFFECT HOLD IT. The orchestrator says the clock's next word to a computer only where fewer than [`CLOCK_WORDS_AHEAD`] of
/// them wait for it ([`OutboundBox::push_clock`]), and a word waits until it is acknowledged. So each word was said BEHIND the coming of
/// the fourth newer word before it. The universe was at the word's tick then, and since then it went on by no more than this computer's
/// own time. That sum is the most that the universe can be at, whatever the line did to the words: how slow it is, how uneven, how
/// often it breaks. At each newer word this clock
/// - goes BACK to that sum where it is past it: the orchestrator stood for longer than its reserve holds, and lost time;
/// - stays as it is between the word and the sum;
/// - goes AHEAD to the sum where the word is ahead of it: the orchestrator started again, ahead of the time before it.
///
/// It knows nothing before its fifth word, and no answer about a lease counts until then. Where all is well it leads the universe by
/// five ticks, or by the way of an acknowledgement and three ticks where that is longer. So a lease reads by that much too old, and never
/// too young.
///
/// **What it does not cover.**
/// - An orchestrator that starts again goes ahead by a window of its reserve at most (57 ticks at 20 a second). Until its first word comes,
///   this clock is behind by that. The directory's horizon has the room ([`THETA_MAX`](crate::directory::THETA_MAX)).
/// - A computer whose machine stood, and its own clock with it: the first new word says so ([`LeaseClock::stood`]).
///
/// **Example.** The cable of the planet's computer is out for ten seconds, and an answer that says "the planet is yours" waits in the
/// line. It speaks of the tick 1 000. The world's clock of this computer went on for two seconds and stands at 1 047. This clock reads
/// 1 205, so the answer is ten seconds old, and it holds nothing any more.
#[derive(Resource, Clone, Debug, Default, PartialEq, Eq)]
pub struct LeaseClock {
    /// (A moment of this computer's own time, where the universe was then). `None`: fewer than five newer words came.
    now: Option<(TickId, UniverseTick)>,
    /// The newest word. A word that is not newer says nothing.
    newest: UniverseTick,
    /// For each of the last [`CLOCK_WORDS_AHEAD`] newer words, the oldest first: the last moment of this computer's own time at which it had
    /// not come yet, as far as this computer knows.
    came: VecDeque<TickId>,
}

impl LeaseClock {
    /// A clock that knows already that the universe is at `at` in the moment `own` of this computer's own time (a rig with no
    /// orchestrator).
    #[must_use]
    pub fn known(own: TickId, at: UniverseTick) -> LeaseClock {
        LeaseClock {
            now: Some((own, at)),
            ..LeaseClock::default()
        }
    }

    /// The word `word` of the universe's clock came in the tick `clock` of this computer.
    pub fn hears(&mut self, word: UniverseTick, clock: &ClockSample) {
        if word <= self.newest {
            return;
        }
        self.newest = word;
        let own = clock.own_time();
        let is_full = self.came.len() == CLOCK_WORDS_AHEAD;
        let fourth = is_full.then(|| self.came.pop_front()).flatten();
        let not_yet = clock.heard_since().0.saturating_sub(1);
        self.came.push_back(TickId(not_yet));
        let Some(fourth) = fourth else {
            return;
        };
        let most = word.0.saturating_add(own.0.saturating_sub(fourth.0));
        let alone = self.at(own).filter(|alone| *alone >= word);
        let now = alone.map_or(most, |alone| alone.0.min(most));
        self.now = Some((own, UniverseTick(now)));
    }

    /// Where the universe is at this computer's own time `own`. `None`: nobody can say it yet.
    #[must_use]
    pub fn at(&self, own: TickId) -> Option<UniverseTick> {
        let (was, stood) = self.now?;
        let since = own.0.saturating_sub(was.0);
        Some(UniverseTick(stood.0.saturating_add(since)))
    }

    /// ★ FOR HOW LONG THE OWN TIME OF THIS COMPUTER STOOD, as far as the word `word` says (F8-16c, ruling PH83; the step 1 plan's §3.126,
    /// rule C-5 (d); a reader's finding), in its periods. Its own time goes on by the clock of its machine, and that clock stands where
    /// the machine is suspended. Then the universe goes on, and this computer does not know it. A word that is further ahead of this
    /// clock than the orchestrator can go in a new start (`leap`, a window of its reserve) says it: the rest of that way is time that this
    /// computer missed.
    ///
    /// A stand of up to `leap` periods stays unseen. Two new starts of the orchestrator with no word between them look like a stand too,
    /// and that is on the safe side: the realm pauses, asks and goes on.
    ///
    /// **Example.** The machine of the planet's computer is suspended for a minute, and after thirteen seconds another computer runs the
    /// planet. The machine wakes, and its own time says that a twentieth of a second passed. The first new word of the clock is 1 200
    /// ticks ahead, so the computer knows that its lease is old, and it lets the planet go.
    #[must_use]
    pub fn stood(&self, word: UniverseTick, own: TickId, leap: u64) -> u64 {
        let most = self.at(own).map(|at| at.0.saturating_add(leap));
        most.map_or(0, |most| word.0.saturating_sub(most))
    }
}

impl Default for ClockSample {
    /// The first tick of a computer that heard nothing yet: one period passed, and one tick of the universe.
    fn default() -> ClockSample {
        ClockSample {
            local_tick: TickId::default(),
            universe_tick: UniverseTick::default(),
            epoch: EpochId::default(),
            passed: 1,
            elapsed: 1,
            hung: 0,
            synced: false,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn boxes_default_empty() {
        assert_eq!(InboundBox::default().0, Vec::new());
        assert!(OutboundBox::default().0.is_empty());
        assert_eq!(ClockSample::default().local_tick, TickId(0));
    }

    /// ★ G-BEAT 1 (F8-17b, rule (m); ruling PH83; the step 1 plan's §3.128; written before the function): a computer whose ticks cover 1 to 40 periods each, by a
    /// drawn number, for two thousand ticks. Required for beats of 1, 4, 10 and 25 periods and for each of five turns: a beat comes in a tick exactly where one of
    /// the tick's own periods is the beat's, and so for a beat that began to count in the hundredth tick. So none is lost, however slow the computer is, and none
    /// comes twice. A beat of nought never comes.
    ///
    /// **Example.** The planet's computer hangs for two seconds and a half. Its first tick behind that covers fifty periods, and the renewal of its lease goes in it.
    #[test]
    fn g_beat_1_each_beat_of_own_time_comes_in_the_tick_that_covers_it() {
        let mut dice = vd_core::rng::SplitMix64::new(0x17B);
        let mut clock = ClockSample::default();
        let mut since = TickId(u64::MAX);
        let mut came = [0_u32; 2];
        for n in 0..2_000 {
            let before = clock.own_time().0;
            clock.passed = dice.range_u64(1, 41);
            clock.local_tick.0 += 1;
            clock.hung += clock.passed - 1;
            let own = clock.own_time();
            assert_eq!(own.0, before + clock.passed, "the fixture");
            for beat in [1, 4, 10, 25] {
                for turn in [0, 1, 3, 7, 24] {
                    let is_it = |period: u64| (period + turn).is_multiple_of(beat);
                    let plainly = (before + 1..=own.0).any(is_it);
                    assert_eq!(clock.turns(beat, turn), plainly, "tick {n}: {beat}, {turn}");
                    came[usize::from(plainly)] += 1;
                }
                assert_eq!(clock.beats(beat), clock.turns(beat, 0), "tick {n}: {beat}");
                let is_it = |period: u64| (period - since.0).is_multiple_of(beat);
                let mut periods = (before + 1..=own.0).filter(|period| *period > since.0);
                let plainly = periods.any(is_it);
                assert_eq!(clock.beats_since(beat, since), plainly, "tick {n}: {beat}");
            }
            assert!(!clock.beats(0), "a beat of nought never comes");
            if n == 100 {
                since = own;
                assert!(!clock.beats_since(4, since), "none at the moment itself");
            }
        }
        assert!(came.iter().all(|ticks| *ticks > 1_000), "{came:?}");
    }

    /// ★ G-LEASE-READ 1, THE LEASE CLOCK (F8-16c, ruling PH83; the step 1 plan's §3.126, rule C-5 (b); written before its run). Each
    /// story is a row of ticks: this computer's own time, how many of its periods passed, the words of the universe's clock that came,
    /// and where the lease clock says that the universe is. The universe is 900 ticks ahead of the own time. Each story begins in step:
    /// the words of the ticks 1 000 to 1 004 come in the ticks 100 to 104. Required, exact:
    /// - it knows nothing before the fifth word, and from there on it is ahead of the universe by up to five ticks;
    /// - it goes on by this computer's own time, through a hang and a cut, and the words that waited take nothing back;
    /// - a word was said behind the coming of the fourth newer word before it. So a word takes the clock back to the time since then, and
    ///   behind time that the orchestrator lost the fifth word is exact again;
    /// - a word that is ahead of it says that the orchestrator started again ahead, and it takes the clock ahead of the universe;
    /// - an older word, and one that comes twice, say nothing.
    ///
    /// **Example.** The cable is out for a hundred periods, and four words wait in it. Behind the heal they come one by one. The clock
    /// went on all the time, so each of those ticks reads right.
    ///
    /// PREDICTED before the rule of the causes: FAILS in each story: the first word is taken for now.
    #[test]
    fn g_lease_read_1_the_lease_clock_reads_by_cause_and_effect() {
        type Tick<'a> = (u64, u64, &'a [u64], u64);
        let in_step: [Tick<'_>; 5] = [
            (100, 1, &[1_000], 0),
            (101, 1, &[1_001], 0),
            (102, 1, &[1_002], 0),
            (103, 1, &[1_003], 0),
            (104, 1, &[1_004], 1_009),
        ];
        let stories: [(&str, &[Tick<'_>]); 7] = [
            (
                "it stays in step",
                &[(105, 1, &[1_005], 1_010), (106, 1, &[1_006], 1_011)],
            ),
            (
                "this computer hangs for ten periods, and four words wait",
                &[
                    (114, 10, &[1_005, 1_006, 1_007, 1_008], 1_019),
                    (115, 1, &[], 1_020),
                    (116, 1, &[1_016], 1_021),
                ],
            ),
            (
                "a cut of a hundred periods, and behind it one word in each tick, two ticks late",
                &[
                    (205, 1, &[1_005], 1_110),
                    (206, 1, &[1_006], 1_111),
                    (207, 1, &[1_007], 1_112),
                    (208, 1, &[1_008], 1_113),
                    (209, 1, &[1_107], 1_112),
                    (210, 1, &[1_108], 1_113),
                ],
            ),
            (
                "the orchestrator stood for a hundred periods and lost ninety of them",
                &[
                    (204, 1, &[1_014], 1_109),
                    (205, 1, &[1_015], 1_110),
                    (206, 1, &[1_016], 1_111),
                    (207, 1, &[1_017], 1_112),
                    (208, 1, &[1_018], 1_023),
                    (209, 1, &[1_019], 1_024),
                ],
            ),
            (
                "it starts again at once, forty ticks ahead",
                &[(105, 1, &[1_045], 1_050), (106, 1, &[1_046], 1_051)],
            ),
            (
                "it was down for thirty periods before it",
                &[
                    (135, 1, &[1_061], 1_096),
                    (136, 1, &[1_062], 1_097),
                    (137, 1, &[1_063], 1_098),
                    (138, 1, &[1_064], 1_099),
                    (139, 1, &[1_065], 1_070),
                ],
            ),
            (
                "older words behind newer ones, and words that come twice",
                &[
                    (105, 1, &[], 1_010),
                    (106, 1, &[1_006, 1_005], 1_011),
                    (107, 1, &[1_006, 1_007], 1_012),
                    (108, 1, &[1_008, 1_008], 1_013),
                    (109, 1, &[1_009], 1_014),
                ],
            ),
        ];
        let mut wrong = Vec::new();
        for (name, ticks) in stories {
            let mut clock = LeaseClock::default();
            let ticks: Vec<Tick<'_>> = in_step.iter().chain(ticks).copied().collect();
            let reads: Vec<(u64, u64)> = ticks
                .iter()
                .map(|&(own, passed, words, _)| {
                    let sample = ClockSample {
                        local_tick: TickId(own),
                        passed,
                        ..ClockSample::default()
                    };
                    for word in words {
                        clock.hears(UniverseTick(*word), &sample);
                    }
                    (own, clock.at(TickId(own)).unwrap_or_default().0)
                })
                .collect();
            let right: Vec<(u64, u64)> = ticks.iter().map(|&(own, _, _, at)| (own, at)).collect();
            wrong.extend((reads != right).then_some((name, reads, right)));
        }
        assert_eq!(
            wrong,
            [],
            "[G-LEASE-READ 1] each wrong story, what the clock read in each tick, and what is right (0: it knows nothing)"
        );
        let known = LeaseClock::known(TickId(6), UniverseTick(1_000));
        assert_eq!(
            [6, 9].map(|own| known.at(TickId(own))),
            [1_000, 1_003].map(|at| Some(UniverseTick(at))),
            "[G-LEASE-READ 1] a clock that knows, in its moment and three periods later"
        );
    }

    #[test]
    fn staging_cap_default_is_the_one_documented_value() {
        // The cap lives ONLY here (no inline literal at the flush site); a positive,
        // generous ceiling that never trips in healthy operation but bounds the backlog.
        assert_eq!(OutboundStagingCap::default().bytes, 4_194_304);
    }

    #[test]
    fn identity_is_value_comparable() {
        let a = NodeIdentity {
            node_id: NodeId(1),
            kind: NodeKind::StubShard,
        };
        assert_eq!(a, a);
        let b = NodeIdentity {
            node_id: NodeId(2),
            ..a
        };
        assert_ne!(a, b);
    }

    /// The R-6d2b hardening guard: the DEFAULT `push_flow` (Ephemeral) must REJECT a producer-less-reliable
    /// flow — proving a forgotten `Retained` fails loud at the push site (not on manual test authoring), and
    /// covering the `debug_assert` panic arm. `#[cfg(debug_assertions)]` because the guard is debug-only.
    #[cfg(debug_assertions)]
    #[test]
    #[should_panic(expected = "producer-less-reliable flow pushed Ephemeral")]
    fn push_flow_default_rejects_a_producer_less_reliable_flow() {
        use vd_wire::intershard::{GhostFlow, InterShardFlow};
        let mut ob = OutboundBox::default();
        // Ghost::Despawn is FlowDurabilityClass::ProducerLessReliable — pushing it via the Ephemeral default
        // (instead of `push_flow_durable(.., Retained)`) is the D-6 #1 silent-loss the guard forbids.
        ob.push_flow(
            NodeId(2),
            MsgClass::GhostReliable,
            &InterShardFlow::Ghost(GhostFlow::Despawn {
                entity: vd_core::EntityId::pack(vd_core::entity_kind::EntityKind::Ship, 1, 7, 1),
                source_fence: vd_core::Fence(1),
            }),
        );
    }

    /// interplay-01 (holistic audit): the SYMMETRIC send-seam guard — a SIDE-EFFECTING flow pushed on an
    /// UNRELIABLE carrier must fail loud (else a datagram loss silently drops an authority-gating message),
    /// covering the second `debug_assert` panic arm. Debug-only, like its durability sibling above.
    #[cfg(debug_assertions)]
    #[test]
    #[should_panic(expected = "side-effecting flow pushed on an Unreliable carrier")]
    fn push_flow_rejects_a_side_effecting_flow_on_an_unreliable_carrier() {
        use vd_wire::intershard::InterShardFlow;
        use vd_wire::seams::directory::{DirectoryKey, DirectoryOp};
        let mut ob = OutboundBox::default();
        // A `LeaseRevoke` is SideEffecting + ReDriven (so the durability guard above does NOT fire); routing it on
        // `MsgClass::Snapshot` (Unreliable) is exactly the silent-authority-drop this guard forbids.
        ob.push_flow(
            NodeId(2),
            MsgClass::Snapshot,
            &InterShardFlow::Directory(DirectoryOp::LeaseRevoke {
                key: DirectoryKey::Entity(vd_core::EntityId::pack(
                    vd_core::entity_kind::EntityKind::Player,
                    1,
                    2,
                    3,
                )),
                fence: vd_core::Fence(1),
            }),
        );
    }

    /// interplay-01, the FireAndForget side: a ghost flow (re-derivable, loss-tolerant) is NOT subject to the
    /// carrier-reliability guard — it stages cleanly on any carrier. Covers the guard's `matches!`-false branch
    /// (pushed Retained so the durability sibling above also holds, isolating THIS guard's arm).
    #[test]
    fn forget_peer_drops_what_is_staged_now_and_keeps_what_comes_after() {
        let mut outbox = OutboundBox::default();
        let gone = NodeId(100);
        let live = NodeId(7);
        let stage = |b: &mut OutboundBox, to: NodeId, byte: u8| {
            b.0.push((
                to,
                MsgClass::Control,
                vec![byte].into(),
                crate::io::Durability::Ephemeral,
            ));
        };
        stage(&mut outbox, gone, 1);
        stage(&mut outbox, live, 2);
        stage(&mut outbox, gone, 3);
        outbox.forget_peer(gone);
        // The dead process's two frames are gone; the live peer's stays; the count says two.
        assert_eq!(outbox.1, 2);
        assert_eq!(outbox.0.len(), 1);
        assert_eq!(outbox.0[0].0, live);
        // The relogin's `Welcome`, staged AFTER the forget in the same tick, is kept.
        stage(&mut outbox, gone, 4);
        assert_eq!(outbox.0.len(), 2);
        assert_eq!(outbox.0[1].0, gone);
        assert_eq!(outbox.1, 2, "a later frame is never counted as forgotten");
    }

    /// ★ G-BEHIND-THE-TICK (F8-15e part (h), a review's finding; ruling PH83; the step 1 plan's §3.123): a word that goes
    /// behind the tick's other words takes its place when the tick has said them, in its own order. A peer that is
    /// forgotten loses those too, and they are counted.
    ///
    /// Example: two players arrive in the galaxy in one tick. The gateway hears what is in their range first, then of the
    /// first player, then of the second one.
    #[test]
    fn g_behind_the_tick_a_word_waits_for_the_other_words_of_its_tick() {
        let (gateway, other) = (NodeId(100), NodeId(101));
        let word = |n: u8| crate::io::bytes(vec![n]);
        let said = |b: &OutboundBox| -> Vec<(NodeId, u8)> {
            b.0.iter()
                .map(|(to, _, bytes, _)| (*to, bytes[0]))
                .collect()
        };
        let mut outbox = OutboundBox::default();
        outbox.push_behind(gateway, MsgClass::Control, word(1));
        outbox.push_behind(gateway, MsgClass::Control, word(2));
        outbox.push_behind(other, MsgClass::Control, word(3));
        let durability = crate::io::Durability::Ephemeral;
        outbox
            .0
            .push((gateway, MsgClass::Control, word(4), durability));
        assert_eq!(said(&outbox), [(gateway, 4)]);
        outbox.forget_peer(other);
        assert_eq!(outbox.1, 1, "the word of the other gateway is forgotten");
        outbox.close_the_tick();
        assert_eq!(said(&outbox), [(gateway, 4), (gateway, 1), (gateway, 2)]);
        outbox.close_the_tick();
        assert_eq!(said(&outbox).len(), 3, "a word is said once");
    }

    /// ★ G-BULK-ROOM (F8-15a, ruling PH83; the step 1 plan's §3.118 item 4): what waits for a peer is what the
    /// transport holds and what is staged, each small frame counted as 1 KiB, and each peer by itself.
    ///
    /// Example: 100 000 bytes of the ground and one short part of 100 bytes go out for the player 9 001. The line takes
    /// 40 000 of them until the next tick, and then all of them.
    #[test]
    fn g_bulk_room_is_what_neither_the_transport_nor_the_box_holds() {
        let (player, other) = (NodeId(9_001), NodeId(9_002));
        let tile = |len: usize| crate::io::bytes(vec![7; len]);
        let mut outbox = OutboundBox::default();
        let waits = |b: &OutboundBox| [player, other].map(|to| BULK_AHEAD_BYTES - b.bulk_room(to));
        assert_eq!(waits(&outbox), [0, 0]);
        outbox.push_bulk(player, tile(100_000));
        outbox.push_bulk(player, tile(100));
        assert_eq!(waits(&outbox), [101_024, 0]);
        // The flush: both went out, and the line did not carry 60 100 bytes of them yet.
        let staged = std::mem::take(&mut outbox.0);
        outbox.count_bulk(&|_| 60_100);
        assert_eq!(waits(&outbox), [60_100, 0]);
        // The next flush: the lane takes nothing, so the two frames stay staged. A frame that came past the door counts
        // too, and a frame of another class does not.
        outbox.0 = staged;
        outbox.0.push((
            other,
            MsgClass::Bulk,
            tile(2_000),
            crate::io::Durability::Ephemeral,
        ));
        outbox.0.push((
            other,
            MsgClass::Control,
            tile(5_000),
            crate::io::Durability::Ephemeral,
        ));
        outbox.count_bulk(&|to| usize::from(to == player) * 60_100);
        assert_eq!(waits(&outbox), [161_124, 2_000]);
        // All of it arrived: no peer has a row.
        outbox.0.clear();
        outbox.count_bulk(&|_| 0);
        assert_eq!((waits(&outbox), outbox.2.len()), ([0, 0], 0));
        // Past the number there is no room, and no less than none.
        outbox.push_bulk(player, tile(BULK_AHEAD_BYTES + 1));
        assert_eq!(outbox.bulk_room(player), 0);
        // So few frames of tiles wait for one peer, also where each is a few bytes long.
        assert_eq!(BULK_AHEAD_BYTES / bulk_weight(1), 2_560);
    }

    /// ★ G-BEHIND (F8-15e, ruling PH83; the step 1 plan's §3.123 item 4 (e); written before its run): A CLIENT IS BEHIND
    /// while 64 KiB or more of its words wait, in the transport or in the box. Only a client that was told a whole
    /// picture is asked about, a tile of the ground is no word, and a client that has caught up is asked about no more.
    ///
    /// Example: a hundred ships stand round a player, so the whole picture has 100 000 bytes. After the first tick all
    /// of it waits for the line, after the second one 60 000 bytes: the player is behind for one tick.
    ///
    /// PREDICTED on the text before: FAILS at the first flush (nobody was ever behind).
    #[test]
    fn g_behind_a_client_is_behind_while_its_words_wait() {
        let (player, other) = (NodeId(9_001), NodeId(9_002));
        let bytes = |len: usize| crate::io::bytes(vec![7; len]);
        let mut outbox = OutboundBox::default();
        // The flush of one tick, in which the transport holds `line` bytes of the words of each client that it is asked
        // about: which clients those are, and who is behind.
        let flush = |outbox: &mut OutboundBox, line: usize| {
            let asked = std::cell::RefCell::new(Vec::new());
            outbox.count_words(&|to| {
                asked.borrow_mut().push(to);
                line
            });
            let behind = [player, other].map(|to| outbox.is_behind(to));
            (asked.into_inner(), behind)
        };
        outbox.push_picture(player, bytes(100_000));
        let (to, class, picture, _) = outbox.0.pop().expect("the picture is staged");
        assert_eq!(
            (to, class, picture.len()),
            (player, MsgClass::Control, 100_000)
        );
        let all = flush(&mut outbox, 100_000);
        assert_eq!(all, (vec![player], [true, false]));
        let less = flush(&mut outbox, 60_000);
        assert_eq!(less, (vec![player], [false, false]));
        assert_eq!(flush(&mut outbox, 100_000), (vec![], [false, false]));
        // The lane takes nothing more: what stays staged counts too, but for the tiles and for another client's words.
        outbox.push_picture(player, bytes(5_000));
        outbox.push_bulk(player, bytes(500_000));
        let durability = crate::io::Durability::Ephemeral;
        let word = (other, MsgClass::Control, bytes(500_000), durability);
        outbox.0.push(word);
        let short = flush(&mut outbox, WORDS_AHEAD_BYTES - 5_001);
        assert_eq!(short, (vec![player], [false, false]));
        outbox.push_picture(player, bytes(1));
        let full = flush(&mut outbox, WORDS_AHEAD_BYTES - 5_001);
        assert_eq!(full, (vec![player], [true, false]));
    }

    /// ★ G-CLOCK-WAITS 1, THE OUTBOX (F8-16c, ruling PH83; the step 1 plan's §3.126, rule C-5 (a); written before its run): THE CLOCK'S
    /// NEXT WORD GOES TO A PEER ONLY WHERE FEWER THAN FOUR OF THEM WAIT. The first part is a row of ticks: how many bytes of the clock's
    /// class the transport holds for each of three peers at the flush, for whom it takes nothing, and who is told the word of the tick.
    /// Required, exact:
    /// - all three are told in the order in which they are given; a peer for which 256 bytes wait, four of the smallest frames, is not
    ///   told, and one for which 255 wait is; who caught up is told again;
    /// - the words that stay in the box count too: with four of them a peer is not told the next one;
    /// - another word of the class counts and is never held back, and one of another class does not count;
    /// - the flush asks about the peers of this tick, and not about one that left.
    ///
    /// **Example.** The cable toward the planet's computer is out for ten seconds. Four words of the clock wait for it. Before, two hundred
    /// did, and behind the heal they came one behind the other.
    ///
    /// PREDICTED before the rule: FAILS at the second tick: each peer is told each word.
    #[test]
    fn g_clock_waits_1_a_peer_for_which_four_words_wait_is_not_told_the_next_one() {
        let [slow, one, two] = [NodeId(9), NodeId(3), NodeId(5)];
        let peers = [slow, one, two];
        let mut outbox = OutboundBox::default();
        let mut tick = |held: [usize; 3], stays: Option<NodeId>| {
            let before = outbox.0.len();
            outbox.push_clock(&mut peers.iter().copied(), &clock_message());
            let told: Vec<u64> = outbox.0[before..].iter().map(|(to, ..)| to.0).collect();
            outbox.0.retain(|(to, ..)| Some(*to) == stays);
            let held: BTreeMap<NodeId, usize> = peers.into_iter().zip(held).collect();
            outbox.count_clock(&|peer| held[&peer]);
            told
        };
        let told = [
            tick([0, 255, 256], None),
            tick([0, 255, 256], None),
            tick([0, 0, 255], None),
            tick([0, 0, 0], Some(slow)),
            tick([0, 0, 0], Some(slow)),
            tick([0, 0, 0], Some(slow)),
            tick([0, 0, 0], Some(slow)),
            tick([0, 0, 0], Some(slow)),
            tick([0, 0, 0], None),
            tick([0, 0, 0], None),
        ];
        let (all, less) = (vec![9, 3, 5], vec![3, 5]);
        let right = [
            all.clone(),
            vec![9, 3],
            vec![9, 3],
            all.clone(),
            all.clone(),
            all.clone(),
            all.clone(),
            less.clone(),
            less,
            all,
        ];
        assert_eq!(
            told, right,
            "[G-CLOCK-WAITS 1] who is told the word of each tick"
        );
        // Beside the clock's word another word of the class stays in the box, and a long one of another class.
        let behind = |long: usize| {
            let mut outbox = OutboundBox::default();
            outbox.push_clock(&mut [one].into_iter(), &clock_message());
            for (class, long) in [(MsgClass::Membership, long), (MsgClass::Saga, 9_000)] {
                let word = crate::io::bytes(vec![7; long]);
                outbox
                    .0
                    .push((one, class, word, crate::io::Durability::Ephemeral));
            }
            outbox.count_clock(&|_| 0);
            let staged = outbox.0.len();
            outbox.push_clock(&mut [one].into_iter(), &clock_message());
            (staged, outbox.0.len() - staged)
        };
        let word = encoded(
            MsgClass::Membership,
            &clock_message(),
            crate::io::Durability::Ephemeral,
        );
        let room = 2 * crate::io::WAITING_FRAME_BYTES - word.len();
        assert_eq!(
            [room - 1, room].map(behind),
            [(3, 1), (3, 0)],
            "[G-CLOCK-WAITS 1] (frames in the box, words of the clock in the next tick) with a byte less than four frames, and with four"
        );
        let mut outbox = OutboundBox::default();
        let mut asked_about = |peers: &[NodeId]| {
            outbox.push_clock(&mut peers.iter().copied(), &clock_message());
            outbox.0.clear();
            let asked = std::cell::RefCell::new(Vec::new());
            outbox.count_clock(&|peer| {
                asked.borrow_mut().push(peer);
                9_000
            });
            asked.into_inner()
        };
        assert_eq!(
            [
                asked_about(&[one, two]),
                asked_about(&[two]),
                asked_about(&[])
            ],
            [vec![one, two], vec![two], vec![]],
            "[G-CLOCK-WAITS 1] whom each flush asks about"
        );
    }

    /// The clock's message of one tick.
    fn clock_message() -> vd_wire::intershard::InterShardFlow {
        use vd_wire::seams::directory::DirectoryOp;
        vd_wire::intershard::InterShardFlow::Directory(DirectoryOp::ClockSync {
            universe_tick: UniverseTick(41),
            epoch: EpochId(7),
        })
    }

    /// ★ F8-14c (ruling PH83; the step 1 plan's §3.117 item 3 (e)): one push to three peers gives each of them what the
    /// push to one peer gives, in one buffer, and a push to nobody gives nothing.
    #[test]
    fn push_flow_to_gives_each_peer_the_one_encoding() {
        let (flow, class) = (clock_message(), MsgClass::Membership);
        let durability = crate::io::Durability::Ephemeral;
        let peers = [NodeId(2), NodeId(3), NodeId(9)];
        let (mut once, mut each) = (OutboundBox::default(), OutboundBox::default());
        once.push_flow_to(&mut peers.into_iter(), class, &flow, durability);
        once.push_flow_to(&mut std::iter::empty(), class, &flow, durability);
        for to in peers {
            each.push_flow_durable(to, class, &flow, durability);
        }
        let one = once.0[0].2.as_ptr();
        let shared = once.0.iter().filter(|sent| sent.2.as_ptr() == one).count();
        assert_eq!(
            (&once.0, shared),
            (&each.0, 3),
            "(the sends, the shared buffer)"
        );
    }

    /// ★ F8-14c: the push to many peers stands under the same two checks as the push to one ([`encoded`]).
    #[cfg(debug_assertions)]
    #[test]
    #[should_panic(expected = "producer-less-reliable flow pushed Ephemeral")]
    fn push_flow_to_rejects_a_producer_less_reliable_flow() {
        use vd_wire::intershard::{GhostFlow, InterShardFlow};
        let mut ob = OutboundBox::default();
        ob.push_flow_to(
            &mut std::iter::once(NodeId(2)),
            MsgClass::GhostReliable,
            &InterShardFlow::Ghost(GhostFlow::Despawn {
                entity: vd_core::EntityId::pack(vd_core::entity_kind::EntityKind::Ship, 1, 7, 1),
                source_fence: vd_core::Fence(1),
            }),
            crate::io::Durability::Ephemeral,
        );
    }

    /// ★ G-CLOCK-ONCE, the cost (F8-14c; the step 1 plan's §3.117 item 6): a timing reading. The clock's message to 10 000
    /// peers, encoded once and encoded for each peer.
    /// `cargo test --release -p vd-sim --lib g_clock_once_cost -- --ignored --nocapture --test-threads=1`
    #[test]
    #[ignore = "a timing reading: run in a release build on the owner's word"]
    #[allow(clippy::disallowed_methods)] // a wall-time reading of the test
    fn g_clock_once_cost_of_a_tick_with_ten_thousand_peers() {
        const PEERS: u64 = 10_000;
        let (flow, class) = (clock_message(), MsgClass::Membership);
        let durability = crate::io::Durability::Ephemeral;
        let mut outbox = OutboundBox::default();
        let mut least = |push: &mut dyn FnMut(&mut OutboundBox)| {
            let mut ms = f64::MAX;
            for _ in 0..200 {
                outbox.0.clear();
                let start = std::time::Instant::now();
                push(&mut outbox);
                ms = ms.min(start.elapsed().as_secs_f64() * 1_000.0);
                assert_eq!(outbox.0.len() as u64, PEERS, "(one message a peer)");
            }
            ms
        };
        let once = least(&mut |outbox| {
            outbox.push_flow_to(&mut (0..PEERS).map(NodeId), class, &flow, durability);
        });
        let each = least(&mut |outbox| {
            for to in 0..PEERS {
                outbox.push_flow_durable(NodeId(to), class, &flow, durability);
            }
        });
        println!(
            "  reading [G-CLOCK-ONCE] {PEERS} peers: {once:.3} ms once, {each:.3} ms for each"
        );
    }

    #[test]
    fn push_flow_stages_a_fire_and_forget_flow_unguarded() {
        use vd_wire::intershard::{GhostFlow, InterShardFlow};
        let mut ob = OutboundBox::default();
        ob.push_flow_durable(
            NodeId(2),
            MsgClass::GhostReliable,
            &InterShardFlow::Ghost(GhostFlow::Despawn {
                entity: vd_core::EntityId::pack(vd_core::entity_kind::EntityKind::Ship, 1, 7, 1),
                source_fence: vd_core::Fence(1),
            }),
            crate::io::Durability::Retained,
        );
        assert_eq!(
            ob.0.len(),
            1,
            "a FireAndForget flow stages regardless of carrier reliability"
        );
    }
}
