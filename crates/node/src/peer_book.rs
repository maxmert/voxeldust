//! ★ THE PEER BOOK (D-RLM-6 mechanism C, built 2026-09-03; F8-15b, ruling PH83; the step 1 plan's §3.119 item 3): what
//! a node does about a computer that it cannot reach. The node runtime owns it, below the schedule: the game never sees
//! an address.
//!
//! One question is open about each computer that this node lost. It opens when a frame has no address, when the
//! transport says that the computer cannot be reached, and when a link with it ended. While it is open, the node asks
//! the orchestrator, less and less often. It closes when a link stands again, when nobody waits any more for a computer
//! that the transport does not know, or when the orchestrator says that the computer ended. That word is certain,
//! because it comes from the launcher that started the computer, and then this node forgets the computer. Silence is
//! never that word.
//!
//! The orchestrator follows no clock, so it asks nobody: its own launcher answers it.
//!
//! **Example.** The last player leaves a ship, and the ship's computer ends. The gateway's link with it ends too, so
//! the gateway asks the orchestrator and hears that the computer ended. It drops the ship's address, the messages that
//! wait for the ship, and their rows on the disk. Before, it dialed the ship's old address each five seconds for ever.

use std::collections::{BTreeMap, BTreeSet};

use bevy_ecs::prelude::{Resource, World};
use vd_core::{NodeId, TickId};
use vd_sim::io::{Inbound, MsgClass, PeerLink, Transport, bytes};
use vd_sim::runtime::{ClockSample, EndedPeers};
use vd_wire::intershard::{InterShardFlow, PeerLocate, PeerLocated};

use crate::follower::FollowerState;

/// The longest wait between two asks about one computer, and how long a node remembers that a computer ended: 51
/// seconds at 20 Hz. The wait doubles from one tick on, so it is a power of two. It is longer than the rows of a
/// hand-over live (256 ticks at the default deadlines), so a late message of a hand-over with an ended computer asks
/// nobody.
pub const PEER_ANSWER_TICKS: u64 = 1 << 10;

/// What a node notes about a computer that it lost, up to the tick at which the note is due.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Note {
    /// The question is open. The next ask goes out when the note is due, and the one after it `wait` ticks later.
    Asks { wait: u64 },
    /// The computer ended. A message for it goes nowhere until the note is due, and then the note goes too: a memory
    /// for ever would grow with the years.
    Ended,
}

/// The questions of one node about the computers that it lost, and the ends that it heard.
#[derive(Resource, Debug, Default)]
pub struct PeerBook {
    /// The one note about each lost computer, and when it is due.
    notes: BTreeMap<NodeId, (TickId, Note)>,
    /// The notes in the order in which they are due, so a tick visits the due ones alone.
    order: BTreeSet<(TickId, NodeId)>,
    /// The ends that the transport did not hear yet: it hears them at the end of the tick.
    ended: BTreeSet<NodeId>,
    /// The questions that this node sent.
    pub locates_sent: u64,
    /// The addresses that it heard and gave to its transport.
    pub located: u64,
    /// The ends that it heard.
    pub ends_heard: u64,
}

impl PeerBook {
    /// How many questions are open, and how many ends this node remembers.
    #[must_use]
    pub fn lengths(&self) -> [usize; 2] {
        let ends = self.notes.values().filter(|(_, note)| *note == Note::Ended);
        let ends = ends.count();
        [self.notes.len() - ends, ends]
    }

    /// The process of `node` ended for good, by the word of the launcher that started it.
    pub(crate) fn end(&mut self, node: NodeId, now: TickId) {
        self.ends_heard += 1;
        let _ = self.ended.insert(node);
        self.note(node, after(now, PEER_ANSWER_TICKS), Note::Ended);
        tracing::info!(
            peer = node.0,
            "A COMPUTER ENDED: this node forgets its address and what waits for it"
        );
    }

    /// The orchestrator's own questions: `ended` is the word of its launcher about a computer.
    pub(crate) fn ask_the_launcher(&mut self, now: TickId, ended: &dyn Fn(NodeId) -> bool) {
        for (node, note) in self.due(now) {
            if (note != Note::Ended) & ended(node) {
                self.end(node, now);
            }
        }
    }

    /// This node lost `node`. A question opens, due at once, where none is open; whether it did. Where the end of the
    /// computer is remembered, the transport forgets it once more, because a late notice shows that it held something
    /// of it.
    fn lost(&mut self, node: NodeId, now: TickId) -> bool {
        match self.notes.get(&node) {
            None => {
                self.note(node, now, Note::Asks { wait: 1 });
                true
            }
            Some((_, Note::Asks { .. })) => false,
            Some((_, Note::Ended)) => {
                let _ = self.ended.insert(node);
                false
            }
        }
    }

    /// The orchestrator names the address of `node`. Whether a question about it is open: only then somebody waits for
    /// the address. The question stays open until a link stands, because the address can be an old one, and its next
    /// ask waits its whole wait from now on.
    fn runs(&mut self, node: NodeId, now: TickId) -> bool {
        let Some((_, Note::Asks { wait })) = self.notes.get(&node).copied() else {
            return false;
        };
        self.located += 1;
        self.note(node, after(now, wait), Note::Asks { wait });
        true
    }

    /// One ask about `node` went out, `wait` ticks before the next one.
    fn asked(&mut self, node: NodeId, now: TickId, wait: u64) {
        let next = (2 * wait).min(PEER_ANSWER_TICKS);
        self.note(node, after(now, wait), Note::Asks { wait: next });
    }

    /// The end of `node` is remembered.
    pub(crate) fn has_ended(&self, node: NodeId) -> bool {
        matches!(self.notes.get(&node), Some((_, Note::Ended)))
    }

    /// The ends that the transport did not hear yet, each one once.
    pub(crate) fn take_ended(&mut self) -> BTreeSet<NodeId> {
        std::mem::take(&mut self.ended)
    }

    /// The notes that are due at `now`, the oldest first.
    fn due(&self, now: TickId) -> Vec<(NodeId, Note)> {
        let due = self.order.range(..(after(now, 1), NodeId(0)));
        due.map(|(_, node)| (*node, self.notes[node].1)).collect()
    }

    /// The one note about `node`, in place of an older one.
    fn note(&mut self, node: NodeId, due: TickId, note: Note) {
        self.close(node);
        let _ = self.order.insert((due, node));
        let _ = self.notes.insert(node, (due, note));
    }

    /// Nothing is noted about `node` any more.
    fn close(&mut self, node: NodeId) {
        if let Some((due, _)) = self.notes.remove(&node) {
            let _ = self.order.remove(&(due, node));
        }
    }
}

/// `ticks` after `now`.
fn after(now: TickId, ticks: u64) -> TickId {
    TickId(now.0.saturating_add(ticks))
}

/// The node that this one asks: the one that drives its clock. `None` at the orchestrator.
fn the_orchestrator(world: &World) -> Option<NodeId> {
    let follower = world.get_resource::<FollowerState>()?;
    follower.orchestrator
}

/// The start of a tick, before the game reads `inbound`. Each computer that the transport lost opens a question. The
/// orchestrator's answers are taken out of `inbound`: an address goes to the transport, and an end goes to the game as
/// [`EndedPeers`]. The notices about lost computers stay for the game.
pub(crate) fn hear(transport: &mut dyn Transport, world: &mut World, inbound: &mut Vec<Inbound>) {
    let now = world.resource::<ClockSample>().local_tick;
    let orchestrator = the_orchestrator(world);
    let mut book = world.resource_mut::<PeerBook>();
    inbound.retain(|message| {
        if let Inbound::NodeUnreachable { to, .. } = message {
            let _ = book.lost(*to, now);
        }
        let Some(answer) = answer_of(message, orchestrator) else {
            return true;
        };
        match answer.address() {
            Some((ip, port)) => {
                if book.runs(answer.node, now) {
                    transport.book_peer(answer.node, ip, port);
                }
            }
            None => book.end(answer.node, now),
        }
        false
    });
    for node in transport.take_lost_links() {
        let _ = book.lost(node, now);
    }
    let ended = book.ended.iter().copied().collect();
    world.resource_mut::<EndedPeers>().0 = ended;
}

/// The answer that `message` holds. Only the word of the node that this one asks counts: every other computer, a
/// player's too, can send the same bytes, and such a message goes to the game as each other one.
fn answer_of(message: &Inbound, orchestrator: Option<NodeId>) -> Option<PeerLocated> {
    let Inbound::Wire { from, class, bytes } = message else {
        return None;
    };
    if (*class != MsgClass::Membership) | (Some(*from) != orchestrator) {
        return None;
    }
    match postcard::from_bytes(bytes) {
        Ok(InterShardFlow::PeerLocated(answer)) => Some(answer),
        _ => None,
    }
}

/// The end of a tick, after its messages went. Each due question goes to the orchestrator, or closes. `waits` are the
/// computers for which a message waits, because the transport has no address of them.
pub(crate) fn ask(transport: &mut dyn Transport, world: &mut World, waits: &BTreeSet<NodeId>) {
    let clock = *world.resource::<ClockSample>();
    let (now, at) = (clock.local_tick, clock.universe_tick);
    let orchestrator = the_orchestrator(world);
    let mut book = world.resource_mut::<PeerBook>();
    for &node in waits {
        if book.lost(node, now) {
            tracing::warn!(
                peer = node.0,
                "no address for a computer: its messages wait while the orchestrator is asked"
            );
        }
    }
    for (node, note) in book.due(now) {
        let Note::Asks { wait } = note else {
            book.close(node); // the memory of an end goes
            continue;
        };
        let missed = waits.contains(&node) | (transport.peer_link(node) == PeerLink::Down);
        if !missed | (Some(node) == orchestrator) {
            book.close(node);
            continue;
        }
        if let Some(orchestrator) = orchestrator {
            let ask = InterShardFlow::PeerLocate(PeerLocate { node, at });
            let ask = postcard::to_allocvec(&ask).expect("closed wire enums serialize infallibly");
            // Where the lane refuses this one, the next ask covers it.
            let _ = transport.send(orchestrator, MsgClass::Membership, bytes(ask));
            book.locates_sent += 1;
        }
        book.asked(node, now, wait);
    }
}

#[cfg(test)]
mod tests {
    //! ★ THE GATE G-ASK-LOST (F8-15b, ruling PH83; the step 1 plan's §3.119 item 4): a star system's shard over a
    //! transport that says what the test tells it, and that keeps what the runtime told it.

    use std::cell::RefCell;
    use std::collections::BTreeMap;
    use std::rc::Rc;

    use vd_core::{EpochId, MsgId, NodeId, UniverseTick};
    use vd_sim::capability::{NodeKind, profiles};
    use vd_sim::io::{Bytes, Durability, Inbound, MsgClass, PeerLink, SendError, Transport};
    use vd_sim::runtime::{ClockSample, EndedPeers, OutboundBox};
    use vd_wire::intershard::{InterShardFlow, PeerLocate, PeerLocated};
    use vd_wire::seams::directory::DirectoryOp;

    use super::PeerBook;
    use crate::app::{NodeConfig, ShardNode, build_app};
    use crate::follower::FollowerState;

    const SHARD: NodeId = NodeId(40);
    const ORCH: NodeId = NodeId(1);
    /// The computers of a planet and of a ship, which the launcher started.
    const PLANET: NodeId = NodeId(1_007);
    const SHIP: NodeId = NodeId(1_008);
    /// What an answer names where the computer runs.
    const DOOR: ([u8; 16], u16) = (
        [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0xff, 0xff, 127, 0, 0, 1],
        7_562,
    );

    /// What the transport of a test holds, and what the runtime told it.
    #[derive(Default)]
    struct Links {
        /// Where a computer listens, as the runtime booked it. A frame for any other one has no address.
        book: BTreeMap<NodeId, ([u8; 16], u16)>,
        /// How the transport stands to a computer; [`PeerLink::Unknown`] where a test says nothing.
        stands: BTreeMap<NodeId, PeerLink>,
        /// What it says at the next drain.
        lost: Vec<NodeId>,
        inbound: Vec<Inbound>,
        /// Each frame that it took since the last look.
        sent: Vec<(NodeId, Bytes)>,
        /// Each computer that it was told to forget since the last look.
        forgot: Vec<NodeId>,
    }

    /// The transport of a test. Cheap to clone: each clone is the same one.
    #[derive(Clone, Default)]
    struct Wires(Rc<RefCell<Links>>);

    impl Transport for Wires {
        fn send_durable(
            &mut self,
            to: NodeId,
            _class: MsgClass,
            bytes: Bytes,
            _durability: Durability,
        ) -> Result<MsgId, SendError> {
            let mut links = self.0.borrow_mut();
            if !links.book.contains_key(&to) {
                return Err(SendError::UnknownPeer(bytes));
            }
            links.sent.push((to, bytes));
            Ok(MsgId(0))
        }
        fn drain_inbound(&mut self) -> Vec<Inbound> {
            std::mem::take(&mut self.0.borrow_mut().inbound)
        }
        fn local_id(&self) -> NodeId {
            SHARD
        }
        fn book_peer(&mut self, node: NodeId, ip: [u8; 16], port: u16) {
            let _ = self.0.borrow_mut().book.insert(node, (ip, port));
        }
        fn peer_link(&self, node: NodeId) -> PeerLink {
            let links = self.0.borrow();
            let stands = links.stands.get(&node).copied();
            stands.unwrap_or(PeerLink::Unknown)
        }
        fn take_lost_links(&mut self) -> Vec<NodeId> {
            std::mem::take(&mut self.0.borrow_mut().lost)
        }
        fn forget_peer(&mut self, node: NodeId) {
            let mut links = self.0.borrow_mut();
            let _ = links.book.remove(&node);
            let _ = links.stands.remove(&node);
            links.forgot.push(node);
        }
    }

    /// What one tick of the shard did.
    #[derive(Debug, Default, PartialEq, Eq)]
    struct Did {
        /// The computers about which it asked the orchestrator.
        asked: Vec<NodeId>,
        /// The computers that its transport was told to forget.
        forgot: Vec<NodeId>,
        /// The computers whose end its game heard.
        ended: Vec<NodeId>,
        /// How many messages its game read, how many of its own went to another computer, how many of them wait, and
        /// how many were dropped because they are for nobody.
        read: usize,
        went: usize,
        waits: usize,
        dropped: usize,
    }

    /// A star system's shard over [`Wires`]. Its boot named the orchestrator to it.
    struct Shard {
        node: ShardNode<Wires>,
        wires: Wires,
    }

    impl Shard {
        fn new() -> Shard {
            let wires = Wires::default();
            let _ = wires.0.borrow_mut().book.insert(ORCH, DOOR);
            let kind = NodeKind::Shard(profiles::system().expect("a lawful profile"));
            let cfg = NodeConfig {
                node_id: SHARD,
                kind,
            };
            let mut node = build_app(cfg, wires.clone());
            assert_eq!(node.node_id(), SHARD, "(the transport is this shard's)");
            node.world_mut().insert_resource(FollowerState {
                orchestrator: Some(ORCH),
                ..FollowerState::default()
            });
            Shard { node, wires }
        }

        /// From now on the transport stands to `node` as `link` says.
        fn stands(&self, node: NodeId, link: PeerLink) {
            let _ = self.wires.0.borrow_mut().stands.insert(node, link);
        }

        /// The link with `node` ended.
        fn lost(&self, node: NodeId) {
            self.wires.0.borrow_mut().lost.push(node);
        }

        /// The transport says that `node` cannot be reached.
        fn unreachable(&self, node: NodeId) {
            let notice = Inbound::NodeUnreachable {
                to: node,
                class: MsgClass::Saga,
                undelivered: MsgId(0),
            };
            self.wires.0.borrow_mut().inbound.push(notice);
        }

        /// The orchestrator's answer comes.
        fn answer(&self, answer: PeerLocated) {
            self.answer_of(ORCH, answer);
        }

        /// `from` says the same as an answer.
        fn answer_of(&self, from: NodeId, answer: PeerLocated) {
            let flow = InterShardFlow::PeerLocated(answer);
            let bytes = postcard::to_allocvec(&flow).expect("encode").into();
            self.hears(from, MsgClass::Membership, bytes);
        }

        /// A message of `from` comes.
        fn hears(&self, from: NodeId, class: MsgClass, bytes: Bytes) {
            let message = Inbound::Wire { from, class, bytes };
            self.wires.0.borrow_mut().inbound.push(message);
        }

        /// The game has a message for `to`.
        fn say(&mut self, to: NodeId) {
            let frame = (to, MsgClass::Control, vec![7].into(), Durability::Ephemeral);
            self.outbox().0.push(frame);
        }

        fn outbox(&mut self) -> &mut OutboundBox {
            let world = self.node.world_mut();
            world.resource_mut::<OutboundBox>().into_inner()
        }

        fn book(&mut self) -> &PeerBook {
            self.node.world_mut().resource::<PeerBook>()
        }

        fn tick(&mut self) -> Did {
            let report = self.node.step_tick();
            let ended = self.node.world_mut().resource::<EndedPeers>().0.clone();
            let mut links = self.wires.0.borrow_mut();
            let (forgot, sent) = (
                std::mem::take(&mut links.forgot),
                std::mem::take(&mut links.sent),
            );
            let about = |(to, bytes): &(NodeId, Bytes)| match postcard::from_bytes(bytes) {
                Ok(InterShardFlow::PeerLocate(ask)) if *to == ORCH => Some(ask.node),
                _ => None,
            };
            let asked: Vec<NodeId> = sent.iter().filter_map(about).collect();
            Did {
                went: sent.len() - asked.len(),
                asked,
                forgot,
                ended,
                read: report.drained,
                waits: report.backpressured,
                dropped: report.forgotten,
            }
        }
    }

    /// The ticks of the asks about a computer that stays away, from the first one on: the wait doubles up to 1 024
    /// ticks.
    const ASKS: [u64; 14] = [
        0, 1, 3, 7, 15, 31, 63, 127, 255, 511, 1_023, 2_047, 3_071, 4_095,
    ];

    /// The mesh says again and again that the planet's computer cannot be reached, and that the link with the ship's
    /// one ended. It says both of the orchestrator too. Required: one question for each of the two computers, at the
    /// ticks of [`ASKS`], however often the mesh says it; none about the orchestrator. PREDICTED on the code before: no
    /// ask at all.
    ///
    /// **Example.** The cable of the planet's computer is out for an hour. The star system asks 80 times about it, and
    /// not once for each of its 72 000 messages.
    #[test]
    fn g_ask_lost_a_computer_that_stays_away_is_asked_about_ever_less_often() {
        let mut shard = Shard::new();
        for node in [ORCH, PLANET, SHIP] {
            shard.stands(node, PeerLink::Down);
        }
        shard.lost(SHIP);
        shard.lost(ORCH);
        let mut asks: BTreeMap<NodeId, Vec<u64>> = BTreeMap::new();
        for tick in 0..=4_095 {
            if tick % 100 == 0 {
                shard.unreachable(PLANET);
                shard.unreachable(ORCH);
            }
            for node in shard.tick().asked {
                asks.entry(node).or_default().push(tick);
            }
        }
        let wanted = [(PLANET, ASKS.to_vec()), (SHIP, ASKS.to_vec())];
        assert_eq!(
            (asks, shard.book().lengths()),
            (BTreeMap::from(wanted), [2, 0]),
            "[G-ASK-LOST] (the ticks of the asks about each computer; the open questions and the remembered ends)"
        );
    }

    /// The link with the planet's computer ends and stands again five ticks later, and ends once more in tick 100.
    /// Required: the question closes at its next time, with no message; the second end starts a new one from its first
    /// ask.
    /// PREDICTED on the code before: no ask at all.
    #[test]
    fn g_ask_lost_a_link_that_stands_again_ends_the_question() {
        let mut shard = Shard::new();
        let (mut asked, mut between) = (Vec::new(), [9; 2]);
        for tick in 0..120 {
            let (link, ends) = match tick {
                0 | 100 => (PeerLink::Down, true),
                5..100 => (PeerLink::Up, false),
                _ => (PeerLink::Down, false),
            };
            shard.stands(PLANET, link);
            if ends {
                shard.lost(PLANET);
            }
            asked.extend((shard.tick().asked == [PLANET]).then_some(tick));
            if tick == 50 {
                between = shard.book().lengths();
            }
        }
        assert_eq!(
            (asked, between),
            (vec![0, 1, 3, 100, 101, 103, 107, 115], [0, 0]),
            "[G-ASK-LOST] (the ticks of the asks; the open questions and the remembered ends while the link stands)"
        );
    }

    /// A message for the planet's computer has no address. The orchestrator answers with one, and the mesh needs three
    /// more ticks for its link. Required: the message goes in the tick of the answer; the question stays open until the
    /// link stands, because the address can be an old one, and its next ask waits its whole wait from the answer on.
    /// PREDICTED on the code before: one ask, in tick 0, and none in tick 3.
    #[test]
    fn g_ask_lost_an_address_is_no_proof_that_the_link_stands() {
        let mut shard = Shard::new();
        shard.say(PLANET);
        let first = shard.tick();
        let waits = Did {
            asked: vec![PLANET],
            waits: 1,
            ..Did::default()
        };
        assert_eq!(first, waits, "[G-ASK-LOST] the message waits");
        let (ip, port) = DOOR;
        shard.answer(PeerLocated {
            node: PLANET,
            ip,
            port,
            at: UniverseTick(9),
        });
        shard.stands(PLANET, PeerLink::Down); // the mesh dials
        let goes = Did {
            went: 1,
            ..Did::default()
        };
        assert_eq!(
            (shard.tick(), shard.wires.0.borrow().book.get(&PLANET)),
            (goes, Some(&DOOR)),
            "[G-ASK-LOST] the address is booked and the message goes"
        );
        assert_eq!(shard.book().located, 1);
        let mut asked = Vec::new();
        for tick in 2..40 {
            if tick == 4 {
                shard.stands(PLANET, PeerLink::Up);
            }
            asked.extend((shard.tick().asked == [PLANET]).then_some(tick));
        }
        assert_eq!(
            (asked, shard.book().lengths()),
            (vec![3], [0, 0]),
            "[G-ASK-LOST] (the ticks of the later asks; the open questions and the remembered ends)"
        );
    }

    /// The answer is that the planet's computer ended, while two messages for it wait for an address and its own last
    /// word comes in the same tick. Required, exact:
    /// - in that tick the transport is told once to forget it, the two messages are dropped and counted, the game hears
    ///   the end once, and it still reads the computer's last word;
    /// - for 1 024 ticks more a message for it is dropped, and nobody is asked;
    /// - after that the memory is gone: the next message asks once more, and the same answer has the same effect.
    ///
    /// PREDICTED on the code before: FAILS (it books the port 0 and sends the messages there).
    ///
    /// **Example.** A ship's computer ended because its last player left. The star system's words for it go nowhere,
    /// and no memory of it stays one minute later.
    #[test]
    fn g_ask_lost_a_computer_that_ended_is_forgotten() {
        let mut shard = Shard::new();
        let ended = PeerLocated::ended(PLANET, UniverseTick(9));
        shard.say(PLANET);
        shard.say(PLANET);
        assert_eq!(shard.tick().asked, [PLANET], "(the first ask)");
        shard.answer(ended);
        shard.hears(PLANET, MsgClass::Saga, vec![1].into());
        let the_word = shard.tick();
        let hears = |read, dropped| Did {
            forgot: vec![PLANET],
            ended: vec![PLANET],
            read,
            dropped,
            ..Did::default()
        };
        assert_eq!(the_word, hears(1, 2), "[G-ASK-LOST] the tick of the word");
        let goes_nowhere = Did {
            dropped: 1,
            ..Did::default()
        };
        for tick in 1..=1_024 {
            shard.say(PLANET);
            assert_eq!(shard.tick(), goes_nowhere, "[G-ASK-LOST] tick {tick}");
        }
        assert_eq!(shard.book().lengths(), [0, 0], "[G-ASK-LOST] no memory");
        shard.say(PLANET);
        assert_eq!(shard.tick().asked, [PLANET], "[G-ASK-LOST] one more ask");
        shard.answer(ended);
        assert_eq!(
            (
                shard.tick(),
                shard.book().lengths(),
                shard.book().ends_heard
            ),
            (hears(0, 1), [0, 1], 2),
            "[G-ASK-LOST] (the tick of the second word; the open questions and the remembered ends; the ends heard)"
        );
    }

    /// A message for a player who left the game: no computer has that number. Required: asks while the message waits,
    /// none from the tick on in which the game drops it, and no memory of the number. PREDICTED on the code before:
    /// FAILS in the memory alone (the book keeps the number for ever).
    #[test]
    fn g_ask_lost_a_number_that_nobody_knows_is_asked_about_while_a_message_waits() {
        const PLAYER: NodeId = NodeId(950);
        let mut shard = Shard::new();
        shard.say(PLAYER);
        let mut asked = Vec::new();
        for tick in 0..40 {
            if tick == 10 {
                shard.outbox().forget_peer(PLAYER);
            }
            asked.extend((shard.tick().asked == [PLAYER]).then_some(tick));
        }
        assert_eq!(
            (asked, shard.book().lengths()),
            (vec![0, 1, 3, 7], [0, 0]),
            "[G-ASK-LOST] (the ticks of the asks; the open questions and the remembered ends)"
        );
    }

    /// The ship's computer dialed this one, so a link with it stands, but nobody is answered over the connection that
    /// it dialed itself. Required: a message for it asks for its address all the same, and goes when the answer comes.
    #[test]
    fn g_ask_lost_a_computer_that_dialed_this_one_needs_an_address_all_the_same() {
        let mut shard = Shard::new();
        shard.stands(SHIP, PeerLink::Up);
        shard.say(SHIP);
        let mut asked = Vec::new();
        for tick in 0..8 {
            asked.extend((shard.tick().asked == [SHIP]).then_some(tick));
        }
        let (ip, port) = DOOR;
        shard.answer(PeerLocated {
            node: SHIP,
            ip,
            port,
            at: UniverseTick(9),
        });
        let went = shard.tick().went;
        for _ in 0..40 {
            assert_eq!(shard.tick(), Did::default(), "(nothing more)");
        }
        assert_eq!(
            (asked, went, shard.book().lengths()),
            (vec![0, 1, 3, 7], 1, [0, 0]),
            "[G-ASK-LOST] (the ticks of the asks; the messages that went at the answer; the open questions and the \
             remembered ends)"
        );
    }

    /// The planet's computer says two things that only the orchestrator may say: that the ship's computer ended, and
    /// that the orchestrator listens at another door. Required: nothing is forgotten and nothing is booked, and the two
    /// messages go to the game as every other one, where the reader of the clock counts them as errors. PREDICTED on
    /// the code before: FAILS (it books both).
    ///
    /// **Example.** A player with a changed game client says to the gateway that the planet's computer ended. The
    /// gateway asked the orchestrator and not that player, so the planet stays.
    #[test]
    fn g_ask_lost_an_answer_counts_from_the_orchestrator_alone() {
        let mut shard = Shard::new();
        let ((ip, _), at) = (DOOR, UniverseTick(9));
        let (node, port) = (ORCH, 6_666);
        shard.answer_of(PLANET, PeerLocated::ended(SHIP, at));
        shard.answer_of(PLANET, PeerLocated { node, ip, port, at });
        let read = Did {
            read: 2,
            ..Did::default()
        };
        let did = shard.tick();
        let booked = shard.wires.0.borrow().book.clone();
        assert_eq!(
            (did, booked, shard.book().lengths()),
            (read, BTreeMap::from([(ORCH, DOOR)]), [0, 0]),
            "[G-ASK-LOST] (the tick; the addresses that this node has; the open questions and the remembered ends)"
        );
    }

    /// The link with the planet's computer ends and stands again before the tick is over, so the question closes with
    /// no ask. Then the orchestrator's answer to an older question comes, with the address that the computer had
    /// before.
    /// Required: nothing is booked, and the orchestrator's clock, which comes with it, goes to the game. PREDICTED on
    /// the code before: FAILS (it books the old address).
    #[test]
    fn g_ask_lost_an_answer_that_nobody_waits_for_books_nothing() {
        let mut shard = Shard::new();
        shard.lost(PLANET);
        shard.stands(PLANET, PeerLink::Up);
        assert_eq!(shard.tick(), Did::default(), "[G-ASK-LOST] no ask");
        let ((ip, _), at) = (DOOR, UniverseTick(9));
        shard.answer(PeerLocated {
            node: PLANET,
            ip,
            port: 6_666,
            at,
        });
        let clock = InterShardFlow::Directory(DirectoryOp::ClockSync {
            universe_tick: at,
            epoch: EpochId(1),
        });
        let clock = postcard::to_allocvec(&clock).expect("encode").into();
        shard.hears(ORCH, MsgClass::Membership, clock);
        let read = Did {
            read: 1,
            ..Did::default()
        };
        let did = shard.tick();
        let booked = shard.wires.0.borrow().book.clone();
        assert_eq!(
            (did, booked, shard.book().lengths()),
            (read, BTreeMap::from([(ORCH, DOOR)]), [0, 0]),
            "[G-ASK-LOST] (the tick; the addresses that this node has; the open questions and the remembered ends)"
        );
    }

    /// The first ask needs no clock message, because the boot names the orchestrator. Required: a message for a
    /// computer that this node does not know asks in its own tick, with the number and this node's time in the
    /// question. The orchestrator itself follows no clock: the same message waits there, and it asks nobody.
    #[test]
    fn g_ask_lost_the_first_ask_needs_no_clock_message() {
        let mut shard = Shard::new();
        shard.say(PLANET);
        let world = shard.node.world_mut();
        world.resource_mut::<ClockSample>().universe_tick = UniverseTick(77);
        let report = shard.node.step_tick();
        assert_eq!((report.unknown_peers, report.sent), (1, 0));
        let (node, at) = (PLANET, UniverseTick(77));
        let ask = InterShardFlow::PeerLocate(PeerLocate { node, at });
        let bytes: Bytes = postcard::to_allocvec(&ask).expect("encode").into();
        assert_eq!(shard.wires.0.borrow().sent, [(ORCH, bytes)]);
        assert_eq!(shard.book().locates_sent, 1);

        let mut orchestrator = Shard::new();
        let follower = orchestrator.node.world_mut();
        let _ = follower.remove_resource::<FollowerState>();
        orchestrator.say(PLANET);
        let waits = Did {
            waits: 1,
            ..Did::default()
        };
        assert_eq!(orchestrator.tick(), waits);
        let book = orchestrator.book();
        assert_eq!((book.locates_sent, book.lengths()), (0, [1, 0]));
    }
}
