//! ★ EACH LOOK COUNTS ONCE AT A HAND-OVER, AT THE SHARD (the physics track's F8-16a, ruling PH83; the step 1 plan's §3.124 item
//! 3b, rule 18; written before its run, after M36 had shown the fault on the real path). A look is a step of the mouse: one that
//! is lost leaves the player's body beside the player's view, and one that counts twice does too. A player's record holds the
//! looks up to the input with which it left, and the next computer's input slot names that input. Each look behind it turns the
//! body that the record brings, before the record lands and after it, and also where an older copy of the player stands here.
//!
//! The names: the player is SESSION's, the shard is System 7's or the planet's, and `DEST_OWNER` has the player before.

use super::*;
use vd_core::controls::{SUIT_SWITCH_INDEX, mask_of};
use vd_core::kinematics;
use vd_core::occupant::{EVA_SUIT, HUMAN_BODY, Records, Suit};

/// The hand-overs of a story: the one that brought the player here once, the one that took the player away, the one that brings
/// the player, and the next one away.
const CAME: TransferId = TransferId(5);
const AWAY: TransferId = TransferId(6);
const COMES: TransferId = TransferId(7);
const ON: TransferId = TransferId(8);

/// The newest input that the player's record holds.
const HELD: u64 = 20;

/// The look that the record brings, yaw and pitch, rad.
const BRINGS: [f64; 2] = [0.3, -0.2];

/// How the player stands at this shard when the slot and the record come.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Stands {
    /// Nothing of the player is here.
    Nowhere,
    /// The player logged in here and went away: the older copy is left.
    SinceALogin,
    /// The player came here by a hand-over and went away: the older copy is left.
    SinceAHandOver,
    /// This one computer has both realms: the player's record leaves it and comes back to it.
    Here,
    /// The computer was cut off while the player went away, so it still moves an older body.
    Still,
    /// The computer was cut off while the player went away, and then the player's own head ended the older body. No record
    /// of it ever left this computer.
    Ended,
}

const STANDS: [Stands; 6] = [
    Stands::Nowhere,
    Stands::SinceALogin,
    Stands::SinceAHandOver,
    Stands::Here,
    Stands::Still,
    Stands::Ended,
];

/// What a story reads at its end.
#[derive(Debug, PartialEq)]
struct Looked {
    /// How far the body turned from the look that the record brings, yaw and pitch, µrad.
    turned: [f64; 2],
    /// The inputs that the shard counted from the slot on, and each one that it did not, with the reason.
    counted: Vec<u64>,
    refused: Vec<(Option<u64>, DiscardReason)>,
    /// Whether the player's suit is switched on: one press of the key turns it over once.
    is_on: Option<bool>,
    /// Whether an older copy, which others see, turned with the inputs before the record landed.
    older_turned: bool,
}

/// The look of the input `seq`: another one for each, so a missing one shows which it was.
fn look_of(seq: u64) -> [f32; 2] {
    let nth = f32::from(u16::try_from(seq - HELD).expect("a small number"));
    [0.01 * nth, -0.003 * nth]
}

/// The looks of the inputs `seqs` together, µrad.
fn looks_of(seqs: impl Iterator<Item = u64>) -> [f64; 2] {
    let sum = seqs.map(look_of).fold([0.0; 2], |sum, look| {
        [sum[0] + f64::from(look[0]), sum[1] + f64::from(look[1])]
    });
    sum.map(micro)
}

/// An angle in whole µrad.
fn micro(rad: f64) -> f64 {
    (rad * 1.0e6).round()
}

/// The input `seq`. The ones that the record holds look nowhere. With the input 22 the player presses the suit's switch once.
fn says(seq: u64) -> Inbound {
    let look = if seq > HELD { look_of(seq) } else { [0.0; 2] };
    let bits = if seq < 22 {
        0
    } else {
        mask_of(SUIT_SWITCH_INDEX)
    };
    input_msg_bits(seq, Fence(1), [0.0; 3], look, bits)
}

/// A shard and its clock.
struct Shard {
    rig: Rig,
    now: u64,
}

impl Shard {
    fn new(kind: NodeKind) -> Shard {
        let mut rig = Rig::with_config_and_kind(config(), kind);
        rig.grant_realm();
        Shard { rig, now: 1 }
    }

    /// The next tick, with the words that come in it.
    fn goes(&mut self, words: Vec<Inbound>) -> Vec<(NodeId, MsgClass, Vec<u8>)> {
        self.now += 1;
        let mut clock = self.rig.world.resource_mut::<ClockSample>();
        clock.local_tick = TickId(self.now);
        clock.universe_tick = UniverseTick(100 + self.now);
        self.rig.tick(words)
    }

    /// The player's copy, if one is here.
    fn dot(&self) -> Option<Dot> {
        self.rig.world.resource::<Dots>().0.get(&SESSION).copied()
    }

    /// The player's record leaves with what this shard heard up to now, for the hand-over `transfer`; the newest input in it.
    fn record_leaves(&mut self, entity: EntityId, transfer: TransferId) -> Vec<u64> {
        let mut in_flight = self.rig.world.resource_mut::<RequestInFlight>();
        in_flight.0.insert(entity, transfer);
        let sent = self.goes(vec![saga(&InterShardFlow::FlushSource(FlushSource {
            transfer,
            subject: DirectoryKey::Entity(entity),
            step_id: FLUSH_SOURCE_STEP,
            to_realm: RealmId::System(0),
            to_parent: None,
        }))]);
        let held = to_orch(&sent).into_iter().filter_map(|flow| match flow {
            InterShardFlow::TransferAck(TransferAck::SourceFlushed { drained_seq, .. }) => {
                Some(drained_seq)
            }
            _ => None,
        });
        held.collect()
    }

    /// The inputs that the shard counted since the first `from` ones, and each one that it did not since the first `not`.
    fn log(&self, (from, not): (usize, usize)) -> (Vec<u64>, Vec<(Option<u64>, DiscardReason)>) {
        let log = self.rig.world.resource::<InputLog>();
        let counted = log.applied().into_iter().skip(from);
        let refused = log.discarded().into_iter().skip(not);
        (
            counted.map(|(_, seq)| seq).collect(),
            refused.map(|(_, seq, reason)| (seq, reason)).collect(),
        )
    }

    /// How long the two lists of the log are.
    fn logged(&self) -> (usize, usize) {
        let (counted, refused) = self.log((0, 0));
        (counted.len(), refused.len())
    }
}

/// The word `flow` of the orchestrator.
fn saga(flow: &InterShardFlow) -> Inbound {
    wire_msg(ORCH, MsgClass::Saga, flow)
}

/// The order to let the player `entity` go, at the fence of the next holder.
fn demotes(entity: EntityId, transfer: TransferId, fence: Fence) -> Inbound {
    saga(&InterShardFlow::Demote(DemoteCmd {
        transfer,
        subject: DirectoryKey::Entity(entity),
        new_owner_fence: fence,
        step_id: DEMOTE_STEP,
    }))
}

/// The word that gives the player `entity` to this shard; `source` had the player.
fn promotes(entity: EntityId, transfer: TransferId, fence: Fence, source: NodeId) -> Inbound {
    saga(&InterShardFlow::Promote(PromoteCmd {
        transfer,
        subject: DirectoryKey::Entity(entity),
        new_fence: fence,
        step_id: PROMOTE_STEP,
        source,
    }))
}

/// The record that brings the player `entity` at the fence 4, taken at the tick `at`.
fn record(entity: EntityId, at: UniverseTick) -> Inbound {
    record_of(entity, COMES, Fence(4), at)
}

/// The record of the hand-over `transfer`, which gives the player `entity` to this shard at `fence`, taken at the tick `at`: at
/// rest, with the look [`BRINGS`] and the suit off.
fn record_of(entity: EntityId, transfer: TransferId, fence: Fence, at: UniverseTick) -> Inbound {
    let pose = StampedPose {
        orient: kinematics::orient_in_frame(DVec3::Y, BRINGS[0], BRINGS[1]),
        ..StampedPose::at_rest(config().frame, DVec3::new(4.0, -5.0, 6.0), at)
    };
    let records = Records {
        body: HUMAN_BODY,
        suit: Some(Suit {
            rating: EVA_SUIT,
            engaged: Some(false),
        }),
        switch_seen: Some(false),
    };
    crossing_msg_of(entity, transfer, fence, pose, records.blob(entity))
}

/// The player `stands` so on `shard` when the hand-over begins; its entity. The record leaves with the input 20 in it. Where this
/// computer had the player then, it hears two more inputs, 21 and 22, before the gateway's cut. Where it has both realms, the
/// record leaves once more behind them, because the orchestrator asked again; it had taken the first one.
fn stands_so(shard: &mut Shard, stands: Stands) -> EntityId {
    match stands {
        Stands::Nowhere => return SUBJECT,
        Stands::SinceAHandOver => {
            let _ = shard.goes(vec![
                open_input_slot(SESSION, GATEWAY, 5),
                adopted_head(Fence(2)),
            ]);
            let _ = shard.goes(vec![crossing_msg(CAME, Fence(2), crossing_pose())]);
            let _ = shard.goes(vec![promotes(SUBJECT, CAME, Fence(2), DEST_OWNER)]);
        }
        Stands::SinceALogin | Stands::Here | Stands::Still | Stands::Ended => {
            let _ = shard.rig.attach();
        }
    }
    let entity = shard.dot().expect("the player is here").entity;
    let _ = shard.goes(vec![says(HELD - 1), says(HELD)]);
    if stands == Stands::Still {
        return entity;
    }
    if stands == Stands::Ended {
        let another = head(DirectoryKey::Entity(entity), DEST_OWNER, Fence(3));
        let _ = shard.goes(vec![another]);
        let left = shard.dot().map(|dot| {
            let handed_over = crate::stub::kinds::is_handed_over(&dot);
            (dot.authority.fence(), dot.authority.holds(), handed_over)
        });
        assert_eq!(
            left,
            Some((Fence(3), false, false)),
            "the fixture: the head ended the older body"
        );
        return entity;
    }
    let transfer = [AWAY, COMES][usize::from(stands == Stands::Here)];
    let held = shard.record_leaves(entity, transfer);
    assert_eq!(held, [HELD], "the fixture: the record leaves");
    let _ = shard.goes(vec![says(21), says(22)]);
    if stands == Stands::Here {
        assert_eq!(
            shard.record_leaves(entity, COMES),
            [22],
            "the fixture: it leaves again"
        );
    } else {
        let _ = shard.goes(vec![demotes(entity, AWAY, Fence(3))]);
    }
    entity
}

/// The story of the gate on a shard of `kind`: the player `stands` so there, and a record brings the player at the fence 4. The
/// slot names the input 20, and the inputs 21 to 26 come behind it. The record lands before the slot, or behind the input 23.
/// ★ The slot's word comes again in EACH tick behind the first one (F8-16c, rule B-3: the gateway says it again until this
/// shard answered; before, it came twice).
fn comes(kind: NodeKind, stands: Stands, record_first: bool) -> (Shard, EntityId, Looked) {
    let mut shard = Shard::new(kind);
    let entity = stands_so(&mut shard, stands);
    let logged = shard.logged();
    let key = DirectoryKey::Entity(entity);
    let slot = || open_input_slot_subj(SESSION, GATEWAY, HELD, Fence(1), key);
    let mut opens = vec![slot()];
    // A copy that the slot makes waits for the directory's word.
    opens.extend((stands == Stands::Nowhere).then(|| head(key, SHARD, Fence(4))));
    opens.extend([says(21), says(22)]);
    let taken = UniverseTick(100 + shard.now);
    let mut older_turned = false;
    if record_first {
        let _ = shard.goes(vec![record(entity, taken)]);
        let _ = shard.goes(opens);
        let _ = shard.goes(vec![slot(), says(23)]);
    } else {
        let faced = shard.dot().map(|dot| dot.pose.orient);
        let _ = shard.goes(opens);
        let faces = shard.dot().map(|dot| dot.pose.orient);
        older_turned = faced.is_some() & (faced != faces);
        let _ = shard.goes(vec![slot(), says(23), record(entity, taken)]);
    }
    let _ = shard.goes(vec![slot(), says(24)]);
    let source = if stands == Stands::Here {
        let _ = shard.goes(vec![slot(), demotes(entity, COMES, Fence(4))]);
        SHARD
    } else {
        DEST_OWNER
    };
    let _ = shard.goes(vec![slot(), says(25)]);
    let _ = shard.goes(vec![slot(), promotes(entity, COMES, Fence(4), source)]);
    let _ = shard.goes(vec![slot(), says(26)]);
    let _ = shard.goes(vec![slot()]);
    let dot = shard.dot().expect("the player is here");
    let (counted, refused) = shard.log(logged);
    let looked = Looked {
        turned: [dot.yaw - BRINGS[0], dot.pitch - BRINGS[1]].map(micro),
        counted,
        refused,
        is_on: dot.walker().suit.and_then(|suit| suit.engaged),
        older_turned,
    };
    (shard, entity, looked)
}

/// ★ G-LOOKS, AT THE NEXT COMPUTER (written before its run), on two shard kinds. A player comes by a hand-over whose record holds
/// the input 20: nothing of the player is here; or an older copy is left, since a login or since a hand-over; or this computer has
/// both realms; or an older body still moves here; ★ or the player's own head ended that older body (ADDED: the gate of a control
/// that no gate caught). The record lands before the slot or behind it. Required:
/// (1) each of the inputs 21 to 26 turns the body that the record brings, once, to 1 µrad: 60 mrad to the side with the last one
/// alone, 210 mrad with all; the shard counts each of them, and refuses none;
/// (2) the one press of the suit's switch turns it over once;
/// (3) an older copy, which others see at the edge, does not turn with them.
/// A LIMIT, in one case of the twelve: an older body that still moves turns with the inputs before the record lands, 21 to 23. The
/// shard cannot tell the slot of a hand-over from the one of a re-home there, whose player lives here already.
///
/// PREDICTED on the text before: PASSES where nothing of the player is here, and FAILS in the eight others. An older copy refuses
/// each input until the promote, or turns by them itself; and where it heard the inputs 21 and 22 after the record left, they
/// never come again.
///
/// **Example.** A player flies out of a ship's door, thinks again and flies back in, and looks round all the while. Before, the
/// ship's computer refused what the mouse did for a quarter of a second, and `W` went 24° beside the view.
#[test]
fn g_looks_the_next_computer_turns_the_body_by_each_look_behind_the_record() {
    let mut wrong = Vec::new();
    for (stands, record_first) in STANDS.into_iter().flat_map(|s| [(s, false), (s, true)]) {
        let [system, planet] =
            [system_kind(), planet_kind()].map(|kind| comes(kind, stands, record_first).2);
        println!("[G-LOOKS] {stands:?}, the record first {record_first}: {system:?}");
        assert_eq!(system, planet, "G-IDENTICAL: {stands:?}");
        let is_limit = (stands == Stands::Still) & !record_first;
        let wants = Looked {
            turned: looks_of([21, 24][usize::from(is_limit)]..=26),
            counted: (21..=26).collect(),
            refused: Vec::new(),
            is_on: Some(true),
            older_turned: is_limit,
        };
        wrong.extend((system != wants).then_some((stands, record_first)));
    }
    assert_eq!(
        wrong,
        [],
        "the cases in which a look is lost, or counts twice"
    );
}

/// ★ G-LOOKS, A SLOT THAT COMES BEHIND THE PROMOTE (written before its run), on two shard kinds. The gateway's line is slow, or
/// cut for a moment, so the orchestrator's words are here first: the record lands and the promote gives the player to this
/// shard, and then the slot comes with the inputs behind the record. An older copy of the player stands here, in each of the five
/// ways. Required: each of the inputs 21 to 26 turns the body once, and none is refused, also where this computer heard the 21
/// and the 22 itself behind its own record.
///
/// PREDICTED on the text before: FAILS where this one computer has both realms (the inputs 21 and 22 count as heard) and
/// PASSES in the three others. FAILED AS WRITTEN: it FAILS in each case but `Still`, because an older copy heard the two
/// behind its own record too.
///
/// **Example.** A player steps from System 7's realm into its planet's, one computer has both, and the line between the
/// gateway and that computer stands for half a second. The mouse's steps of that time turn the player when the line is back.
#[test]
fn g_looks_a_slot_that_comes_behind_the_promote_counts_each_look() {
    let mut wrong = Vec::new();
    for stands in STANDS
        .into_iter()
        .filter(|stands| *stands != Stands::Nowhere)
    {
        let mut said = [system_kind(), planet_kind()].map(|kind| {
            let mut shard = Shard::new(kind);
            let entity = stands_so(&mut shard, stands);
            let logged = shard.logged();
            let taken = UniverseTick(100 + shard.now);
            let _ = shard.goes(vec![record(entity, taken)]);
            let is_here = stands == Stands::Here;
            if is_here {
                let _ = shard.goes(vec![demotes(entity, COMES, Fence(4))]);
            }
            let source = [DEST_OWNER, SHARD][usize::from(is_here)];
            let _ = shard.goes(vec![promotes(entity, COMES, Fence(4), source)]);
            let key = DirectoryKey::Entity(entity);
            let mut words = vec![open_input_slot_subj(SESSION, GATEWAY, HELD, Fence(1), key)];
            words.extend((21..=25).map(says));
            let _ = shard.goes(words);
            let _ = shard.goes(vec![says(26)]);
            let _ = shard.goes(vec![]);
            let dot = shard.dot().expect("the player is here");
            let turned = [dot.yaw - BRINGS[0], dot.pitch - BRINGS[1]].map(micro);
            let is_on = dot.walker().suit.and_then(|suit| suit.engaged);
            (turned, shard.log(logged), is_on)
        });
        println!(
            "[G-LOOKS] {stands:?}, the slot behind the promote: {:?}",
            said[0]
        );
        assert_eq!(said[0], said[1], "G-IDENTICAL: {stands:?}");
        let wants = (looks_of(21..=26), ((21..=26).collect(), vec![]), Some(true));
        let is_wrong = std::mem::replace(&mut said[0], wants.clone()) != wants;
        wrong.extend(is_wrong.then_some(stands));
    }
    assert_eq!(
        wrong,
        [],
        "the cases in which a look is lost, or counts twice"
    );
}

/// ★ G-LOOKS, A LATE INPUT BEFORE THE SLOT COUNTS ONCE (written before its run), on two shard kinds. This one computer has both
/// realms. The player's record landed, and then a datagram of the input 22 comes late, before the slot's word. Required: it is
/// refused, and it counts once with the others behind the slot.
///
/// **Example.** A player steps from System 7's realm into its planet's on one computer, and one step of the mouse took the long
/// way through the net. The body turns by it once, and not twice.
#[test]
fn g_looks_a_late_input_between_the_landing_and_the_slot_counts_once() {
    for kind in [system_kind(), planet_kind()] {
        let mut shard = Shard::new(kind);
        let entity = stands_so(&mut shard, Stands::Here);
        let logged = shard.logged();
        let taken = UniverseTick(100 + shard.now);
        let _ = shard.goes(vec![record(entity, taken)]);
        let _ = shard.goes(vec![says(22)]);
        let key = DirectoryKey::Entity(entity);
        let slot = open_input_slot_subj(SESSION, GATEWAY, HELD, Fence(1), key);
        let _ = shard.goes(vec![slot, says(21), says(22), says(23)]);
        let _ = shard.goes(vec![demotes(entity, COMES, Fence(4))]);
        let _ = shard.goes(vec![promotes(entity, COMES, Fence(4), SHARD)]);
        let _ = shard.goes(vec![]);
        let late = (None, DiscardReason::PendingAuthority);
        assert_eq!(shard.log(logged), ((21..=23).collect(), vec![late]));
        let turned = shard.dot().map(|dot| micro(dot.yaw - BRINGS[0]));
        assert_eq!(turned, Some(looks_of(21..=23)[0]));
    }
}

/// ★ G-ONE-COMPUTER (written before its run, for a control that its older gate no longer caught), on two shard kinds. This one
/// computer has both realms, so the record that it shipped lands on its own copy of the player, while the order to demote and
/// the promote are on their way. Required: its frames show the player in each tick from the landing to the one behind the
/// promote; and then no crossing of the player is in flight here.
///
/// PREDICTED: PASS. Where the landing stops this copy as it stops a body of an earlier stay, the order to demote finds a copy at
/// its own fence. So it opens no hold, and the player is out of the picture up to the promote.
///
/// **Example.** A small server runs a star system and its planet on one computer. A player walks down to the planet, and a
/// friend beside them sees them in each tick.
#[test]
fn g_one_computer_a_player_who_crosses_within_it_stays_in_the_picture() {
    for kind in [system_kind(), planet_kind()] {
        let mut shard = Shard::new(kind);
        let mut told = shard.rig.world.resource_mut::<StubConfig>();
        told.handoff_hold_ttl_ticks = 20;
        let entity = stands_so(&mut shard, Stands::Here);
        let taken = UniverseTick(100 + shard.now);
        let key = DirectoryKey::Entity(entity);
        let words = [
            vec![record(entity, taken)],
            vec![open_input_slot_subj(SESSION, GATEWAY, HELD, Fence(1), key)],
            vec![demotes(entity, COMES, Fence(4))],
            vec![],
            vec![promotes(entity, COMES, Fence(4), SHARD)],
            vec![],
        ];
        let shown = words.map(|said| {
            let sent = shard.goes(said);
            entity_rows_to_gateway(&sent).contains(&entity)
        });
        assert_eq!(shown, [true; 6], "{kind:?}: the ticks with the player");
        let in_flight = shard.rig.world.resource::<RequestInFlight>();
        assert_eq!(in_flight.0.get(&entity), None, "{kind:?}");
    }
}

/// ★ G-LOOKS, A SLOT THAT A NEWER HOLDER ENDED KEEPS NOTHING (written before its run), on two shard kinds, where nothing of the
/// player was here and where an older copy stands. The slot of a hand-over opened here with the inputs 21 to 23, and its record
/// never came: the orchestrator gave the player to another shard, and its order says so. Later the player comes here again
/// with a record that holds the input 30, and the record is here before its slot. Required: an input in between is refused, and
/// the body turns by the inputs 31 and 32 alone.
///
/// PREDICTED on the text before: FAILS: on the fresh slot the looks of 21 to 24 turn the later record; the older copy refuses 31.
///
/// **Example.** The line to the planet's computer breaks while a player lands there, so the player stays in System 7. A minute
/// later the player lands again. What the mouse did in the first try is no part of where the player looks now.
#[test]
fn g_looks_a_slot_that_a_newer_holder_ended_keeps_nothing() {
    let tried = |kind, stands| {
        let mut shard = Shard::new(kind);
        let entity = stands_so(&mut shard, stands);
        let key = DirectoryKey::Entity(entity);
        let slot = |held| open_input_slot_subj(SESSION, GATEWAY, held, Fence(1), key);
        let mut opens = vec![slot(HELD)];
        opens.extend((stands == Stands::Nowhere).then(|| head(key, SHARD, Fence(4))));
        let _ = shard.goes(opens);
        let _ = shard.goes((21..=23).map(says).collect());
        let _ = shard.goes(vec![demotes(entity, COMES, Fence(5))]);
        let logged = shard.logged();
        let _ = shard.goes(vec![says(24)]);
        let at = UniverseTick(100 + shard.now);
        let _ = shard.goes(vec![record_of(entity, ON, Fence(6), at)]);
        let _ = shard.goes(vec![slot(30), says(31)]);
        let _ = shard.goes(vec![promotes(entity, ON, Fence(6), DEST_OWNER)]);
        let _ = shard.goes(vec![says(32)]);
        let _ = shard.goes(vec![]);
        let turned = shard.dot().map(|dot| micro(dot.yaw - BRINGS[0]));
        (turned, shard.log(logged))
    };
    let refused = vec![(None, DiscardReason::PendingAuthority)];
    let wants = (Some(looks_of(31..=32)[0]), (vec![31, 32], refused));
    for stands in [Stands::Nowhere, Stands::SinceALogin] {
        assert_eq!(tried(system_kind(), stands), wants, "{stands:?}");
        assert_eq!(
            tried(planet_kind(), stands),
            wants,
            "G-IDENTICAL: {stands:?}"
        );
    }
}

/// ★ G-LOOKS, A SLOT WHOSE RECORD NEVER CAME, AND THE NEXT HAND-OVER (the gate of a control that no gate caught; written before
/// its run), on two shard kinds, where nothing of the player was here and where an older copy stands. A slot opened here with
/// the inputs 21 to 23, and its record never came: the orchestrator gave the player to another shard, and its order is lost.
/// Later the player comes here again with a record that holds the input 30, and the word of the new slot comes before it.
/// Required: the body turns by the inputs 31 and 32 alone, and each of them counts.
///
/// A LIMIT: where the record comes before the word of its slot, the body turns by 21 to 23 too. Nothing on the record says which
/// input it holds, so the landing cannot tell the slot of an older hand-over from its own. It takes two faults in one moment, and
/// the player's view comes to the body when the mouse rests.
///
/// PREDICTED: PASS.
///
/// **Example.** The orchestrator's computer dies in the moment in which it gave a player back to System 7, and the planet's computer
/// never hears of it. A minute later the player lands on the planet. What the mouse did in the first try is no part of where the
/// player looks now.
#[test]
fn g_looks_a_slot_whose_record_never_came_gives_the_next_one_nothing() {
    let mut wrong = Vec::new();
    for (stands, record_first) in [Stands::Nowhere, Stands::SinceALogin]
        .into_iter()
        .flat_map(|stands| [(stands, false), (stands, true)])
    {
        let said = [system_kind(), planet_kind()].map(|kind| {
            let mut shard = Shard::new(kind);
            let entity = stands_so(&mut shard, stands);
            let key = DirectoryKey::Entity(entity);
            let slot = |held| open_input_slot_subj(SESSION, GATEWAY, held, Fence(1), key);
            let mut opens = vec![slot(HELD)];
            opens.extend((stands == Stands::Nowhere).then(|| head(key, SHARD, Fence(4))));
            let _ = shard.goes(opens);
            let _ = shard.goes((21..=23).map(says).collect());
            let _ = shard.goes(vec![]);
            let logged = shard.logged();
            let at = UniverseTick(100 + shard.now);
            let mut words = [
                vec![slot(30), says(31)],
                vec![record_of(entity, ON, Fence(6), at)],
            ];
            if record_first {
                words.reverse();
            }
            for said in words {
                let _ = shard.goes(said);
            }
            let _ = shard.goes(vec![promotes(entity, ON, Fence(6), DEST_OWNER)]);
            let _ = shard.goes(vec![says(32)]);
            let _ = shard.goes(vec![]);
            let turned = shard.dot().map(|dot| micro(dot.yaw - BRINGS[0]));
            (turned, shard.log(logged))
        });
        assert_eq!(said[0], said[1], "G-IDENTICAL: {stands:?}");
        let older = [[0.0; 2], looks_of(21..=23)][usize::from(record_first)][0];
        let wants = (
            Some(older + looks_of(31..=32)[0]),
            (vec![31, 32], Vec::new()),
        );
        wrong.extend((said[0] != wants).then(|| (stands, record_first, said[0].clone())));
    }
    assert_eq!(
        wrong,
        [],
        "(the player stood so, the record first, what the body did)"
    );
}

/// ★ G-LOOKS, AT THE COMPUTER THAT THE PLAYER LEFT (written before its run), on two shard kinds: the record left with the input 26,
/// and the inputs 27 and 28 come behind it. They turn the copy, which others see, and an abort keeps them; and the log says that
/// they count at the next computer, so no input counts twice. When the player is gone, a late input changes nothing here. ★ The
/// player came to this computer by a promote, or by a re-home that took its place.
///
/// PREDICTED on the text before: FAILS: the log counts 21 and 22 here too; and a copy that came by a hand-over once still turns by
/// a late input.
///
/// **Example.** A player walks out of a planet's realm and turns the mouse. The planet's computer heard one step of it after the
/// record left: the figure at the edge turns with it for the last ticks, and the star system's computer turns the player by it.
#[test]
fn g_looks_the_computer_that_the_player_left_counts_none_behind_the_record() {
    let by_a_promote = |kind| {
        let (shard, entity, _) = comes(kind, Stands::Nowhere, false);
        (shard, entity)
    };
    let by_a_re_home = |kind| {
        let mut shard = Shard::new(kind);
        let key = DirectoryKey::Entity(SUBJECT);
        let slot = open_input_slot_subj(SESSION, GATEWAY, HELD, Fence(1), key);
        let _ = shard.goes(vec![slot, head(key, SHARD, Fence(4)), says(21)]);
        let _ = shard.goes(re_home_and_head(Fence(4), DEST_OWNER, key));
        let _ = shard.goes((22..=26).map(says).collect());
        (shard, SUBJECT)
    };
    let came = [system_kind(), planet_kind()].map(|kind| [by_a_promote(kind), by_a_re_home(kind)]);
    for (mut shard, entity) in came.into_iter().flatten() {
        assert_eq!(shard.record_leaves(entity, ON), [26]);
        let (logged, yaw) = (shard.logged(), shard.dot().map(|dot| dot.yaw));
        let _ = shard.goes(vec![says(27), says(28)]);
        let behind = [27, 28].map(|seq| (Some(seq), DiscardReason::HandedOver));
        assert_eq!(shard.log(logged), (vec![], behind.to_vec()));
        let turned = shard.dot().zip(yaw).map(|(dot, yaw)| micro(dot.yaw - yaw));
        assert_eq!(turned, Some(looks_of(27..=28)[0]));
        let _ = shard.goes(vec![demotes(entity, ON, Fence(5))]);
        let (logged, faced) = (shard.logged(), shard.dot().map(|dot| dot.pose.orient));
        let _ = shard.goes(vec![says(29)]);
        let late = (None, DiscardReason::PendingAuthority);
        assert_eq!(shard.log(logged), (vec![], vec![late]));
        assert_eq!(shard.dot().map(|dot| dot.pose.orient), faced);
    }
}

/// ★ G-LOOKS, AN OLDER WORD OF A SLOT OPENS NOTHING (written before its run): the player's record left this computer with the input
/// 26. The word of the slot that brought the player here once, at the input 20, comes again, as a line can bring it. Required: the
/// inputs 27 and 28 turn the copy as before, and after an abort the player goes on here with both.
///
/// **Example.** Two computers lost their line for a moment, and it brings one word again. The player who turns round at the edge
/// in that moment sees nothing of it.
#[test]
fn g_looks_an_older_word_of_a_slot_opens_nothing() {
    for kind in [system_kind(), planet_kind()] {
        let (mut shard, entity, _) = comes(kind, Stands::Nowhere, false);
        assert_eq!(shard.record_leaves(entity, ON), [26]);
        let yaw = shard.dot().map(|dot| dot.yaw);
        let key = DirectoryKey::Entity(entity);
        let older = open_input_slot_subj(SESSION, GATEWAY, HELD, Fence(1), key);
        let _ = shard.goes(vec![older, says(27)]);
        let abort = InterShardFlow::CrossingAborted(CrossingAborted {
            subject: key,
            transfer: ON,
        });
        let _ = shard.goes(vec![says(28), saga(&abort)]);
        let _ = shard.goes(vec![]);
        let turned = shard.dot().zip(yaw).map(|(dot, yaw)| micro(dot.yaw - yaw));
        assert_eq!(turned, Some(looks_of(27..=28)[0]));
    }
}
