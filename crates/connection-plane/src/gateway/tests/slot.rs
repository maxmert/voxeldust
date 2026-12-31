//! ★ G-SLOT-AGAIN (the physics track's F8-16c, rule B-3; ruling PH83; the step 1 plan's §3.125; D-PHYS-1 (hhhhhhhhhh); written
//! before its code): when the player's stick goes to another computer, the gateway says so to that computer again and again,
//! until the computer answers that the player is there. Before, it said this word once, and a cable that was broken for minutes
//! could lose it for good: the player flew on, and no key did anything.
//!
//! The names: SHARD serves System 7, where the player logs in; DYN_DEST is the galaxy's computer. The shipped setting says a word
//! again after eight ticks.

use super::*;
use vd_sim::io::Durability;

/// The words of the slot that go to `node` in each of the gateway's `ticks`: (the tick, the number of the last input).
fn said(rig: &mut Rig, node: NodeId, ticks: std::ops::RangeInclusive<u64>) -> Vec<(u64, u64)> {
    let mut words = Vec::new();
    for tick in ticks {
        set_tick(rig, tick);
        let sent = rig.tick(vec![]);
        let numbers = open_slot_watermarks(&sent, node).into_iter();
        words.extend(numbers.map(|held| (tick, held)));
    }
    words
}

/// The player's stick goes to the galaxy's computer in the gateway's tick 10, behind the input 5.
pub(super) fn moves_to_the_galaxy(config: Option<GatewayConfig>) -> (Rig, SessionId) {
    let mut rig = Rig::new();
    config
        .into_iter()
        .for_each(|config| rig.world.insert_resource(config));
    let (session, _) = rig.login();
    set_tick(&mut rig, 10);
    let is_ours = wire(ORCH, MsgClass::Saga, &granted_head(session));
    let _ = rig.tick(vec![is_ours, client_input(5)]);
    let moved = cross_to(&mut rig, session, XFER, DYN_DEST);
    assert_eq!(
        open_slot_watermarks(&moved, DYN_DEST),
        [5],
        "the first word"
    );
    (rig, session)
}

/// ★ (1) The word goes again eight ticks behind the move and at each eighth one, always with the same number, until the galaxy's
/// computer says that the player is there. The answer of another computer ends nothing.
///
/// PREDICTED on the text before: FAILS (the word never goes again).
///
/// **Example.** The word is lost in a broken cable. The cable is whole again, the next word reaches the galaxy's computer, and `W`
/// moves the player.
#[test]
fn g_slot_again_the_word_goes_until_its_answer() {
    let (mut rig, session) = moves_to_the_galaxy(None);
    assert_eq!(said(&mut rig, DYN_DEST, 11..=30), [(18, 5), (26, 5)]);
    let _ = rig.tick(vec![subscription_ready(DEST, session)]);
    assert_eq!(said(&mut rig, DYN_DEST, 31..=40), [(34, 5)]);
    assert_eq!(rig.stats().slots_said_again, 3);
    let _ = rig.tick(vec![subscription_ready(DYN_DEST, session)]);
    assert_eq!(said(&mut rig, DYN_DEST, 41..=80), []);
}

/// ★ (2) A PLAYER WHOM THE DIRECTORY GAVE BACK (a re-home). The galaxy's computer died, and the word goes to System 7's one with the
/// number of the last input that went to the galaxy. A new hand-over that is given up ends nothing. The next move ends it:
/// then the word names the next computer and its number.
///
/// PREDICTED on the text before: FAILS (as (1)).
#[test]
fn g_slot_again_a_re_homes_word_stands_through_a_hand_over_that_is_given_up() {
    let (mut rig, session) = moves_to_the_galaxy(None);
    let _ = rig.tick(vec![subscription_ready(DYN_DEST, session), client_input(7)]);
    set_tick(&mut rig, 20);
    let moved = rig.tick(vec![held_by(SHARD, 3)]);
    assert_eq!(open_slot_watermarks(&moved, SHARD), [7], "the first word");
    assert_eq!(said(&mut rig, SHARD, 21..=28), [(28, 7)]);
    let _ = rig.tick(vec![prepare_named(session, XFER2, DYN_DEST2)]);
    let transfer = XFER2;
    let _ = rig.tick(vec![saga_cmd(TransferControl::AbortTransfer {
        transfer,
        session,
    })]);
    assert_eq!(said(&mut rig, SHARD, 29..=36), [(36, 7)]);
    set_tick(&mut rig, 38);
    let _ = rig.tick(vec![client_input(9)]);
    let moved = cross_at(&mut rig, session, TransferId(99), DYN_DEST2, Fence(4));
    assert_eq!(
        open_slot_watermarks(&moved, DYN_DEST2),
        [9],
        "the next word"
    );
    assert_eq!(said(&mut rig, DYN_DEST2, 39..=60), [(46, 9), (54, 9)]);
    assert_eq!(said(&mut rig, SHARD, 61..=80), []);
}

/// ★ (3) A PAUSE SAYS NOTHING: nobody confirms the player's session, so the gateway acts for nobody. The directory's answer gives the
/// player back, and the word goes on.
///
/// PREDICTED on the text before: FAILS at the last claim.
#[test]
fn g_slot_again_a_session_that_pauses_says_it_behind_its_pause() {
    let (mut rig, session) = moves_to_the_galaxy(Some(self_fence_config()));
    let paused = said(&mut rig, DYN_DEST, 11..=65);
    assert_eq!(paused, [], "the lease is over behind five ticks");
    set_tick(&mut rig, 66);
    let back = rig.tick(vec![wire(ORCH, MsgClass::Saga, &granted_head(session))]);
    assert_eq!(open_slot_watermarks(&back, DYN_DEST), [5]);
}

/// ★ (4) THE WORD GOES WITH THE SESSION: the player logs out before the answer. PREDICTED: passes on both texts.
#[test]
fn g_slot_again_nothing_is_said_for_a_player_who_logged_out() {
    let (mut rig, _) = moves_to_the_galaxy(None);
    let _ = rig.tick(vec![wire(
        CLIENT,
        MsgClass::Control,
        &ClientControlMsg::Bye,
    )]);
    assert_eq!(said(&mut rig, DYN_DEST, 11..=40), []);
}

/// ★ (5) THE WORD THAT GOES AGAIN IS A PASSING ONE, and the first one counts: where too much waits for a computer, the repeated words
/// go before any other one. PREDICTED on the text before: FAILS (no second word).
#[test]
fn g_slot_again_the_repeated_word_is_a_passing_one() {
    let (mut rig, session) = moves_to_the_galaxy(None);
    let durabilities = |rig: &mut Rig, words: Vec<Inbound>| {
        rig.world.resource_mut::<InboundBox>().0 = words;
        rig.schedule.run(&mut rig.world);
        let sent = std::mem::take(&mut rig.world.resource_mut::<OutboundBox>().0);
        let slots = sent.into_iter().filter(|(_, class, bytes, _)| {
            let word = postcard::from_bytes::<GatewayToShard>(bytes);
            (*class == MsgClass::Control) & matches!(word, Ok(GatewayToShard::OpenInputSlot { .. }))
        });
        slots.map(|(.., durability)| durability).collect::<Vec<_>>()
    };
    set_tick(&mut rig, 18);
    assert_eq!(durabilities(&mut rig, vec![]), [Durability::Passing]);
    let _ = rig.tick(vec![subscription_ready(DYN_DEST, session)]);
    assert_eq!(
        durabilities(&mut rig, vec![held_by(SHARD, 3)]),
        [Durability::Ephemeral]
    );
}
