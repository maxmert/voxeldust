//! ★ A BEAT IS A BEAT OF THE COMPUTER'S OWN TIME, AT THE GATEWAY (F8-17b, rule (m); ruling PH83; the step 1 plan's §3.128): G-BEAT 4. The shard's
//! part is G-BEAT 2 (`vd_sim::stub`).

use super::slot::moves_to_the_galaxy;
use super::*;

/// One beat, in periods.
const BEAT: u64 = 10;
/// How many periods each story lasts, and the first one that counts.
const PERIODS: u64 = 600;
const FIRST: u64 = 30;

/// The words that go once in a beat.
const WORDS: [&str; 5] = [
    "it renews the lease of its player",
    "it reads the head of its player",
    "it keeps the player's window open",
    "it says the whole picture again",
    "it asks for the login that waits",
];

/// The moments of its own time at which a gateway whose ticks cover `slow` periods says a word that goes once in a beat, at the turn `turn` of the beat: each
/// tick among whose periods one is such a turn.
fn once_a_beat(slow: u64, begins: u64, turn: u64) -> Vec<u64> {
    let ticks = (0..PERIODS / slow).map(|n| begins + n * slow);
    let has_a_turn = |own: &u64| {
        let mut periods = own.saturating_sub(slow) + 1..=*own;
        periods.any(|p| (p + turn).is_multiple_of(BEAT))
    };
    ticks
        .filter(|own| *own >= FIRST)
        .filter(has_a_turn)
        .collect()
}

/// Whether the client's message is the whole picture.
fn is_a_whole_picture(message: &ServerControlMsg) -> bool {
    matches!(message, ServerControlMsg::RealmRegistry { .. })
}

/// ★ G-BEAT 4 (written before its run). One player plays, and one login waits for the directory's answer. Where one tick of the gateway covers 1, 3, 7, 10 and
/// 25 periods, each of [`WORDS`] goes in each tick that has a beat among its periods, and in no other one; the login has its own turn in the beat.
///
/// PREDICTED on the text before: FAILS at 3 periods (each word goes in each tenth tick, so once in 30 periods).
///
/// **Example.** The gateway of a thousand pilots takes half a second for a tick. It renews its players' leases in each tick. Before, it renewed once in five
/// seconds, and a session goes on for three with no answer, so all pilots stood still in each beat.
#[test]
fn g_beat_4_a_slow_gateway_says_each_word_once_in_a_beat_of_time() {
    for slow in [1, 3, 7, 10, 25] {
        let mut rig = Rig::new();
        rig.world.insert_resource(GatewayConfig {
            session_recheck_interval: BEAT,
            lease_renew_interval_ticks: BEAT,
            ..config()
        });
        let (player, _) = rig.login();
        let _ = rig.tick(vec![wire(CLIENT2, MsgClass::Control, &hello_msg())]);
        let waits = session_of(&rig, CLIENT2);
        let begins = 2;
        let mut said: BTreeMap<&str, Vec<u64>> = WORDS.map(|word| (word, vec![])).into();
        for n in 0..PERIODS / slow {
            let mut clock = rig.world.resource_mut::<ClockSample>();
            clock.local_tick = TickId(begins + n);
            (clock.passed, clock.hung) = (slow, n * (slow - 1));
            let own = clock.own_time().0;
            let level = leaf_frame(WindowId(1), 1_000 + n * slow);
            let sent = rig.tick(vec![wire(SHARD, MsgClass::RealmSnapshot, &level)]);
            let opens = |bytes: &[u8]| {
                let word = postcard::from_bytes::<GatewayToShard>(bytes);
                matches!(word, Ok(GatewayToShard::WindowOpen { .. }))
            };
            let asks = |bytes: &[u8]| match postcard::from_bytes::<InterShardFlow>(bytes) {
                Ok(InterShardFlow::Directory(DirectoryOp::LeaseGrant { key, .. })) => {
                    key == DirectoryKey::Session(waits)
                }
                _ => false,
            };
            let goes = [
                renewed_sessions(&sent).contains(&player),
                session_head_reads(&sent).contains(&player),
                sent.iter().any(|(to, _, b)| (*to == SHARD) && opens(b)),
                decode_controls(&sent, CLIENT)
                    .iter()
                    .any(is_a_whole_picture),
                sent.iter().any(|(to, _, b)| (*to == ORCH) && asks(b)),
            ];
            for (word, _) in WORDS
                .into_iter()
                .zip(goes)
                .filter(|(_, goes)| *goes & (own >= FIRST))
            {
                said.get_mut(word).expect("a word of the list").push(own);
            }
        }
        let turn = u64::try_from(waits.0 % u128::from(BEAT)).expect("a turn of a beat");
        let turns = [0, 0, 0, 0, turn];
        let required = WORDS.into_iter().zip(turns);
        let required = required.map(|(word, turn)| (word, once_a_beat(slow, begins, turn)));
        assert_eq!(
            said,
            required.collect::<BTreeMap<_, _>>(),
            "[G-BEAT 4] a tick covers {slow} periods"
        );
    }
}

/// For how many periods the gateway of G-BEAT 5 had hung before anybody waited.
const HUNG: u64 = 50;

/// The clock of the tick `n` behind the tick `begins` of a gateway whose ticks cover `slow` periods each. Returns its own time in it.
fn goes_on(rig: &mut Rig, (begins, n): (u64, u64), slow: u64) -> u64 {
    let mut clock = rig.world.resource_mut::<ClockSample>();
    clock.local_tick = TickId(begins + n);
    (clock.passed, clock.hung) = (slow, HUNG + n * (slow - 1));
    clock.own_time().0
}

/// The moments of the gateway's own time at which it says a word that goes once in `beat` periods from the moment `since` on, in the 600 periods behind it: each
/// tick among whose periods one is such a moment.
fn once_since(slow: u64, since: u64, beat: u64) -> Vec<u64> {
    let ticks = (1..=PERIODS / slow).map(|n| since + n * slow);
    let has_one = |own: &u64| (own - slow + 1..=*own).any(|p| (p - since).is_multiple_of(beat));
    ticks.filter(has_one).collect()
}

/// ★ G-BEAT 5 (written before its run): two words that a gateway says again until their answer comes, each counted from its own beginning. The gateway hung for a while before
/// both. Where one tick of it covers 1, 3, 10 and 25 periods, each goes once in its own beat of the gateway's time:
/// - (a) a login waits for its home, a realm that starts: the gateway wishes for the realm once in 20 periods, and a wish lives for 80;
/// - (b) a player's stick went to another computer: the gateway tells that computer once in eight periods until it answers.
///
/// PREDICTED on the text before: FAILS at 3 periods in (a) (once in 60).
///
/// **Example.** A gateway full of players takes half a second for a tick, and somebody logs in whose home planet nobody is on. The planet starts, and the player
/// lands there. Before, the wish lapsed while the planet started, so it was stopped, and the player waited until the login ended.
#[test]
fn g_beat_5_a_slow_gateway_repeats_what_waits_for_an_answer_in_time() {
    for slow in [1, 3, 10, 25] {
        let mut rig = dynamic_rig();
        let mut config = rig.world.resource_mut::<GatewayConfig>();
        config.seed_injector.demand_ttl_ticks = 80;
        config.seed_injector.bootstrap_ttl_ticks = 10 * PERIODS;
        let begins = goes_on(&mut rig, (1, 0), slow);
        let _ = dynamic_login(&mut rig, CLIENT);
        let mut wished = Vec::new();
        for n in 1..=PERIODS / slow {
            let own = goes_on(&mut rig, (1, n), slow);
            let wishes = demands_to_orch(&rig.tick(vec![])).len();
            wished.extend((wishes > 0).then_some(own));
        }
        let (mut rig, player) = moves_to_the_galaxy(None);
        let moved = goes_on(&mut rig, (10, 0), slow);
        let mut sessions = rig.world.resource_mut::<GatewaySessions>();
        let held = sessions.by_session.get_mut(&player).expect("the player");
        held.slot.as_mut().expect("a stick that moved").since = None;
        let _ = rig.tick(vec![]);
        let mut told = Vec::new();
        for n in 1..=PERIODS / slow {
            let own = goes_on(&mut rig, (10, n), slow);
            let words = open_slot_watermarks(&rig.tick(vec![]), DYN_DEST).len();
            told.extend((words > 0).then_some(own));
        }
        assert_eq!(
            (wished, told),
            (once_since(slow, begins, 20), once_since(slow, moved, 8)),
            "[G-BEAT 5] (a), (b), a tick covers {slow} periods"
        );
    }
}
