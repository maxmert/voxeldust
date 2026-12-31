//! ★ A BEAT IS A BEAT OF THE COMPUTER'S OWN TIME (F8-17b, rule (m); ruling PH83; the step 1 plan's §3.128): G-BEAT 2 and 3, the shard's part. The
//! function itself has G-BEAT 1 (`runtime.rs`), and the gateway's words have G-BEAT 4.
//!
//! What a realm says once in a beat counts for some beats at another computer, and that one counts the time that passes there. A computer that is too
//! slow takes one tick in ten periods. Before, a beat was ten of its ticks, so each of its words came once in a hundred periods.

use super::*;
use crate::stub::pause::{PauseMark, RealmPause};

/// One beat, in periods.
const BEAT: u64 = 10;
/// How many periods each story lasts, and the first one that counts: the words of the beginning go at once.
const PERIODS: u64 = 600;
const FIRST: u64 = 30;
const CHILD: RealmId = RealmId::Area(99);

/// The realm `OTHER_REALM` of `kind` under System 7: it holds its lease, it knows its parent's computer and its child's, and a player stands beside the
/// child.
fn a_realm_between_two(kind: NodeKind) -> Rig {
    let config = StubConfig {
        realm: OTHER_REALM,
        held_realms: StubConfig::single_realm(OTHER_REALM),
        frame: frame_of(OTHER_REALM),
        own_coord: child_coord_of(OWN_REALM, OTHER_REALM),
        realm_recheck_interval: BEAT,
        lease_renew_interval_ticks: BEAT,
        ..config()
    };
    let mut rig = Rig::with_config_and_kind(config, kind);
    grant_realm_for(&mut rig, OTHER_REALM);
    let child_frame = FrameRef::AreaLocal {
        planet_seed: 42,
        area_seed: 99,
    };
    let own = region_framed(
        OTHER_REALM,
        Some(ROOT_REALM),
        DVec3::ZERO,
        100_000.0,
        frame_of(OTHER_REALM),
    );
    let regions = vec![
        region(ROOT_REALM, None, DVec3::ZERO, 1.0e9),
        own,
        aoi_child_framed(CHILD, Some(OTHER_REALM), child_frame, 0),
    ];
    plant_aoi(&mut rig, regions);
    rig.world.insert_resource(ParentRealmNode(Some(ANCESTOR)));
    let mut children = rig.world.resource_mut::<ChildRealmNodes>();
    children.0.insert(CHILD, DEST_OWNER);
    insert_owned_dot(&mut rig, SESSION, player(7), DVec3::X * 500.0);
    rig
}

/// The words that go once in a beat.
const WORDS: [&str; 7] = [
    "it renews its lease",
    "it reads its own head",
    "it reads the head of its parent",
    "it reads the head of its child",
    "it says that somebody is in it",
    "it tells its child that somebody looks",
    "it wants its child",
];

/// Which of [`WORDS`] a word of the realm is.
fn which(word: &InterShardFlow) -> Option<&'static str> {
    let [own, parent, child] = [OTHER_REALM, OWN_REALM, CHILD].map(DirectoryKey::Realm);
    let n = match word {
        InterShardFlow::Directory(DirectoryOp::LeaseRenew { key, .. }) if *key == own => 0,
        InterShardFlow::Directory(DirectoryOp::HeadRead { key }) if *key == own => 1,
        InterShardFlow::Directory(DirectoryOp::HeadRead { key }) if *key == parent => 2,
        InterShardFlow::Directory(DirectoryOp::HeadRead { key }) if *key == child => 3,
        InterShardFlow::ChildLive(_) => 4,
        InterShardFlow::RealmInterest(_) => 5,
        InterShardFlow::RealmDemand(said) if said.child.lowered() == CHILD => 6,
        _ => return None,
    };
    Some(WORDS[n])
}

/// The clock of the tick `n` of a computer whose ticks cover `slow` periods each. Returns its own time in it.
fn at_tick(world: &mut World, n: u64, slow: u64) -> u64 {
    let mut clock = world.resource_mut::<ClockSample>();
    clock.local_tick = vd_core::TickId(1 + n);
    clock.universe_tick = UniverseTick(100 + n * slow);
    (clock.passed, clock.elapsed) = (slow, slow);
    clock.hung = n * (slow - 1);
    clock.own_time().0
}

/// The moments of its own time at which a computer whose ticks cover `slow` periods says a word that goes once in a beat: each tick among whose periods
/// one is a multiple of the beat.
fn once_a_beat(slow: u64) -> Vec<u64> {
    let ticks = (0..PERIODS / slow).map(|n| 1 + n * slow);
    let has_a_beat =
        |own: &u64| (own.saturating_sub(slow) + 1..=*own).any(|p| p.is_multiple_of(BEAT));
    ticks
        .filter(|own| *own >= FIRST)
        .filter(has_a_beat)
        .collect()
}

/// ★ G-BEAT 2, on two shard kinds (HR4; written before its run). A realm with its parent, its child and a player: where one tick of its computer covers 1, 3,
/// 7, 10 and 25 periods, each of [`WORDS`] goes in each tick that has a beat among its periods, and in no other one.
///
/// PREDICTED on the text before: FAILS at 3 periods (each word goes in each tenth tick, so once in 30 periods).
///
/// **Example.** The galaxy's computer takes half a second for a tick. It renews its lease in each tick. Before, it renewed once in five seconds, and a lease
/// lives for two, so the galaxy stood still in each beat until the answer came.
#[test]
fn g_beat_2_a_slow_computer_says_each_word_once_in_a_beat_of_time() {
    for slow in [1, 3, 7, 10, 25] {
        let runs = [system_kind(), planet_kind()].map(|kind| {
            let mut rig = a_realm_between_two(kind);
            let mut said: BTreeMap<&str, Vec<u64>> = WORDS.map(|word| (word, vec![])).into();
            for n in 0..PERIODS / slow {
                let own = at_tick(&mut rig.world, n, slow);
                let sent = rig.tick(vec![]);
                let words = sent.iter().map(|(_, _, bytes)| bytes);
                let words = words.filter_map(|b| postcard::from_bytes::<InterShardFlow>(b).ok());
                let words: BTreeSet<&str> = words.filter_map(|word| which(&word)).collect();
                for word in words.into_iter().filter(|_| own >= FIRST) {
                    said.get_mut(word).expect("a word of the list").push(own);
                }
            }
            said
        });
        assert_eq!(runs[0], runs[1], "G-IDENTICAL");
        let required = WORDS.map(|word| (word, once_a_beat(slow)));
        let [said, _] = runs;
        assert_eq!(
            said,
            BTreeMap::from(required),
            "[G-BEAT 2] a tick covers {slow} periods"
        );
    }
}

/// ★ G-BEAT 2 (b), on two shard kinds (HR4; written before its run). A pause stopped the copy of a player, and nobody answered yet where the player's record is. Where one
/// tick of the computer covers 1, 3 and 10 periods, the copy asks once in each beat of time: in a realm that has its lease again, and in one that another computer took.
///
/// PREDICTED on the text before: FAILS at 3 periods.
///
/// **Example.** The cable of a planet's computer was out for ten seconds, and behind the heal the computer has much to do. A player who stood still asks in each
/// half second until the orchestrator says where they are. Before, they asked once in five seconds.
#[test]
fn g_beat_2_b_a_paused_copy_asks_once_in_a_beat_of_time() {
    let copy = EntityId(0xC0);
    let key = DirectoryKey::Entity(copy);
    let asks = InterShardFlow::Directory(DirectoryOp::HeadRead { key });
    for (slow, is_taken) in [1, 3, 10]
        .into_iter()
        .flat_map(|slow| [(slow, false), (slow, true)])
    {
        let runs = [system_kind(), planet_kind()].map(|kind| {
            let mut rig = a_realm_between_two(kind);
            let mut pause = rig.world.resource_mut::<RealmPause>();
            pause.copies.extend((!is_taken).then_some(copy));
            pause.asking.extend(is_taken.then_some(key));
            pause.mark = is_taken.then_some(PauseMark {
                fence: Fence(1),
                since: vd_core::TickId(1),
                released: true,
            });
            let mut lease = rig.world.resource_mut::<RealmAuthority>();
            lease.0 = lease.0.filter(|_| !is_taken);
            let mut asked = Vec::new();
            for n in 0..PERIODS / slow {
                let own = at_tick(&mut rig.world, n, slow);
                let goes = to_orch(&rig.tick(vec![])).contains(&asks);
                asked.extend((goes & (own >= FIRST)).then_some(own));
            }
            asked
        });
        assert_eq!(runs[0], runs[1], "G-IDENTICAL");
        assert_eq!(
            runs[0],
            once_a_beat(slow),
            "[G-BEAT 2 (b)] a tick covers {slow} periods; another computer took the realm: {is_taken}"
        );
    }
}
