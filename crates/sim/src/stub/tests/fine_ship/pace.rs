//! ★ THE PACES OF THE GROUND (F8-17a, ruling PH83; the step 1 plan's §3.127, rule (e); written before its run): a pace is
//! so much a second, however often the realm's computer ticks.

use super::*;

/// The gateways of a crowd: one lane takes two and a half megabytes a tick, and the realm sends more.
pub(super) const GATEWAYS: [NodeId; 4] = [GATEWAY, OTHER_GATEWAY, NodeId(22), NodeId(23)];

/// How many bytes of the ground went to these gateways in a tick.
pub(super) fn bytes_to(out: &Sent, gateways: &[NodeId]) -> usize {
    let realm = BulkAudience::Realm(config().realm);
    let to = gateways
        .iter()
        .flat_map(|gateway| bulks_to(out, *gateway, &realm));
    to.map(|part| part.len()).sum()
}

/// How many bytes go out in a second from a computer that ticks `hz` times: to one view over ten heavy tiles; and to
/// forty-eight views behind four gateways, each over five heavy tiles of its own (counted over half a second).
fn a_second(kind: NodeKind, hz: u64) -> [usize; 2] {
    let goes = |views: u32, tiles: u32, gateways: &[NodeId], ticks: u64| {
        let shared = Shared::holding(0..views * tiles);
        {
            let mut world = shared.world();
            world.heavy.extend(0..views * tiles);
            world.long = tiles;
        }
        let mut rig = shared.rig_at(kind, hz);
        let over: Vec<(NodeId, Vec<u32>)> = gateways
            .iter()
            .enumerate()
            .map(|(g, gateway)| {
                let mine = (0..views).filter(|k| *k as usize % gateways.len() == g);
                (*gateway, mine.map(|k| LONG_FROM + k * tiles).collect())
            })
            .collect();
        let mut sent = 0;
        run_by(&mut rig, (1, ticks), &over, &mut |_, out| {
            sent += bytes_to(&out, gateways)
        });
        sent
    };
    [
        goes(1, 10, &GATEWAYS[..1], hz),
        2 * goes(48, 5, &GATEWAYS, hz / 2),
    ]
}

/// ★ G-LET-GO-ONCE: A NEW PLACE ASKS ONCE FOR EACH OLDER PLACE WHETHER THE GATEWAY HOLDS IT, AND NOT FOR EACH OF ITS TILES. Twelve views of
/// one gateway begin one tick after the other, each one over the hundred tiles from its own on. So a new place has ninety-nine tiles that
/// the place before it names too. A view asks three times: for its reader, for its own place (which did not begin), and for the one before.
///
/// Then the sessions look away for so long that the gateway can have let all of this go, and one looks again, over the same ground but for
/// one tile. Now no older place keeps a tile. The new place asks each of them once, and so does the oldest view, which leaves in that tick. The
/// new view gets all of its hundred tiles again.
///
/// **Example.** A pilot flies at 1 km/s, and the next cell of the valley has nearly the tiles of the one before. Before, the planet's computer
/// asked for each of these tiles again whether the gateway holds the last cell. With a hundred and sixty pilots that took 44 % of its ticks.
///
/// PREDICTED: PASSES; and FAILS on the text before with a hundred questions a view, and with two thousand for the last one.
#[test]
fn g_let_go_once_a_new_place_asks_once_for_each_older_one() {
    const TILES: u32 = 100;
    for kind in [system_kind(), planet_kind()] {
        let shared = Shared::holding(0..2 * TILES);
        shared.world().long = TILES;
        let mut rig = shared.rig(kind);
        let mut got = BTreeSet::new();
        let asked: [usize; 12] = std::array::from_fn(|x| {
            let t = x as u64 + 1;
            rig.set_local_tick(t);
            ASKED_HOLDS.take();
            let out = rig.tick(says(GATEWAY, (t, 1), &[LONG_FROM + x as u32]));
            let asked = ASKED_HOLDS.take();
            got.extend(told(&out, GATEWAY));
            asked
        });
        assert_eq!(asked[1..], [3; 11], "[G-LET-GO-ONCE] {asked:?}");
        assert_eq!(
            got.len(),
            6 * (TILES as usize + 11),
            "each view gets its new tile"
        );
        let t = 12 + kept() + 1;
        rig.set_local_tick(t);
        rig.tick(says(GATEWAY, (t, 1), &[]));
        rig.set_local_tick(t + 1);
        ASKED_HOLDS.take();
        let again = rig.tick(says(GATEWAY, (t + 1, 1), &[LONG_FROM + 12]));
        let asked = ASKED_HOLDS.take();
        assert!(asked <= 2 * 13, "[G-LET-GO-ONCE] nothing is held: {asked}");
        assert_eq!(
            told(&again, GATEWAY).len(),
            6 * TILES as usize,
            "all of it goes again"
        );
    }
}

/// ★ G-PACE-SECOND: A COMPUTER THAT TICKS FIFTY TIMES A SECOND SENDS AS MUCH IN A SECOND AS ONE THAT TICKS TWENTY TIMES, to
/// one view and to a crowd, on two shard kinds. What goes is the pace, and more by less than one message a tick.
///
/// **Example.** The cloud's computers tick twenty times a second and a player's own cluster fifty times. A pilot who lands
/// on the home planet gets the valley as fast from the one as from the other.
///
/// PREDICTED on the text before: FAILS at fifty ticks (two and a half times the pace of the view).
#[test]
fn g_pace_second_a_pace_is_so_much_a_second() {
    for hz in [20, 50] {
        let [view, crowd] = a_second(system_kind(), hz);
        for (sent, pace) in [(view, FINE_BYTES_PER_S), (crowd, GROUND_BYTES_PER_S)] {
            let most = pace + hz as usize * LARGE;
            assert!(
                (pace..most).contains(&sent),
                "[G-PACE-SECOND] {hz} Hz: {sent} of {pace}"
            );
        }
        assert_eq!(
            a_second(planet_kind(), hz),
            [view, crowd],
            "G-IDENTICAL, {hz} Hz"
        );
    }
}
