//! ★ F8-4, THE MINT OF A LIFE (ruling PH63; the step 1 plan's §3.93 item 4): G-MINT-LIFE, G-MINT-WRAP, G-MINT-RANGES
//! and G-MINT-SIZE.
//!
//! A shard that starts again must never mint an id that an earlier life minted. **Example.** System 7's shard crashes
//! and starts again, and a player logs in there. The new player must not get the id of the pilot that flies in the
//! galaxy.

use super::*;

/// The draw of the first life (the rig's own, [`RIG_LIFE`]).
const FIRST_DRAW: u64 = 0x5eed_0000_0000_0000;

/// The draw of a second life of the same shard number (a restart).
const SECOND_DRAW: u64 = FIRST_DRAW ^ (1 << 40);

/// The seed of the tails' stream in the mints of these gates (a shard's `mint_seed`).
const TAIL_SEED: u64 = 1;

/// The players' ids that one life of a shard of `kind` mints for two logins (the sessions 11 and 12), with the draw
/// `draw`.
fn ids_of_a_life(kind: NodeKind, draw: u64) -> (EntityId, EntityId) {
    let mut rig = Rig::with_life(config(), kind, LifeDraw(draw));
    rig.grant_realm();
    let _ = rig.attach_request(SessionId(11), GATEWAY);
    let _ = rig.attach_request(SessionId(12), GATEWAY);
    let dots = rig.world.resource::<Dots>();
    (dots.0[&SessionId(11)].entity, dots.0[&SessionId(12)].entity)
}

/// The first `count` ids that a mint of the draw `draw` gives the shard `node`.
fn first_ids(draw: u64, node: NodeId, count: usize) -> Vec<EntityId> {
    let mut mint = EntityMint::new(LifeDraw(draw), TAIL_SEED);
    (0..count).map(|_| mint_entity(&mut mint, node)).collect()
}

/// ★ G-MINT-LIFE (§3.93 item 4; HR4: two shard kinds): a new life of a shard mints no id of an earlier life, and one
/// draw mints the same ids (the mint reads the draw and the count, never a clock).
#[test]
fn g_mint_life_a_new_life_mints_no_id_of_an_earlier_life() {
    for kind in [system_kind(), planet_kind()] {
        let (e1, e2) = ids_of_a_life(kind, FIRST_DRAW);
        let (f1, f2) = ids_of_a_life(kind, SECOND_DRAW);
        let all = [e1, e2, f1, f2];
        let different: BTreeSet<EntityId> = all.iter().copied().collect();
        assert_eq!(
            different.len(),
            4,
            "[G-MINT-LIFE] {kind:?}: the second life minted an id of the first life: {all:?}"
        );
        for id in all {
            assert_eq!(
                id.kind_tag(),
                EntityKind::Player as u8,
                "[G-MINT-LIFE] a player's id: {id}"
            );
            assert_eq!(
                u64::from(id.mint_shard()),
                SHARD.0,
                "[G-MINT-LIFE] the shard's number: {id}"
            );
        }
        assert_eq!(
            ids_of_a_life(kind, FIRST_DRAW),
            (e1, e2),
            "[G-MINT-LIFE] the same draw mints the same ids"
        );
    }
}

/// ★ G-MINT-WRAP (§3.93 item 4): the mint of the draw 2^64 − 2 mints three ids with no stop: the seqs 2^64 − 2,
/// 2^64 − 1 and 0.
#[test]
fn g_mint_wrap_the_mint_wraps_at_2_64_without_a_stop() {
    let ids = first_ids(u64::MAX - 1, SHARD, 3);
    assert_eq!(
        ids.iter().map(|id| id.seq()).collect::<Vec<u64>>(),
        vec![u64::MAX - 1, u64::MAX, 0],
        "[G-MINT-WRAP] the seqs"
    );
    assert_eq!(
        ids.iter().copied().collect::<BTreeSet<EntityId>>().len(),
        3,
        "[G-MINT-WRAP] three different ids"
    );
}

/// ★ G-MINT-RANGES (§3.93 item 4): two lives meet only where their ranges of counts meet. Draws 2^63 apart: no count
/// and no id in common. Draws 5 000 apart: exactly 5 000 counts in common, and no id in common (at a count in common
/// the two tails come from two places of the seed's stream).
#[test]
fn g_mint_ranges_two_lives_meet_only_within_their_counts() {
    const COUNT: usize = 10_000;
    let counts = |ids: &[EntityId]| ids.iter().map(|id| id.seq()).collect::<BTreeSet<u64>>();
    let first = first_ids(FIRST_DRAW, SHARD, COUNT);
    let far = first_ids(FIRST_DRAW ^ (1 << 63), SHARD, COUNT);
    let near = first_ids(FIRST_DRAW + 5_000, SHARD, COUNT);
    let far_ids: BTreeSet<EntityId> = first.iter().chain(&far).copied().collect();
    assert_eq!(
        far_ids.len(),
        2 * COUNT,
        "[G-MINT-RANGES] draws 2^63 apart: 20 000 different ids"
    );
    let first_ids_set: BTreeSet<EntityId> = first.iter().copied().collect();
    let near_ids: BTreeSet<EntityId> = near.iter().copied().collect();
    assert_eq!(
        (
            counts(&first).intersection(&counts(&near)).count(),
            first_ids_set.intersection(&near_ids).count(),
        ),
        (5_000, 0),
        "[G-MINT-RANGES] draws 5 000 apart: the counts and the ids in common"
    );
}

/// ★ G-MINT-SIZE (§3.93 item 4, a reading): the size of a player's id on the wire does not depend on the draw. Its
/// varint holds the shard's number in its high bits: 13 bytes at the shard number 3, 14 bytes at the number 1 000.
#[test]
fn g_mint_size_the_draw_does_not_change_an_ids_size() {
    let size = |draw: u64, node: u64| {
        let id = first_ids(draw, NodeId(node), 1)[0];
        postcard::to_allocvec(&id).expect("an id encodes").len()
    };
    assert_eq!(
        [
            size(0, 3),
            size(u64::MAX - 1, 3),
            size(0, 1_000),
            size(u64::MAX - 1, 1_000)
        ],
        [13, 13, 14, 14],
        "[G-MINT-SIZE] the bytes of a player's id at the draws 0 and 2^64 − 2, at the shard numbers 3 and 1 000"
    );
}
