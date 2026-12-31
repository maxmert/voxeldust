//! ★ WHICH LIST A GATEWAY HOLDS, IN ONE NUMBER (the physics track's F8-17b, rule (n), stage S4t; ruling PH83; the step 1 plan's §3.128).
//!
//! A realm says a list to a gateway: whom the lookers of a window have in range, or who stands still. It says the whole list once, and then
//! what changes in it. Twice a second the gateway says which list it holds
//! ([`crate::session_flow::GatewayToShard::WindowOpen`], `static_held`), and it says that by one number. The realm compares the number with
//! those of the lists that it told. So a quiet beat costs some bytes for each window, and a word that was lost is put right.
//!
//! ★ THE NUMBER OF A LIST IS THE SUM OF ONE NUMBER FOR EACH ENTRY. Who adds an entry adds its number, and who takes one away takes its
//! number away. Nobody goes through a list to know its number, and the order in which the entries came plays no part.
//!
//! ★ BOTH ENDS TAKE THE NUMBERS FROM HERE. With two spellings of one number each beat would bring the whole list again.
//!
//! **Example.** A thousand ships are parked at a port of the home planet, and a hundred pilots of one gateway fly there. The planet's
//! computer says the thousand rows once. Then the gateway says one number twice a second. A ship that lands costs one row, and the
//! number moves by the number of that row at both ends.

use crate::channels::RealmSnap;
use serde::Serialize;
use vd_core::UniverseTick;
use vd_core::digest::{FNV_OFFSET, fnv1a};
use vd_core::pose::{RealmId, StampedPose};
use vd_core::rng::SplitMix64;

/// One entry of a list, by its number.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ListEntry(u64);

impl ListEntry {
    /// A realm that is in range.
    #[must_use]
    pub fn name(realm: RealmId) -> ListEntry {
        ListEntry::of(&realm)
    }

    /// A child that stands still, at its place. The tick of the row plays no part: the child stands there at each tick.
    #[must_use]
    pub fn row(row: &RealmSnap) -> ListEntry {
        let pose = StampedPose {
            universe_tick: UniverseTick(0),
            ..row.pose
        };
        ListEntry::of(&RealmSnap { pose, ..*row })
    }

    /// The content digest of the entry's bytes, mixed. ★ THE MIX IS NEEDED FOR THE SUM: the last step of the digest is a product, so a
    /// sum of digests alone cannot tell the planets 1 and 4 from the planets 2 and 3.
    fn of(entry: &impl Serialize) -> ListEntry {
        let bytes = postcard::to_allocvec(entry).expect("closed wire types serialize infallibly");
        ListEntry(SplitMix64::new(fnv1a(FNV_OFFSET, &bytes)).next_u64())
    }
}

/// The number of one list.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ListDigest(u64);

impl ListDigest {
    /// The number of a list with nobody in it.
    pub const NOBODY: ListDigest = ListDigest(0);

    /// `entry` comes into the list. (Only where it was not in it.)
    pub fn comes(&mut self, entry: ListEntry) {
        self.0 = self.0.wrapping_add(entry.0);
    }

    /// `entry` goes from the list. (Only where it was in it.)
    pub fn goes(&mut self, entry: ListEntry) {
        self.0 = self.0.wrapping_sub(entry.0);
    }

    /// As a window says it.
    #[must_use]
    pub fn number(self) -> u64 {
        self.0
    }
}

impl FromIterator<ListEntry> for ListDigest {
    fn from_iter<I: IntoIterator<Item = ListEntry>>(entries: I) -> ListDigest {
        let entries = entries.into_iter();
        entries.fold(ListDigest::NOBODY, |mut digest, entry| {
            digest.comes(entry);
            digest
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::framing::{
        LIST_WORD_BYTES, NAMES_A_WORD, REALM_NAME_BYTES, REALM_ROW_BYTES, ROWS_A_WORD,
    };
    use crate::session_flow::{ShardToGateway, WindowId};
    use vd_core::glam::{DQuat, DVec3, I64Vec3};
    use vd_core::pose::{FrameRef, LatticePos};
    use vd_core::{EntityId, Fence};

    const SYSTEM: FrameRef = FrameRef::SystemSpace { system_seed: 7 };

    fn planets(seeds: &[u64]) -> ListDigest {
        let names = seeds
            .iter()
            .map(|seed| ListEntry::name(RealmId::Planet(*seed)));
        names.collect()
    }

    fn parked(planet: u64, x_m: f64, at: u64) -> RealmSnap {
        RealmSnap {
            realm: RealmId::Planet(planet),
            frame: FrameRef::PlanetCentered {
                planet_seed: planet,
            },
            pose: StampedPose::at_rest(SYSTEM, DVec3::new(x_m, 0.0, 0.0), UniverseTick(at)),
        }
    }

    /// ★ G-SET-DIGEST (F8-17b, stage S4t).
    #[test]
    fn a_list_has_one_number_whatever_the_order_and_another_list_has_another_one() {
        assert_eq!(planets(&[3, 1, 2]), planets(&[1, 2, 3]));
        assert_ne!(planets(&[1, 2]), planets(&[1, 2, 3]));
        assert_eq!(planets(&[]).number(), 0);
        // (The plain digests of 1 and 4 have the sum of those of 2 and 3.)
        let plain = |seed: u64| {
            let name = postcard::to_allocvec(&RealmId::Planet(seed)).expect("a name encodes");
            fnv1a(FNV_OFFSET, &name)
        };
        let sum = |a: u64, b: u64| plain(a).wrapping_add(plain(b));
        assert_eq!(sum(1, 4), sum(2, 3));
        assert_ne!(planets(&[1, 4]), planets(&[2, 3]));
    }

    #[test]
    fn an_entry_that_goes_takes_its_number_away() {
        let mut held = planets(&[1, 2, 3]);
        held.goes(ListEntry::name(RealmId::Planet(2)));
        assert_eq!(held, planets(&[1, 3]));
        held.comes(ListEntry::name(RealmId::Planet(2)));
        assert_eq!(held, planets(&[1, 2, 3]));
    }

    /// ★ NO WORD OF A LIST IS LONGER THAN ITS ROOM, whoever is in it (F8-17b, stage S4t): a row and a name fit theirs with each number at its longest, and so
    /// does the word of the most rows, and the one of the most names.
    #[test]
    fn the_longest_word_of_a_list_fits_its_room() {
        fn bytes(word: &impl Serialize) -> usize {
            postcard::to_allocvec(word).expect("encodes").len()
        }
        let name = RealmId::Ship(EntityId(u128::MAX));
        let frame = FrameRef::AreaLocal {
            planet_seed: u64::MAX,
            area_seed: u64::MAX,
        };
        let row = RealmSnap {
            realm: name,
            frame,
            pose: StampedPose {
                frame,
                pos: LatticePos::at(I64Vec3::MIN, DVec3::MAX),
                vel: DVec3::MAX,
                orient: DQuat::IDENTITY,
                universe_tick: UniverseTick(u64::MAX),
            },
        };
        assert!(bytes(&row) <= REALM_ROW_BYTES);
        assert!(bytes(&name) <= REALM_NAME_BYTES);
        let window = WindowId(u64::MAX);
        let rows = ShardToGateway::WindowStaticRows {
            realm_fence: Fence(u64::MAX),
            window,
            authored_at: UniverseTick(u64::MAX),
            rows: vec![row; ROWS_A_WORD],
        };
        assert!(bytes(&rows) <= LIST_WORD_BYTES);
        let names = ShardToGateway::WindowMembership {
            window,
            added: vec![name; NAMES_A_WORD],
            removed: Vec::new(),
        };
        assert!(bytes(&names) <= LIST_WORD_BYTES);
    }

    #[test]
    fn a_row_is_its_place_and_not_its_tick() {
        let row = parked(3, 40.0, 100);
        assert_eq!(ListEntry::row(&row), ListEntry::row(&parked(3, 40.0, 900)));
        assert_ne!(ListEntry::row(&row), ListEntry::row(&parked(3, 41.0, 100)));
        assert_ne!(ListEntry::row(&row), ListEntry::row(&parked(4, 40.0, 100)));
        assert_ne!(ListEntry::row(&row), ListEntry::name(RealmId::Planet(3)));
    }
}
