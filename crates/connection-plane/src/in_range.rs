//! ★ THE REALMS IN RANGE, AS THE AUTHOR OF A WINDOW SAYS THEM (SL7; kept apart by the physics track's F8-15e, ruling
//! PH83; the step 1 plan's §3.123 item 3 (d)).
//!
//! An author judges which of its children the lookers of a window can see, and it says who came into the range and who
//! left it. At each keep-alive it says the whole list again. A picture draws the look of a realm that the list names;
//! and of the children that stand still, it holds the named ones alone.
//!
//! - ★ "NO LIST CAME YET" AND "A LIST THAT NAMES NOBODY" ARE TWO THINGS. Before the first list each still child stands
//!   in the picture; a list that names nobody leaves none of them.
//! - ★ A WORD THAT NEVER CAME IS PUT RIGHT BY THE LISTS THAT COME AGAIN. A word of a change names only who is new, so a
//!   word that names a realm of the list, or nobody at all, is a whole list. A realm that three whole lists in a row do
//!   not name has left, whoever forgot to say so.
//!
//! **Example.** A ship flies out of a pilot's range while the star system's computer starts again under its own number.
//! The new life of that computer does not know that the ship was ever in range, so it never says that the ship left. A
//! second and a half later the third list without the ship is here, and the ship leaves the pilot's picture.
//!
//! Owns: the list of one window. Does NOT own: the judging, which is the author's alone, and what a picture does with
//! it ([`crate::window`], [`crate::still`]).

use std::collections::BTreeMap;

use vd_core::pose::RealmId;

/// How many whole lists in a row leave out a realm that has left: as many as the beats that a look lives
/// ([`crate::window::WindowTuning::look_ttl_ticks`]).
const LISTS_WITHOUT: u64 = 3;

/// The realms in range of one window.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct InRange {
    /// Each realm in range, with how many whole lists had come when it was named last. None before the first word.
    named: Option<BTreeMap<RealmId, u64>>,
    /// How many whole lists came.
    lists: u64,
}

impl InRange {
    /// Hear one word of the author: the realms that `came` into the range, or all of them, and the ones that `left` it.
    /// Whether the list changed.
    pub fn hear(&mut self, came: &[RealmId], left: &[RealmId]) -> bool {
        let is_first = self.named.is_none();
        let named = self.named.get_or_insert_default();
        let says_nobody = came.is_empty() & left.is_empty();
        let says_again = came.iter().any(|realm| named.contains_key(realm));
        self.lists += u64::from(says_nobody | says_again);
        let lists = self.lists;
        let went = left.iter().filter(|realm| named.remove(realm).is_some());
        let went = went.count();
        let joined = came.iter().filter(|r| named.insert(**r, lists).is_none());
        let joined = joined.count();
        let held = named.len();
        named.retain(|_, said| lists - *said < LISTS_WITHOUT);
        is_first | (went + joined > 0) | (named.len() < held)
    }

    /// Whether no list came yet.
    #[must_use]
    pub fn is_open(&self) -> bool {
        self.named.is_none()
    }

    /// Whether the list names `realm`.
    #[must_use]
    pub fn names(&self, realm: RealmId) -> bool {
        self.named
            .as_ref()
            .is_some_and(|named| named.contains_key(&realm))
    }

    /// Each realm of the list, in order.
    pub fn realms(&self) -> impl Iterator<Item = RealmId> + '_ {
        let named = self.named.iter();
        named.flat_map(|named| named.keys().copied())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const HOME: RealmId = RealmId::Planet(3);
    const MOON: RealmId = RealmId::Planet(31);
    const SHIP: RealmId = RealmId::Planet(9);

    fn list(range: &InRange) -> (bool, Vec<RealmId>) {
        (range.is_open(), range.realms().collect())
    }

    #[test]
    fn a_list_says_who_came_and_who_left_and_whether_that_is_news() {
        let mut range = InRange::default();
        assert_eq!(list(&range), (true, vec![]));
        assert!(!range.names(HOME));
        assert!(range.hear(&[], &[]), "the first list, of nobody, is news");
        assert_eq!(list(&range), (false, vec![]));
        assert!(!range.hear(&[], &[]));
        assert!(range.hear(&[MOON, HOME], &[]));
        assert_eq!(list(&range), (false, vec![HOME, MOON]));
        assert!(range.names(HOME) & !range.names(SHIP));
        assert!(
            !range.hear(&[HOME, MOON], &[SHIP]),
            "nobody new, nobody gone"
        );
        assert!(range.hear(&[SHIP], &[MOON]));
        assert_eq!(list(&range), (false, vec![HOME, SHIP]));
        assert!(!range.hear(&[HOME, SHIP], &[]));
        // The word that the ship left never comes: the third list without it says so.
        assert!(!range.hear(&[HOME], &[]));
        assert!(!range.hear(&[HOME], &[]));
        assert!(range.hear(&[HOME], &[]));
        assert_eq!(list(&range), (false, vec![HOME]));
    }
}
