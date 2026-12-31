//! ★ THE REALMS IN RANGE, AS THE AUTHOR OF A WINDOW SAYS THEM (SL7; kept apart by the physics track's F8-15e, ruling
//! PH83; the step 1 plan's §3.123 item 3 (d); its words are those of F8-17b, stage S4t, §3.128).
//!
//! An author judges which of its children the lookers of a window can see. A picture draws the look of a realm that the
//! list names; and of the children that stand still, it holds the named ones alone.
//!
//! - ★ THE LIST COMES WHOLE ONCE, AND THEN WHAT CHANGES IN IT. Each word acts at once: who came is in, and who left is
//!   out. A word that names nobody says that the whole list comes now, and the author's end word says that this was all.
//!   Whoever was not named between the two has left.
//! - ★ "NO LIST CAME YET" AND "A LIST THAT NAMES NOBODY" ARE TWO THINGS. Before the first word each still child stands
//!   in the picture; a list that names nobody leaves none of them.
//! - ★ A WORD THAT NEVER CAME IS PUT RIGHT BY THE NUMBER OF THE LIST ([`ListDigest`]). The gateway says the number twice
//!   a second, and an author that told another list says the whole again. (Before, each keep-alive brought the whole list,
//!   and a realm that three lists in a row did not name had left.)
//!
//! **Example.** A ship flies out of a pilot's range while the star system's computer starts again under its own number.
//! The new life of that computer does not know that the ship was ever in range, so it never says that the ship left. But
//! the gateway says the number of its list, and the new life never told such a list. So the whole list comes, and the
//! ship leaves the pilot's picture.
//!
//! Owns: the list of one window, and its number. Does NOT own: the judging, which is the author's alone, and what a
//! picture does with it ([`crate::window`], [`crate::still`]).

use std::collections::BTreeSet;

use vd_core::pose::RealmId;
use vd_wire::held::{ListDigest, ListEntry};

/// The realms in range of one window.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct InRange {
    /// None before the first word.
    named: Option<BTreeSet<RealmId>>,
    digest: ListDigest,
    /// While the whole list comes: whom of the list no word named yet.
    unsaid: BTreeSet<RealmId>,
    /// Whether a whole list came to its end.
    is_whole: bool,
}

/// No list came yet, where a test asks for one.
#[cfg(test)]
pub(crate) static OPEN: InRange = InRange {
    named: None,
    digest: ListDigest::NOBODY,
    unsaid: BTreeSet::new(),
    is_whole: false,
};

impl InRange {
    /// Hear one word of the author: the realms that `came` into the range and the ones that `left` it. A word that names nobody
    /// says that the whole list comes now. Whether the list changed.
    pub fn hear(&mut self, came: &[RealmId], left: &[RealmId]) -> bool {
        let mut is_news = self.named.is_none();
        let named = self.named.get_or_insert_default();
        if came.is_empty() & left.is_empty() {
            self.unsaid.clone_from(named);
        }
        for realm in left.iter().filter(|realm| named.remove(realm)) {
            self.digest.goes(ListEntry::name(*realm));
            is_news = true;
        }
        for realm in came.iter().filter(|realm| named.insert(**realm)) {
            self.digest.comes(ListEntry::name(*realm));
            is_news = true;
        }
        let said = came.iter().chain(left);
        said.for_each(|realm| _ = self.unsaid.remove(realm));
        is_news
    }

    /// The author says that this was the whole list. Whoever it did not name leaves the list now.
    pub fn ends(&mut self) -> BTreeSet<RealmId> {
        self.is_whole = true;
        let left = std::mem::take(&mut self.unsaid);
        for realm in &left {
            self.digest.goes(ListEntry::name(*realm));
        }
        if let Some(named) = &mut self.named {
            named.retain(|realm| !left.contains(realm));
        }
        left
    }

    /// The number of the list, as the gateway says it to the author. None before a whole list came.
    #[must_use]
    pub fn digest(&self) -> Option<ListDigest> {
        (self.is_whole & self.named.is_some()).then_some(self.digest)
    }

    /// Whether no list came yet.
    #[must_use]
    pub fn is_open(&self) -> bool {
        self.named.is_none()
    }

    /// Whether the list names `realm`.
    #[must_use]
    pub fn names(&self, realm: RealmId) -> bool {
        let named = self.named.as_ref();
        named.is_some_and(|named| named.contains(&realm))
    }

    /// Whether a child of the name `realm` that stands still is shown: the list names it, or no list came yet.
    #[must_use]
    pub fn lets_in(&self, realm: RealmId) -> bool {
        self.is_open() | self.names(realm)
    }

    /// Each realm of the list, in order.
    pub fn realms(&self) -> impl Iterator<Item = RealmId> + '_ {
        self.named.iter().flatten().copied()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const HOME: RealmId = RealmId::Planet(3);
    const MOON: RealmId = RealmId::Planet(31);
    const SHIP: RealmId = RealmId::Planet(9);

    fn list(range: &InRange) -> Vec<RealmId> {
        range.realms().collect()
    }

    /// The number of a list of `realms`.
    fn number(realms: &[RealmId]) -> Option<ListDigest> {
        Some(realms.iter().map(|realm| ListEntry::name(*realm)).collect())
    }

    #[test]
    fn a_list_says_who_came_and_who_left_and_whether_that_is_news() {
        let mut range = InRange::default();
        assert_eq!((range.is_open(), range.digest()), (true, None));
        assert!(!range.names(HOME));
        assert!(
            range.lets_in(HOME),
            "each still child, before the first word"
        );
        assert!(
            range.hear(&[], &[]),
            "the first list, of nobody yet, is news"
        );
        assert_eq!((range.is_open(), list(&range)), (false, vec![]));
        assert!(!range.lets_in(HOME));
        assert!(range.hear(&[MOON, HOME], &[]));
        assert_eq!(list(&range), [HOME, MOON]);
        assert_eq!(range.digest(), None, "nobody said that this was all");
        assert_eq!(range.ends().len(), 0);
        assert_eq!(range.digest(), number(&[HOME, MOON]));
        assert!(range.names(HOME) & !range.names(SHIP));
        assert!(
            !range.hear(&[HOME, MOON], &[SHIP]),
            "nobody new, nobody gone"
        );
        assert!(range.hear(&[SHIP], &[MOON]));
        assert_eq!(list(&range), [HOME, SHIP]);
        assert_eq!(range.digest(), number(&[SHIP, HOME]));
        // The end of an opening in a realm that says no list: each still child stays in.
        let mut unjudged = InRange::default();
        assert_eq!(unjudged.ends().len(), 0);
        assert_eq!((unjudged.is_open(), unjudged.digest()), (true, None));
    }

    /// ★ G-WHOLE, the gateway's half, for the names (F8-17b, stage S4t; ruling PH83; written before its run): between the two words of a whole list each word
    /// acts at once, and at the end whoever was not named has left. A word that is lost on the way does no harm that the next whole list does not put right,
    /// and nobody leaves the list for a moment who is in the whole one.
    ///
    /// **Example.** A ship left a pilot's range, and the word of that never came. The whole list comes, with a moon that is new. The moon is in at once, the
    /// home planet stays all the time, and the ship leaves at the end.
    #[test]
    fn g_whole_whoever_a_whole_list_does_not_name_leaves_at_its_end() {
        let mut range = InRange::default();
        range.hear(&[HOME, SHIP], &[]);
        range.ends();
        assert!(!range.hear(&[], &[]), "nobody is out at the beginning");
        assert_eq!(list(&range), [HOME, SHIP]);
        assert!(range.hear(&[HOME, MOON], &[]));
        assert_eq!(list(&range), [HOME, SHIP, MOON]);
        // (A change in the middle of a whole list is a change.)
        let other = RealmId::Planet(1);
        assert!(range.hear(&[other], &[]) & range.hear(&[], &[other]));
        assert_eq!(range.ends(), [SHIP].into());
        assert_eq!(
            (list(&range), range.digest()),
            (vec![HOME, MOON], number(&[HOME, MOON]))
        );
        // One that leaves in the middle, before the list named it, leaves once. (ADDED: an outside reader took that out, and each gate passed.)
        let mut leaves = InRange::default();
        leaves.hear(&[HOME, SHIP], &[]);
        leaves.hear(&[], &[]);
        assert!(leaves.hear(&[], &[SHIP]));
        assert!(!leaves.hear(&[HOME], &[]));
        assert_eq!((leaves.ends().len(), leaves.digest()), (0, number(&[HOME])));
        // Its end is lost, and a later whole list begins anew.
        range.hear(&[], &[]);
        range.hear(&[HOME], &[]);
        assert_eq!(range.digest(), number(&[HOME, MOON]));
        range.hear(&[], &[]);
        range.hear(&[MOON], &[]);
        assert_eq!((range.ends(), list(&range)), ([HOME].into(), vec![MOON]));
        // Its beginning is lost: its names are changes, and its end ends nothing.
        assert!(range.hear(&[MOON, HOME], &[]));
        assert_eq!((range.ends().len(), list(&range)), (0, vec![HOME, MOON]));
        // The same list again is no news, and a whole list can name nobody.
        assert!(!range.hear(&[], &[]) & !range.hear(&[HOME, MOON], &[]));
        assert_eq!(range.ends().len(), 0);
        range.hear(&[], &[]);
        assert_eq!(range.ends(), [HOME, MOON].into());
        assert_eq!(
            (range.is_open(), list(&range), range.digest()),
            (false, vec![], number(&[]))
        );
    }
}
