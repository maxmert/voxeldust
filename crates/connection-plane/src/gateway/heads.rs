//! WHICH COMPUTER SERVES A REALM, as this gateway heard it (the physics track's F8-16a, ruling PH83; the step 1 plan's
//! §3.124 item 3b): one book for the whole gateway.
//!
//! Owns: for each realm that somebody here names (a chain, a subscription, a drawn ground), the computer that holds the
//! realm, and the fence at which it holds it.
//!
//! Does NOT own: the decision, which is the directory's. The directory gives a realm to a computer, each time at a newer
//! fence, and no fence of a realm ever comes again (F7-3). So ★ OF TWO WORDS THE ONE AT THE NEWER FENCE IS TRUE, whichever
//! way and however late they come. The directory's answer says a fence, and so does each computer that serves a player of
//! this gateway, of itself.
//!
//! **Example.** The computer of System 7 dies, and another one takes the star system over. A walker's figure went with the
//! dead one, and the walker's session goes on. A pilot flies into System 7 now. Before, the walker's session said at each
//! tick that System 7 is on the dead computer, and the pilot's sky stood still for as long as the walker stayed.

use std::collections::BTreeMap;

use vd_core::pose::RealmId;
use vd_core::{Fence, NodeId};

/// Who holds a realm, and at which fence.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Head {
    node: NodeId,
    fence: Fence,
}

/// ★ THE BOOK (see the module's head).
#[derive(Debug, Default)]
pub(crate) struct RealmHeads {
    heads: BTreeMap<RealmId, Head>,
}

impl RealmHeads {
    /// `node` holds `realm` at `fence`: a word of the directory, or of that computer about itself.
    pub(crate) fn holds(&mut self, realm: RealmId, node: NodeId, fence: Fence) {
        let said = Head { node, fence };
        let held = self.heads.entry(realm).or_insert(said);
        if !fence.is_stale_against(held.fence) {
            *held = said;
        }
    }

    /// `node` serves `realm`, by a word that says no fence (the orchestrator's note about a hull names its new parent's
    /// computer): it fills a hole, and each word with a fence takes its place.
    pub(crate) fn serves(&mut self, realm: RealmId, node: NodeId) {
        let said = Head {
            node,
            fence: Fence::GENESIS,
        };
        self.heads.entry(realm).or_insert(said);
    }

    /// The computer that serves `realm`, where somebody said it.
    #[must_use]
    pub(crate) fn of(&self, realm: RealmId) -> Option<NodeId> {
        self.heads.get(&realm).map(|head| head.node)
    }

    /// Let go of each realm that `is_named` does not name.
    pub(crate) fn retain(&mut self, is_named: impl Fn(RealmId) -> bool) {
        self.heads.retain(|realm, _| is_named(*realm));
    }
}

/// What the tests ask of the book, and how they write it.
#[cfg(test)]
impl RealmHeads {
    /// The directory gives `realm` to `node`: at a newer fence than any before.
    pub(crate) fn is_given(&mut self, realm: RealmId, node: NodeId) {
        let before = self.heads.get(&realm);
        let fence = before.map_or(Fence::GENESIS, |head| head.fence).next();
        self.holds(realm, node, fence);
    }

    /// Each realm of the book with its computer.
    pub(crate) fn all(&self) -> Vec<(RealmId, NodeId)> {
        let heads = self.heads.iter();
        heads.map(|(realm, head)| (*realm, head.node)).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const NEAR: RealmId = RealmId::System(7);
    const FAR: RealmId = RealmId::System(8);
    const DEAD: NodeId = NodeId(1);
    const LIVES: NodeId = NodeId(2);

    /// ★ G-NEWEST-FENCE (F8-16a, ruling PH83; the step 1 plan's §3.124 item 3b): of two words about a realm the one at the
    /// newer fence is true, in whatever order they come and however often the older one comes again.
    #[test]
    fn g_newest_fence_of_two_computers_the_one_at_the_newer_fence_serves_the_realm() {
        let mut heads = RealmHeads::default();
        assert_eq!(heads.of(NEAR), None);
        heads.holds(NEAR, DEAD, Fence(3));
        heads.holds(NEAR, LIVES, Fence(4));
        heads.holds(NEAR, DEAD, Fence(3));
        assert_eq!(heads.of(NEAR), Some(LIVES));
        // The other way round.
        heads.holds(FAR, LIVES, Fence(4));
        heads.holds(FAR, DEAD, Fence(3));
        assert_eq!(heads.of(FAR), Some(LIVES));
        heads.retain(|realm| realm == FAR);
        assert_eq!(heads.all(), [(FAR, LIVES)]);
    }

    /// A note says no fence: it fills a hole, it takes nobody's place, and each word with a fence takes its place.
    #[test]
    fn a_note_with_no_fence_only_fills_a_hole() {
        let mut heads = RealmHeads::default();
        heads.serves(NEAR, DEAD);
        assert_eq!(heads.of(NEAR), Some(DEAD));
        heads.holds(NEAR, LIVES, Fence::GENESIS);
        assert_eq!(heads.of(NEAR), Some(LIVES));
        heads.serves(NEAR, DEAD);
        assert_eq!(heads.of(NEAR), Some(LIVES));
    }
}
