//! ★ WHAT THE PASSES MAKE, COUNTED (the physics track's F8-15c, ruling PH83; the step 1 plan's §3.120 item 4): a gate
//! of the cost reads how often a tick makes a thing. A timing changes with the computer that it runs on; a count does
//! not.
//!
//! **Example.** Fifty players fly in one hull. One tick makes one catalog of the windows, one chain up from the hull,
//! one fold and one set of encoded rows. The gate fails where one of them is made fifty times.
//!
//! Outside this crate's own tests a count is nothing and costs nothing.

/// `what` was made once more.
#[cfg(not(test))]
pub(crate) fn made(_what: &'static str) {}

/// `_client` is told the picture of `_shadow`.
#[cfg(not(test))]
pub(crate) fn tells(_client: vd_core::NodeId, _shadow: &crate::window::ShadowScene) {}

#[cfg(test)]
pub(crate) use counted::{RESTS, Words, made, take, take_told, tells, uncounted};

#[cfg(test)]
mod counted {
    use std::cell::{Cell, RefCell};
    use std::collections::BTreeMap;

    use vd_core::pose::RealmId;
    use vd_core::{NodeId, UniverseTick};

    use crate::window::ShadowScene;

    /// By which words a client was told a picture: the realm in whose frame it stands, the authors of the way up that it is made of, the picture's tick, and the tick of
    /// the word that each realm in it stands by.
    #[derive(Clone, Debug)]
    pub(crate) struct Words {
        pub origin: Option<RealmId>,
        pub way: Vec<RealmId>,
        pub at: UniverseTick,
        pub said: BTreeMap<RealmId, UniverseTick>,
    }

    thread_local! {
        static MADE: RefCell<BTreeMap<&'static str, u64>> = const { RefCell::new(BTreeMap::new()) };
        static TOLD: RefCell<BTreeMap<NodeId, Vec<Words>>> = const { RefCell::new(BTreeMap::new()) };
        /// Whether this thread keeps no picture's words: a reading of the cost must not count this record of the tests.
        pub(crate) static RESTS: Cell<bool> = const { Cell::new(false) };
    }

    /// `client` is told the picture of `shadow` in this thread.
    pub(crate) fn tells(client: NodeId, shadow: &ShadowScene) {
        let fold = shadow.fold.iter().filter(|_| !RESTS.get());
        let words = fold.map(|fold| {
            let own = shadow
                .origin
                .into_iter()
                .zip(fold.chain_said.iter().copied());
            let drawn = fold.rows.iter().map(|row| (row.realm, row.said));
            Words {
                origin: shadow.origin,
                way: shadow.chain_authors.to_vec(),
                at: fold.at,
                said: own.chain(drawn).collect(),
            }
        });
        TOLD.with_borrow_mut(|all| all.entry(client).or_default().extend(words));
    }

    /// The pictures that each client was told in this thread since the last question, in their order.
    pub(crate) fn take_told() -> BTreeMap<NodeId, Vec<Words>> {
        TOLD.take()
    }

    /// `what` was made once more in this thread.
    pub(crate) fn made(what: &'static str) {
        MADE.with_borrow_mut(|all| *all.entry(what).or_default() += 1);
    }

    /// How often each thing was made in this thread since the last question.
    pub(crate) fn take() -> BTreeMap<&'static str, u64> {
        MADE.take()
    }

    /// What `asks` says; and nothing that it makes counts.
    pub(crate) fn uncounted<T>(asks: impl FnOnce() -> T) -> T {
        let before = MADE.take();
        let said = asks();
        MADE.replace(before);
        said
    }
}
