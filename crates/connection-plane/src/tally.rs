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

#[cfg(test)]
pub(crate) use counted::{made, take};

#[cfg(test)]
mod counted {
    use std::cell::RefCell;
    use std::collections::BTreeMap;

    thread_local! {
        static MADE: RefCell<BTreeMap<&'static str, u64>> = const { RefCell::new(BTreeMap::new()) };
    }

    /// `what` was made once more in this thread.
    pub(crate) fn made(what: &'static str) {
        MADE.with_borrow_mut(|all| *all.entry(what).or_default() += 1);
    }

    /// How often each thing was made in this thread since the last question.
    pub(crate) fn take() -> BTreeMap<&'static str, u64> {
        MADE.take()
    }
}
