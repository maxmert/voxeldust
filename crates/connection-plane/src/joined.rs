//! ★ WHAT TWO LISTS HAVE IN COMMON, BY THE STEPS OF THE SHORTER ONE (the physics track's F8-17b, ruling PH83; the step 1 plan's §3.128, rule (q)).
//!
//! The gateway holds its lists in the order of the realms: the children of a realm that move, the ones that stand still, whom a player has in range, the rows of a picture. One of
//! two such lists is often far longer than the other one, and a player's picture must not cost what the other players see.
//!
//! **Example.** System 7's level names the thousand ships of all pilots of this gateway. A pilot has twenty ships in range. The picture of that pilot costs some twenty
//! short searches, and not one step for each of the thousand ships.

use vd_core::pose::RealmId;
use vd_wire::channels::RealmSnap;

/// The first one of `count` in their order that does not come before; `count` where each one does. The step that finds it doubles, and then it is searched for in the last one.
/// So one that stands near is found in a step or two, and a short list jumps over thousands of a long one.
pub(crate) fn first_behind(count: usize, is_before: &dyn Fn(usize) -> bool) -> usize {
    let mut step = 1;
    while (step <= count) && is_before(step - 1) {
        step *= 2;
    }
    let (mut from, mut to) = (step / 2, (step - 1).min(count));
    while from < to {
        let middle = usize::midpoint(from, to);
        if is_before(middle) {
            from = middle + 1;
        } else {
            to = middle;
        }
    }
    from
}

/// What stands of `rows` from `realm` on.
pub(crate) fn rows_from(rows: &[RealmSnap], realm: RealmId) -> &[RealmSnap] {
    let is_before = |i: usize| rows[i].realm < realm;
    &rows[first_behind(rows.len(), &is_before)..]
}

/// A list in the order of the realms: how many it has, and which one stands at a place.
#[derive(Clone, Copy)]
pub(crate) struct Listed<'a> {
    pub(crate) count: usize,
    pub(crate) at: &'a dyn Fn(usize) -> RealmId,
}

/// The places in `one` of the realms that stand in `other` too, in order.
pub(crate) fn places_in_both(one: Listed<'_>, other: Listed<'_>) -> Vec<usize> {
    let is_the_short_one = one.count <= other.count;
    let (short, long) = if is_the_short_one {
        (one, other)
    } else {
        (other, one)
    };
    let mut from = 0;
    let both = (0..short.count).filter_map(|place| {
        let realm = (short.at)(place);
        from += first_behind(long.count - from, &|k| (long.at)(from + k) < realm);
        let is_there = (from < long.count) && ((long.at)(from) == realm);
        let place = if is_the_short_one { place } else { from };
        is_there.then_some(place)
    });
    both.collect()
}

/// Each realm that stands in both lists, in order.
pub(crate) fn in_both(one: Listed<'_>, other: Listed<'_>) -> Vec<RealmId> {
    let places = places_in_both(one, other).into_iter();
    places.map(one.at).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ships(names: &[u64]) -> Vec<RealmId> {
        names.iter().copied().map(RealmId::Planet).collect()
    }

    fn both(one: &[u64], other: &[u64]) -> Vec<RealmId> {
        let (one, other) = (ships(one), ships(other));
        let (at_one, at_other) = (|i: usize| one[i], |i: usize| other[i]);
        let listed = |count: usize, at| Listed { count, at };
        in_both(listed(one.len(), &at_one), listed(other.len(), &at_other))
    }

    /// ★ G-IN-BOTH (written before its run): of each choice of the realms 0 to 5 for the one list and each choice for the other one the join has the ones in both, whichever list is
    /// the shorter one. And for a long list and a few names among them.
    #[test]
    fn g_in_both_two_lists_have_the_same_ones_in_common_whichever_is_the_shorter() {
        let chosen = |bits: u64| -> Vec<u64> { (0..6).filter(|k| (bits >> k) & 1 == 1).collect() };
        for (one, other) in (0..64).flat_map(|a| (0..64).map(move |b| (a, b))) {
            assert_eq!(
                both(&chosen(one), &chosen(other)),
                ships(&chosen(one & other)),
                "{one:b} and {other:b}"
            );
        }
        let many: Vec<u64> = (0..1_000).map(|k| 2 * k).collect();
        let few = [0, 1, 2, 700, 701, 1_996, 1_998, 1_999, 5_000];
        for (one, other) in [(&many[..], &few[..]), (&few, &many)] {
            assert_eq!(both(one, other), ships(&[0, 2, 700, 1_996, 1_998]));
        }
    }

    /// ★ A SHORT LIST COSTS NO STEP FOR EACH ONE OF THE LONG LIST (written before its run): the place of one among 10 000 is found by at most twice as many looks as that number has
    /// binary digits, and one that stands right there by one look.
    #[test]
    fn a_place_in_a_long_list_is_found_by_a_few_looks() {
        let looks = |place: usize| {
            let count = std::cell::Cell::new(0);
            let found = first_behind(10_000, &|i| {
                count.set(count.get() + 1);
                i < place
            });
            assert_eq!(found, place);
            count.get()
        };
        assert_eq!([0, 1, 2].map(looks), [1, 2, 4]);
        let most = [3, 100, 4_095, 4_096, 9_999, 10_000].map(looks);
        assert!(most.iter().all(|looks| *looks <= 28), "{most:?}");
    }
}
