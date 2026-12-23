//! The unit tests' own deterministic numbers (splitmix64): a run with the same seed draws the same numbers on every
//! machine and in every build.

/// The next number of `state`.
pub(crate) fn draw(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// Whether a drawn number says yes, once in `n` on average.
pub(crate) fn once_in(state: &mut u64, n: u64) -> bool {
    draw(state).is_multiple_of(n)
}
