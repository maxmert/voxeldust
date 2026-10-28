//! ★ THE BODY'S ALMANAC (rulings B137 Q3 and B147; the weather design §5): where its star stands in its own sky — its
//! season and its hour — read each tick off the row its parent told it ([`super::told::ToldPlacement`]), never computed
//! from where the body thinks it is (B136, SL1 clause 3). The weather, the melt and the light read it; each consumer holds
//! it to its own bound by the instant it carries (clause 6: a stale reading is refused, never used).
//!
//! **Example.** The home planet's shard holds its star system's row of tick 5 333; its almanac then says the star stands at
//! declination +12.4° over longitude 37.0° east — and says so of tick 5 333, so the weather stepper ten seconds on knows
//! how old its sun is.

use bevy_ecs::prelude::{Res, ResMut, Resource};
use vd_core::almanac::Sun;
use vd_core::ids::UniverseTick;

/// The body's sun, with the instant of the row it was read off; `None` until a row is held, or for a row at the parent's
/// very origin.
#[derive(Resource, Clone, Copy, Debug, Default, PartialEq)]
pub struct Almanac(pub Option<(Sun, UniverseTick)>);

/// ★ THE SYSTEM, each tick after the turn is read: the almanac off the held told row.
pub(crate) fn read_almanac(row: Res<super::told::ToldPlacement>, mut almanac: ResMut<Almanac>) {
    almanac.0 = row
        .0
        .and_then(|held| vd_core::almanac::sun_of_row(&held.placement).map(|sun| (sun, held.at)));
}
