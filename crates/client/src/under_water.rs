//! ★ BEING IN THE WATER (ruling B331's V3; `docs/investigation/2026-12-01/water_volume_slices.md` §6): the water's own
//! visibility, by which the floor under it is asked and built near the eye, and the eye's depth under its water.
//!
//! The water is the sea's Case 1 water (ruling B332, `crate::ocean_optics`): a beam loses its δ-Eddington attenuation `a + b
//! (1 − g²)` a metre. The farthest an eye under it can see anything is where its clearest channel's beam falls under one
//! display level — about 122 m, inside rung 0's own territory, so only rung 0 asks and builds the floor under the water's top
//! (`crate::top`), which draws none.
//!
//! **Example.** An eye 3 m under the home planet's sea, 27 m over the floor: the floor's chunks are asked and drawn; a
//! floor 2 km down is past the visibility and never asked.

/// ★ WHETHER THE SKY PASS DRAWS THE WATER'S MEDIUM for an eye under it (`VD_UNDER_WATER=0` turns it off: a run's control,
/// the floor and the surface from below as drawn, unlit by the water).
#[must_use]
pub fn medium_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !std::env::var("VD_UNDER_WATER").is_ok_and(|v| v.trim() == "0"))
}

/// One display level, linear: a share under it the eye cannot tell from nought.
pub const DISPLAY_LEVEL: f64 = 1.0 / 255.0;

/// ★ THE SEA'S BEAM ATTENUATION per channel, per metre (ruling B332): Case 1 water's δ-Eddington attenuation `a + b (1 − g²)`
/// (`crate::ocean_optics`) — what the drawing dims a beam by (the forward peak's light stays in its beam).
#[must_use]
pub fn beam_attenuation() -> [f64; 3] {
    crate::ocean_optics::sea().attenuation_scaled()
}

/// ★ THE WATER'S OWN VISIBILITY, metres: where the clearest channel's beam transmittance `e^{−c t}` falls to one display
/// level, `t = ln(1/level) / min(c)`.
#[must_use]
pub fn visibility_m() -> f64 {
    static VISIBILITY: std::sync::OnceLock<f64> = std::sync::OnceLock::new();
    *VISIBILITY.get_or_init(visibility_of_sea)
}

fn visibility_of_sea() -> f64 {
    let c = beam_attenuation();
    let clearest = if c[0] < c[1] { c[0] } else { c[1] };
    let clearest = if c[2] < clearest { c[2] } else { clearest };
    -DISPLAY_LEVEL.ln() / clearest
}

/// ★ THE RUNGS THAT ASK AND BUILD THE FLOOR UNDER THE WATER: every rung whose territory begins within the water's
/// visibility of the eye (the tier rule, [`crate::ladder_view::rung_for_distance`], at the visibility).
#[must_use]
pub fn floor_rung(rungs: u8) -> u8 {
    crate::ladder_view::rung_for_distance(visibility_m(), rungs)
}

/// ★ THE VISIBILITY AS A LENGTH WORD, in the column spans' own unit (whole gap steps at the box's fraction bits).
#[must_use]
pub fn visibility_reach() -> vd_recipe::Gi {
    vd_terrain::lattice::water_level(crate::top::level_gap_steps(visibility_m()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_water_shows_the_floor_within_rung_zero() {
        // The sea's clearest channel (blue, δ-scaled: 0.0289 + 0.0164 per metre) falls to one display level at ~122 m.
        let t = visibility_m();
        assert!((t - 5.5413 / 0.04539).abs() < 1.0, "{t}");
        // Inside rung 0's own territory on the home planet's ladder.
        assert_eq!(floor_rung(24), 0);
        assert!(visibility_reach() > vd_recipe::Gi::ZERO);
    }
}
