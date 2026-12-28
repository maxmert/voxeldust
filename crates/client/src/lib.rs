//! `vd-client` — the renderer-FREE client logic core (P1.5 Slice 1).
//!
//! Everything the client does that is NOT pixels lives here, as a Tier-A library
//! at 100% region+branch coverage: talk to the gateway over the `sim::io`
//! `Transport` seam, decode snapshots through the shared `vd_wire` §6.3 gate,
//! interpolate delivered poses on a continuous render cursor, and assemble 20 Hz
//! input. The winit/wgpu/egui glue (and the real QUIC transport + dev-control
//! listener) is the Tier-B `client-bin` that WRAPS this core; the core itself
//! touches no clock, no socket, no renderer (clippy-enforced).
//!
//! ## No client-side prediction (a binding mandate)
//! The render path only ever INTERPOLATES between delivered snapshots on a
//! 100-150 ms buffer; it never extrapolates. This is structural, not a comment:
//! the interpolation sample is a [`interp::RenderPose`] with NO velocity field, and
//! `StampedPose::advanced_ballistic`/`.vel` are never read on the render path.

pub mod arrival;
pub mod artifact_book;
pub mod ask_pace;
pub mod canopy_ahead;
pub mod card_budget;
pub mod card_gate;
pub mod chunks;
pub mod detail;
pub mod ecotone;
pub mod eye_adaptation;
pub mod eye_law;
pub mod far_fold;
pub mod ground_lattice;
pub mod input;
pub mod interp;
pub mod ladder_view;
pub mod motion;
pub mod narrow_river;
pub mod net;
pub mod ocean_optics;
pub mod outcrop;
pub mod pictures;
pub mod realm_scene;
pub mod realm_view;
pub mod reconstruction;
pub mod relief;
pub mod render_clock;
pub mod render_snapshot;
pub mod rocks;
pub mod sea_floor;
pub mod season;
pub mod season_snow;
pub mod shelter;
pub mod sky;
pub mod skyline;
pub mod snow_deposit;
pub mod snow_drift;
pub mod speed_lead;
pub mod stamps;
pub mod stand_in;
pub mod star_sky;
pub mod substance;
pub mod surface;
#[cfg(test)]
mod test_solves;
pub mod thin;
pub mod top;
pub mod tuning;
pub mod under_water;
pub mod view;
pub mod waves;
pub mod weather_book;
pub mod wet;

/// Universe ticks as f64 for the continuous render cursor. Exact for any realistic
/// runtime (a 20 Hz universe reaches 2^53 ticks only after ~14 million years), and
/// interpolation uses small tick DIFFERENCES so sub-tick precision holds regardless.
#[allow(clippy::cast_precision_loss)]
pub(crate) fn tick_to_f64(tick: vd_core::UniverseTick) -> f64 {
    tick.0 as f64
}
