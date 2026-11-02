//! ★ THE GLAM GLUE (the move to Bevy 0.20, phase UP2; rulings B174, B175; the migration design §4.5, UQ11 (a)). The
//! workspace's glam is 0.33.12 while Bevy 0.18's own is 0.30, so a value that crosses from our crates into Bevy's types goes
//! through its float array, which keeps every bit. Deleted when the window moves to Bevy 0.20 and one glam serves both;
//! registered in `docs/design/DEFERRED.md`.
//!
//! **Example.** The camera's eye-relative position is our `DVec3`, narrowed to our `Vec3`; [`vec3`] hands Bevy's
//! `Transform` the same three floats.

use bevy::math as bevy_glam;
use vd_core::glam as ours;

/// Our `Vec3` as Bevy's.
#[must_use]
pub(crate) fn vec3(v: ours::Vec3) -> bevy_glam::Vec3 {
    bevy_glam::Vec3::from_array(v.to_array())
}

/// Our `Quat` as Bevy's.
#[must_use]
pub(crate) fn quat(q: ours::Quat) -> bevy_glam::Quat {
    bevy_glam::Quat::from_array(q.to_array())
}

/// Our `DVec3` as Bevy's.
#[must_use]
pub(crate) fn dvec3(v: ours::DVec3) -> bevy_glam::DVec3 {
    bevy_glam::DVec3::from_array(v.to_array())
}

/// Our `DQuat` as Bevy's.
#[must_use]
pub(crate) fn dquat(q: ours::DQuat) -> bevy_glam::DQuat {
    bevy_glam::DQuat::from_array(q.to_array())
}
