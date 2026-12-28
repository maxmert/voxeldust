//! The input → pose CONVENTION, defined ONCE and shared by the input PRODUCER (the
//! client's `nav`/`camera`) and the input CONSUMER (the stub sim now; real physics
//! later). It is the single source of: the movement-axis map (`InputDatagram.movement`
//! = `[forward, strafe, vertical]`, forward is local `-Z`), the yaw/pitch → orient
//! convention (`from_euler(YXZ)`), and their inverses.
//!
//! Before this module the convention was hand-re-encoded in `stub::integrate`,
//! `client-harness::nav`, and `client-harness::camera` — a silent drift hazard (a change
//! in one would mis-aim the others with no compile error). Now there is one definition;
//! the sim applies it (`orient · axes · speed·dt`) and the client inverts it. Pure +
//! branchless (HR5: all branching, if any, stays in monomorphic callers).

use glam::{DQuat, DVec3, EulerRot};
use std::f64::consts::{PI, TAU};

/// The authoritative look-pitch limit: avatars look up/down to just shy of the ±π/2
/// gimbal pole. The small epsilon keeps `orient_from_yaw_pitch` non-degenerate (at
/// EXACTLY ±π/2 the YXZ decomposition collapses yaw and roll). Accumulated look-pitch
/// is clamped to `[-PITCH_LIMIT, PITCH_LIMIT]` every tick so authoritative orientation
/// can never wrap past vertical (WB-1). ONE home for the convention the sim integrator
/// and any client camera share.
pub const PITCH_LIMIT: f64 = std::f64::consts::FRAC_PI_2 - 1.0e-4;

/// Clamp an accumulated look-pitch to the valid range (see [`PITCH_LIMIT`]). Branchless
/// (`f64::clamp`): the integrator calls it every tick on `pitch + Δlook`.
#[must_use]
pub fn clamp_pitch(pitch: f64) -> f64 {
    pitch.clamp(-PITCH_LIMIT, PITCH_LIMIT)
}

/// Orientation for a `(yaw, pitch)`: `from_euler(YXZ, yaw, pitch, 0)`. Yaw is around
/// `+Y`; forward is `orient · -Z`.
#[must_use]
pub fn orient_from_yaw_pitch(yaw: f64, pitch: f64) -> DQuat {
    DQuat::from_euler(EulerRot::YXZ, yaw, pitch, 0.0)
}

/// The world forward direction for a `(yaw, pitch)`: `(-cosP·sinY, sinP, -cosP·cosY)`.
#[must_use]
pub fn forward_from_yaw_pitch(yaw: f64, pitch: f64) -> DVec3 {
    orient_from_yaw_pitch(yaw, pitch) * DVec3::NEG_Z
}

/// Recover `(yaw, pitch)` from a forward direction — the inverse of
/// [`forward_from_yaw_pitch`] (pitch clamped to a valid `asin` domain).
#[must_use]
pub fn forward_to_yaw_pitch(forward: DVec3) -> (f64, f64) {
    let pitch = forward.y.clamp(-1.0, 1.0).asin();
    let yaw = (-forward.x).atan2(-forward.z);
    (yaw, pitch)
}

/// Recover `(yaw, pitch)` from an ORIENTATION — the inverse of [`orient_from_yaw_pitch`],
/// via the forward direction the two share.
///
/// THE TWO STORES OF ONE TRUTH. A dot's facing lives twice: as the quaternion inside its pose,
/// which is what a realm crossing converts, and as the yaw/pitch pair, which is what the input
/// integrator REBUILDS the quaternion from every tick. Whoever hands a dot a pose whose
/// orientation is meaningful must therefore hand it the matching angles as well, or the next
/// input tick silently overwrites the converted facing with the angles it still holds.
///
/// Roll is not representable in a yaw/pitch pair and is not recovered; the input model has no
/// roll, so this is exact for every orientation the integrator can produce.
#[must_use]
pub fn yaw_pitch_from_orient(orient: DQuat) -> (f64, f64) {
    forward_to_yaw_pitch(orient * DVec3::NEG_Z)
}

/// The minimal rotation taking the canonical up (`+Y`) to `up` (normalized) — the ONE
/// definition of an `up`-relative frame (world-Y for P1.5, planet-radial / ship-local
/// later), shared by the camera (now) and surface-relative motion (P5) so the
/// up-relative convention has no second source. Antiparallel `up` (`-Y`) resolves to a
/// deterministic perpendicular axis (`glam`'s `from_rotation_arc`), never a panic.
#[must_use]
pub fn frame_from_up(up: DVec3) -> DQuat {
    DQuat::from_rotation_arc(DVec3::Y, up.normalize())
}

/// The world forward direction for a `(yaw, pitch)` taken in the `up`-relative frame:
/// the canonical [`forward_from_yaw_pitch`] rotated by [`frame_from_up`]. For `up = +Y`
/// the rotation is identity, so this is EXACTLY [`forward_from_yaw_pitch`] (the P1.5
/// convention is unchanged); any other `up` generalizes by the single most-natural
/// rotation rather than a second hand-built basis.
#[must_use]
pub fn forward_in_frame(up: DVec3, yaw: f64, pitch: f64) -> DVec3 {
    frame_from_up(up) * forward_from_yaw_pitch(yaw, pitch)
}

/// THE ORIENTATION for a `(yaw, pitch)` taken in the `up`-relative frame: [`frame_from_up`] after
/// the canonical [`orient_from_yaw_pitch`]. For `up = +Y` it IS `orient_from_yaw_pitch` (the frame
/// is the identity), so a walker in open space is unchanged to the bit; on a planet, `up` is the
/// radial the stand was born with, and the horizon stays level as the look turns. Ruling V11: up
/// is the server's, and this is where the server applies it.
#[must_use]
pub fn orient_in_frame(up: DVec3, yaw: f64, pitch: f64) -> DQuat {
    frame_from_up(up) * orient_from_yaw_pitch(yaw, pitch)
}

/// Recover `(yaw, pitch)` from an orientation IN the `up`-relative frame — the inverse of
/// [`orient_in_frame`] on the forward direction (the roll about the forward is not a look angle
/// and is dropped, exactly as [`yaw_pitch_from_orient`] drops it for `up = +Y`).
#[must_use]
pub fn yaw_pitch_in_frame(up: DVec3, orient: DQuat) -> (f64, f64) {
    forward_to_yaw_pitch(frame_from_up(up).inverse() * (orient * DVec3::NEG_Z))
}

/// ★ How steep a look stays where its level turns ([`level_look`]): 80° over or under the horizon. There the picture rolls about
/// the look by six times (`1 / cos 80°`) what the level turned, and closer to straight up or down by ever more.
const STEEP_RAD: f64 = 4.0 * PI / 9.0;

/// ★ THE LOOK OF A FACING ABOUT ANOTHER LEVEL (the physics track's F8-16a, ruling PH83; the step 1 plan's §3.124 item 3b, rule
/// 18): the yaw and the pitch about `up` of a body that brings its right-hand side level, as at an edge between two realms.
/// The server turns the body so, and the camera the eye. The look stays, and the picture rolls about it.
///
/// ★ BUT A LOOK CLOSE TO STRAIGHT UP OR DOWN SAYS NO HEADING: what is left of its level part turns round by up to 180° while the
/// level turns by a hair. So past [`STEEP_RAD`] the heading is the right-hand side's, and it goes toward the look's by as much as
/// it does at that angle. There the look gives way by what the level turned at most, and it stops at [`PITCH_LIMIT`].
///
/// **Example.** A pilot flies 500 m/s over the home planet and looks straight down at the coast. In two seconds the level turns
/// by 0.01° under them. The coast stands still in the picture. By the look alone the whole picture would turn round.
#[must_use]
pub fn level_look(up: DVec3, facing: DQuat) -> (f64, f64) {
    let level = frame_from_up(up).inverse();
    let [right, look] = [DVec3::X, DVec3::NEG_Z].map(|axis| level * (facing * axis));
    let (to, pitch) = forward_to_yaw_pitch(look);
    if pitch.abs() <= STEEP_RAD {
        return (to, pitch);
    }
    let heading = (-right.z).atan2(right.x);
    // Where the look stays, its heading stands off the right-hand side's by `asin(tan pitch · tan tilt)`.
    let tilt = right.y.abs().atan2(right.x.hypot(right.z));
    let most = (STEEP_RAD.tan() * tilt.tan()).min(1.0).asin();
    let turn = to - heading;
    let yaw = heading + (turn - TAU * (turn / TAU).round()).clamp(-most, most);
    let along = -(look.x * yaw.sin() + look.z * yaw.cos());
    (yaw, clamp_pitch(look.y.atan2(along)))
}

/// ★ THE UP THAT A FACING ALLOWS NEAREST TO `toward` (the physics track's F8-16a, ruling PH83; the step 1 plan's §3.124
/// item 3b, rule 18). A body looks up and down against its level and never rolls ([`orient_in_frame`]), so its right-hand
/// side lies level, and its up is square to that side. Each pitch of the look up to [`PITCH_LIMIT`] gives one such up, and
/// this is the one nearest to `toward`. It is the facing's own up (`facing · Y`, a level look) where `toward` says no way
/// square to the right-hand side, and for a body that stands on its head there more than it lies.
///
/// **Example.** A player looks 40° down and steps aboard a ship whose deck lies level. The facing's own up leans 40° forward;
/// this one is the deck's. And one who looks straight up at the ship's ceiling stands level on the deck too.
#[must_use]
pub fn up_beside(facing: DQuat, toward: DVec3) -> DVec3 {
    let (own, ahead) = (facing * DVec3::Y, facing * DVec3::NEG_Z);
    // The part of `toward` that is square to the right-hand side: over the look, and along it.
    let (over, along) = (toward.dot(own), toward.dot(ahead));
    let says_no_way = over.hypot(along) < PITCH_LIMIT.cos();
    if says_no_way | (over < -along.abs()) {
        return own;
    }
    let (sin, cos) = clamp_pitch(along.atan2(over)).sin_cos();
    (own * cos + ahead * sin).normalize()
}

/// ★ THE SMALLEST TURN FROM ONE DIRECTION TO ANOTHER (the physics track's S1.9 part 2; the step 1 plan's §3.31 item 3):
/// the quaternion `(from × to, 1 + from·to)`, normalized. Both directions are unit vectors. Unlike glam's
/// `from_rotation_arc`, it has no floor: glam's turn is the identity under 3 × 10⁻⁸ rad, and in one tick a 15 m/s cruise
/// turns the home planet's up by 4.7 × 10⁻⁸ rad. For one direction it is the identity.
///
/// ★ OPPOSITE DIRECTIONS (S1.8's rider (s); the step 1 plan §3.45 gate 9; CORRECTED at its run, §3.47): there the cross
/// product is nought and every axis square to `from` gives a smallest turn. It takes half a turn about one of them
/// (glam's `any_orthonormal_vector` of `from`). The form before gave no number there, or no turn at all where
/// `from`'s length differs from one by a rounding (73 and 33 of 106 ups at the red run). Every other input takes the
/// form before, bit for bit.
///
/// **Example.** A player cruises at 15 m/s over the home planet's plain. In one tick the planet's up under the player
/// turns 4.7 × 10⁻⁸ rad, and this turn carries the suit's held velocity with the level.
#[must_use]
pub fn carry(from: DVec3, to: DVec3) -> DQuat {
    let c = from.cross(to);
    let d = from.dot(to);
    if (c == DVec3::ZERO) & (d < 0.0) {
        let a = from.any_orthonormal_vector();
        return DQuat::from_xyzw(a.x, a.y, a.z, 0.0);
    }
    DQuat::from_xyzw(c.x, c.y, c.z, 1.0 + d).normalize()
}

/// ★ THE TWIST OF THE UP'S FRAME (the physics track's S1.9 part 2; the step 1 plan's §3.31 item 1): the turn about the
/// new up that [`frame_from_up`] adds when the up moves from `from` to `to`, beyond the smallest turn of the up. With it,
/// `frame_from_up(to) · Ry(twist_between(from, to)) = carry(from, to) · frame_from_up(from)`: a look's yaw that takes the
/// twist keeps the facing that the smallest turn of the up carries. `q = frame_from_up(to)⁻¹ · frame_from_up(from)` is a
/// turn about `+Y` (the twist) after a turn about a level axis (the swing), and the twist's half angle is
/// `atan2(q.y, q.w)`. For an up that does not move the twist is nought, exactly (the frame's `y` part is nought).
///
/// **Example.** A player walks 10 m from the home planet's point on the equator at 90° W (the realm's −Y). In one tick
/// the up moves 4.4 × 10⁻⁹ rad, and the frame of [`frame_from_up`] turns 5.6 × 10⁻³ rad about the up. The look's yaw
/// takes that twist, so the player walks straight on.
#[must_use]
pub fn twist_between(from: DVec3, to: DVec3) -> f64 {
    let q = frame_from_up(to).inverse() * frame_from_up(from);
    2.0 * q.y.atan2(q.w)
}

/// ★ THE FACING AFTER A STEADY TURN: `orient` turned by `spin` (radians a second, in the axes of the frame that `orient`
/// stands in) for `dt_s` seconds, or back where `dt_s` is less than nought. A nought turn gives the facing back unchanged,
/// and builds no rotation about an axis that is none. A thing that nobody turns goes on so: the parent's step of a hull
/// reads it, and so does the gateway for a hull whose computer is late (the physics track's F8-16a, ruling PH83; the step 1
/// plan's §3.124 item 3b, rule 16).
#[must_use]
pub fn turned(orient: DQuat, spin: DVec3, dt_s: f64) -> DQuat {
    let angle = spin.length() * dt_s;
    if angle.abs() > 0.0 {
        (DQuat::from_axis_angle(spin.normalize(), angle) * orient).normalize()
    } else {
        orient
    }
}

/// ★ THE STEADY TURN THAT TAKES `from` TO `to` IN `dt_s` SECONDS, the short way round: with it, [`turned`] gives `to`. Where
/// `to` is the older one, `dt_s` is less than nought, and the turn is the same. No turn where no time passed between the two.
///
/// **Example.** A ship faces 10.0° in one word of its computer and 12.5° in the next one, 0.05 s later: it turns by 50° a
/// second, and one tick after the second word it faces 15.0°.
#[must_use]
pub fn spin_between(from: DQuat, to: DQuat, dt_s: f64) -> DVec3 {
    let turn = to * from.inverse();
    let short = if turn.w < 0.0 { -turn } else { turn };
    if dt_s.abs() > 0.0 {
        short.to_scaled_axis() / dt_s
    } else {
        DVec3::ZERO
    }
}

/// The LOCAL-frame motion axes for an input `movement = [forward, strafe, vertical]`
/// (each clamped to `[-1, 1]`): `(strafe, vertical, -forward)`. The sim applies
/// `orient · these · speed·dt`.
#[must_use]
pub fn local_axes_from_movement(movement: [f32; 3]) -> DVec3 {
    DVec3::new(
        f64::from(movement[1].clamp(-1.0, 1.0)),
        f64::from(movement[2].clamp(-1.0, 1.0)),
        -f64::from(movement[0].clamp(-1.0, 1.0)),
    )
}

/// The input `movement = [forward, strafe, vertical]` that yields a desired LOCAL
/// motion direction — the inverse of [`local_axes_from_movement`]'s map, clamped to
/// `[-1, 1]` (used by the walk-to controller to aim a step).
#[must_use]
pub fn movement_from_local(local: DVec3) -> [f32; 3] {
    [
        clamp_unit(-local.z),
        clamp_unit(local.x),
        clamp_unit(local.y),
    ]
}

fn clamp_unit(v: f64) -> f32 {
    v.clamp(-1.0, 1.0) as f32
}

/// Re-advance a pose from its frozen origin to `target_tick` per its kind's CONTINUITY model (D-7b,
/// Category-A). Dispatch on the KIND's continuity (`KindDef::continuity`), never on a shard kind (HR3).
/// `BallisticReadvance` (constant-acceleration closed form via [`StampedPose::advanced_ballistic`])
/// advances; every other continuity is STAMP-ONLY (the pose does not self-advance — `Frozen`
/// players/ships are re-advanced by the saga's pose flush). Pure + branchless-per-arm.
///
/// ★ CORRECTED BY S1.8 (ruling PH39; the step 1 plan's §3.45 items 1 and 10). The shard no longer
/// moves a loose thing by this column: the realm's one law steps each held loose thing (its pull, the
/// floor contact, rest by law), whatever its kind, and the crossing's gap is stepped by the ordinary
/// step (PH-Q6, which amends D-7b's "a closed form, NEVER a physics re-step" on the condition of a
/// seamless crossing). The shard reads this column for the players' re-stamp only.
#[must_use]
pub fn advance_continuity(
    continuity: crate::entity_kind::ContinuityModel,
    pose0: crate::pose::StampedPose,
    accel: DVec3,
    dt_s: f64,
    target_tick: crate::UniverseTick,
) -> crate::pose::StampedPose {
    use crate::entity_kind::ContinuityModel;
    match continuity {
        ContinuityModel::BallisticReadvance => pose0.advanced_ballistic(accel, dt_s, target_tick),
        // STAMP-ONLY (no self-advance): Frozen is saga-flush-carried; Guided/RealmAnchored get their
        // real advance at P10/P11/P6. The match is the additive per-continuity seam.
        ContinuityModel::Frozen | ContinuityModel::Guided | ContinuityModel::RealmAnchored => {
            crate::pose::StampedPose {
                universe_tick: target_tick,
                ..pose0
            }
        }
    }
}

/// Elapsed seconds since epoch for a universe `tick`: `tick / tick_hz`. Time is SECONDS,
/// not ticks — `tick_hz` is a per-shard knob passed in (a global `TICKS_PER_SECOND` const
/// would be a magic number silently splitting a 10 Hz vs 50 Hz shard). A pure clock-to-seconds
/// conversion — NOT a motion symbol, which is why it lives here and not in the motion crate: the
/// placement writer needs it to name a book's instant in seconds, and naming an instant is not
/// asking how anything moves (SL4). Contract: `tick_hz > 0` — validated once at config load,
/// not guarded here (a guard would reintroduce an HR5 branch for a caller-contract violation).
#[must_use]
#[allow(clippy::cast_precision_loss)] // universe ticks stay well below 2^53 for astronomical spans
pub fn secs_since_epoch(tick: u64, tick_hz: f64) -> f64 {
    tick as f64 / tick_hz
}

#[cfg(test)]
mod tests {
    #[test]
    fn the_up_relative_orientation_is_the_canonical_one_for_world_up_and_keeps_a_tilted_horizon() {
        use super::*;
        // World up: bit-identical to the canonical pair, both ways.
        for (yaw, pitch) in [(0.0, 0.0), (1.2, 0.3), (-2.5, -1.0), (3.0, 1.4)] {
            assert_eq!(
                orient_in_frame(DVec3::Y, yaw, pitch),
                orient_from_yaw_pitch(yaw, pitch)
            );
            let o = orient_from_yaw_pitch(yaw, pitch);
            assert_eq!(yaw_pitch_in_frame(DVec3::Y, o), yaw_pitch_from_orient(o));
        }
        // A tilted up (a planet's radial): the orientation's own up IS the radial for every look,
        // and the pair round-trips through the forward within float error.
        let up = DVec3::new(-0.507, 0.860, 0.005).normalize();
        // At a level look the orientation's own up IS the radial.
        assert!((orient_in_frame(up, 0.9, 0.0) * DVec3::Y).dot(up) > 1.0 - 1e-12);
        for (yaw, pitch) in [(0.0, 0.0), (2.1, 0.5), (-0.7, -0.2)] {
            let o = orient_in_frame(up, yaw, pitch);
            // The right axis lies in the up-frame's horizon for every look: no roll.
            assert!((o * DVec3::X).dot(up).abs() < 1e-12);
            // The forward's pitch against the up-frame's horizon is the pitch asked for.
            let fwd = o * DVec3::NEG_Z;
            assert!((fwd.dot(up) - pitch.sin()).abs() < 1e-12);
            let (y2, p2) = yaw_pitch_in_frame(up, o);
            assert!((y2 - yaw).abs() < 1e-9, "{y2} {yaw}");
            assert!((p2 - pitch).abs() < 1e-9, "{p2} {pitch}");
        }
    }

    /// ★ G-LEVEL, THE LAW (F8-16a, the step 1 plan's §3.124 item 3b, rule 18), over 24 yaws, 11 pitches, 9 rolls and three
    /// decks. Required, each within 10⁻¹² (at a pitch of 85°, 10⁻¹¹):
    /// (1) a look with no roll gives the deck's up back;
    /// (2) with a roll the up is square to the right-hand side, the facing is that up's own for some yaw and pitch, and no
    /// other up of the facing is nearer to the deck's (searched in steps of 0.5° of pitch);
    /// (3) a body on its side, and one that hangs head down, keep the facing's own up;
    /// (4) a look straight up or down gives the deck's up back too, and where the look stands past the pole of the deck, by 10⁻⁶
    /// rad to 44°, the up is as far off the deck as that, and the look stands at [`PITCH_LIMIT`] on it. (★ ADDED: a random
    /// story had shown that the up flipped by 90° there.)
    #[test]
    fn g_level_a_facing_gives_the_up_that_it_allows_nearest_to_the_deck() {
        let decks = [DVec3::Y, DVec3::Z, DVec3::new(1.0, -2.0, 0.5).normalize()];
        let mut cases = 0;
        for deck in decks {
            for (yaw, pitch) in (0..24).flat_map(|yaw| (-5..=5).map(move |pitch| (yaw, pitch))) {
                let (yaw, pitch) = (
                    f64::from(yaw) * 0.25,
                    f64::from(pitch) * 17.0_f64.to_radians(),
                );
                let looks = orient_in_frame(deck, yaw, pitch);
                let off = (up_beside(looks, deck) - deck).length();
                assert!(off <= 1.0e-12, "(1) {deck}, {yaw}, {pitch}: {off}");
                for roll in [-1.2_f64, -0.8, -0.3, -0.01, 0.01, 0.3, 0.8, 1.2] {
                    let rolled = looks * DQuat::from_rotation_z(roll);
                    let up = up_beside(rolled, deck);
                    assert!((rolled * DVec3::X).dot(up).abs() <= 1.0e-12);
                    let (yaw, pitch) = yaw_pitch_in_frame(up, rolled);
                    let again = orient_in_frame(up, yaw, pitch);
                    let off = (again * DVec3::Y - rolled * DVec3::Y).length();
                    assert!(off <= 1.0e-11, "(2) {deck}, {rolled}: {off}");
                    let others = (-179..=179).map(|step| {
                        let tilt = DQuat::from_rotation_x(f64::from(step) * 0.5_f64.to_radians());
                        (rolled * tilt * DVec3::Y).dot(deck)
                    });
                    let nearest = others.fold(f64::NEG_INFINITY, f64::max);
                    assert!(up.dot(deck) >= nearest - 1.0e-12, "(2) {deck}, {rolled}");
                    cases += 1;
                }
            }
            for lies in [std::f64::consts::FRAC_PI_2, std::f64::consts::PI] {
                let body = orient_in_frame(deck, 0.4, 0.0) * DQuat::from_rotation_z(lies);
                assert_eq!(up_beside(body, deck), body * DVec3::Y, "(3) {deck}, {lies}");
            }
            for (pole, past) in [-1.0, 1.0].into_iter().flat_map(|pole| {
                let pasts = [0.0, 1.0e-6, 3.0e-3, 0.1, 44.0_f64.to_radians()];
                pasts.map(move |past| (pole, past))
            }) {
                let looks = orient_in_frame(deck, 1.3, pole * PITCH_LIMIT);
                let looks = looks * DQuat::from_rotation_x(pole * past);
                let up = up_beside(looks, deck);
                let off = up.cross(deck).length().atan2(up.dot(deck));
                assert!(
                    (off - past).abs() <= 1.0e-12,
                    "(4) {deck}, {pole}, {past}: {off}"
                );
                let (_, pitch) = yaw_pitch_in_frame(up, looks);
                assert!((pitch - pole * PITCH_LIMIT).abs() <= 1.0e-10, "(4) {pitch}");
            }
        }
        assert_eq!(cases, 3 * 24 * 11 * 8);
    }

    /// ★ G-LEVEL, THE LOOK ABOUT ANOTHER LEVEL (F8-16a; the step 1 plan's §3.124 item 3b, rule 18). For three decks, eight
    /// headings and eleven pitches up to the limit, the level turns by up to 3° toward each of four sides. Required of the
    /// facing that [`level_look`]'s angles give about the new level:
    /// (1) where the level did not turn it is the facing itself, within 10⁻¹²;
    /// (2) a look up to 80° stays, within 10⁻¹², for a body that hangs head down there too;
    /// (3) the whole picture turns by six times what the level turned at most, and by 10⁻⁹ rad, straight up and down too.
    /// With the look's own heading everywhere (the rule before) (3) fails: the picture turns by up to 180°.
    /// (4) ★ ADDED: at 80° the law goes over without a step. The look goes from 78° to 82° by 10⁻⁴ rad at a time, over a level
    /// that turned by up to 3°, and the picture turns by ten times that at most in each. With the right-hand side's heading
    /// alone past 80° it turns by up to 17° there.
    #[test]
    fn g_level_a_look_stays_and_a_steep_one_goes_with_the_level() {
        let turned = |from: DQuat, to: DQuat| {
            let turn = to * from.inverse();
            2.0 * turn.xyz().length().atan2(turn.w.abs())
        };
        let mut worst = [0.0_f64; 3];
        for deck in [DVec3::Y, DVec3::new(0.6, -0.3, 0.2), DVec3::NEG_Y] {
            let deck = deck.normalize();
            for (heading, step) in (0..8).flat_map(|k| (-5..=5).map(move |step| (k, step))) {
                let pitch = clamp_pitch(f64::from(step) * PI / 10.0);
                let faces = orient_in_frame(deck, f64::from(heading) * 0.77 - 3.0, pitch);
                for (side, by) in (0..4).flat_map(|k| {
                    [0.0, 1.0e-9, 1.0e-4, 1.0e-2, 0.05].map(move |by| (f64::from(k), by))
                }) {
                    let axis =
                        frame_from_up(deck) * (DQuat::from_rotation_y(side * 1.4) * DVec3::X);
                    let level = DQuat::from_axis_angle(axis, by) * deck;
                    for (n, up) in [level, -level].into_iter().enumerate() {
                        let (yaw, pitch) = level_look(up, faces);
                        let stands = orient_in_frame(up, yaw, pitch);
                        let looks = [faces, stands].map(|facing| facing * DVec3::NEG_Z);
                        let moved = looks[0]
                            .cross(looks[1])
                            .length()
                            .atan2(looks[0].dot(looks[1]));
                        if looks[0].dot(up).abs() <= STEEP_RAD.sin() {
                            worst[1] = worst[1].max(moved);
                        }
                        if n == 0 {
                            worst[0] = worst[0].max(turned(faces, stands) - 1.0e9 * by);
                            worst[2] = worst[2].max(turned(faces, stands) - 6.0 * by);
                        }
                    }
                }
            }
        }
        let bounds = [1.0e-12, 1.0e-12, 1.0e-9];
        let holds = [0, 1, 2].map(|n| worst[n] <= bounds[n]);
        assert_eq!(holds, [true; 3], "{worst:?} against {bounds:?}");
        let mut most: f64 = 0.0;
        for (pole, side) in [-1.0, 1.0]
            .into_iter()
            .flat_map(|pole| (0..4).map(move |side| (pole, f64::from(side))))
        {
            for by in [1.0e-3, 0.05] {
                let axis = DQuat::from_rotation_y(side * 1.4) * DVec3::X;
                let level = DQuat::from_axis_angle(axis, by) * DVec3::Y;
                let stands = (0..=700).map(|step| {
                    let pitch = pole * (78.0_f64.to_radians() + 1.0e-4 * f64::from(step));
                    let (yaw, pitch) = level_look(level, orient_in_frame(DVec3::Y, 0.3, pitch));
                    orient_in_frame(level, yaw, pitch)
                });
                let stands: Vec<DQuat> = stands.collect();
                let steps = stands.windows(2).map(|two| turned(two[0], two[1]));
                most = steps.fold(most, f64::max);
            }
        }
        assert!(most <= 1.0e-3, "(4) {most}");
    }

    use super::*;
    use crate::entity_kind::ContinuityModel;
    use crate::pose::{FrameRef, LatticePos, StampedPose};

    #[test]
    fn advance_continuity_ballistic_moves_others_stamp_only() {
        // BallisticReadvance advances by v·dt (+ ½a·dt²); the stamp-only continuities just re-stamp
        // the tick without moving. Covers BOTH match arms (D-7b).
        let pose0 = StampedPose {
            frame: FrameRef::SystemSpace { system_seed: 1 },
            pos: LatticePos::local(DVec3::new(1.0, 2.0, 3.0)),
            vel: DVec3::new(10.0, 0.0, -5.0),
            orient: glam::DQuat::IDENTITY,
            universe_tick: crate::UniverseTick(100),
        };
        let target = crate::UniverseTick(110);
        // Ballistic: dt=2s, accel=ZERO → pos += vel·2.
        let ball = advance_continuity(
            ContinuityModel::BallisticReadvance,
            pose0,
            DVec3::ZERO,
            2.0,
            target,
        );
        assert_eq!(
            ball.pos.offset(),
            DVec3::new(21.0, 2.0, -7.0),
            "advanced by vel·dt"
        );
        assert_eq!(ball.vel, pose0.vel, "constant velocity (accel ZERO)");
        assert_eq!(ball.universe_tick, target);
        // Non-zero accel exercises the ½a·dt² + a·dt terms.
        let ball_a = advance_continuity(
            ContinuityModel::BallisticReadvance,
            pose0,
            DVec3::Y,
            2.0,
            target,
        );
        assert_eq!(
            ball_a.pos.offset(),
            DVec3::new(21.0, 4.0, -7.0),
            "+ ½·1·2² = +2 on Y"
        );
        assert_eq!(ball_a.vel, DVec3::new(10.0, 2.0, -5.0), "+ a·dt on Y");
        // Stamp-only: Frozen / Guided / RealmAnchored re-stamp the tick, never move.
        for c in [
            ContinuityModel::Frozen,
            ContinuityModel::Guided,
            ContinuityModel::RealmAnchored,
        ] {
            let stamped = advance_continuity(c, pose0, DVec3::Y, 2.0, target);
            assert_eq!(stamped.pos, pose0.pos, "{c:?} does not self-advance");
            assert_eq!(stamped.vel, pose0.vel);
            assert_eq!(stamped.universe_tick, target, "{c:?} re-stamps the tick");
        }
    }

    #[test]
    fn rest_forward_is_minus_z() {
        assert!(forward_from_yaw_pitch(0.0, 0.0).abs_diff_eq(DVec3::NEG_Z, 1e-12));
    }

    #[test]
    fn clamp_pitch_bounds_to_just_shy_of_the_poles() {
        // Below, within, and above the range — the WB-1 guard. The limit is strictly
        // inside the gimbal pole, so a clamped orientation stays non-degenerate.
        assert_eq!(clamp_pitch(10.0), PITCH_LIMIT);
        assert_eq!(clamp_pitch(-10.0), -PITCH_LIMIT);
        assert_eq!(clamp_pitch(0.3), 0.3);
        assert!(orient_from_yaw_pitch(0.0, clamp_pitch(10.0)).is_normalized());
    }

    #[test]
    fn forward_yaw_pitch_round_trips_over_a_grid() {
        // Skip the ±90° gimbal poles (yaw is ill-defined there).
        for yi in -3..=3 {
            for pi in -3..=3 {
                let yaw = f64::from(yi) * 0.4;
                let pitch = f64::from(pi) * 0.4; // |pitch| <= 1.2 < π/2
                let (ry, rp) = forward_to_yaw_pitch(forward_from_yaw_pitch(yaw, pitch));
                assert!((ry - yaw).abs() < 1e-9, "yaw {yaw} -> {ry}");
                assert!((rp - pitch).abs() < 1e-9, "pitch {pitch} -> {rp}");
            }
        }
    }

    #[test]
    fn up_y_frame_is_identity_so_forward_in_frame_is_the_canonical_forward() {
        // For world-Y up, the up-relative forward MUST equal the canonical forward
        // (the rotation is identity) — this is what keeps the P1.5 convention exact.
        for yi in -3..=3 {
            for pi in -3..=3 {
                let yaw = f64::from(yi) * 0.4;
                let pitch = f64::from(pi) * 0.4;
                assert!(
                    forward_in_frame(DVec3::Y, yaw, pitch)
                        .abs_diff_eq(forward_from_yaw_pitch(yaw, pitch), 1e-12),
                    "yaw {yaw} pitch {pitch}"
                );
            }
        }
    }

    #[test]
    fn rest_forward_is_perpendicular_to_up_in_any_frame() {
        // At pitch 0 the forward is horizontal in the frame (⊥ up) for ANY up —
        // covers a tilted up AND the antiparallel (-Y) case without a panic.
        for up in [DVec3::Z, DVec3::new(1.0, 2.0, 3.0), DVec3::NEG_Y] {
            let fwd = forward_in_frame(up, 0.7, 0.0);
            assert!(
                fwd.dot(up.normalize()).abs() < 1e-9,
                "rest forward ⊥ up for {up:?}"
            );
            assert!((fwd.length() - 1.0).abs() < 1e-9, "unit forward for {up:?}");
        }
    }

    #[test]
    fn tilted_frame_has_the_right_yaw_sense_and_pitch_sign() {
        // INDEPENDENT hand-derived oracles for a non-Y up WITH non-zero yaw/pitch —
        // pins the yaw rotational SENSE and the pitch SIGN of the generalized frame (the
        // planet-radial / ship-local path), which the rest-only / identity / tautological
        // tests cannot catch. up = +Z: frame_from_up(Z) maps Y→Z (90° about +X), so rest
        // forward = +Y.
        let up = DVec3::Z;
        // Yaw +90° about +up(+Z) is right-handed: +Y → -X.
        assert!(
            forward_in_frame(up, std::f64::consts::FRAC_PI_2, 0.0).abs_diff_eq(DVec3::NEG_X, 1e-12),
            "yaw is right-handed about +up"
        );
        // +pitch tilts toward +up: forward_in_frame(Z, 0, p) = (0, cos p, sin p), so the
        // +Z (up) component is sin p > 0 for p > 0 (a wrong pitch sign would flip it).
        let p = 0.3_f64;
        assert!(
            forward_in_frame(up, 0.0, p).abs_diff_eq(DVec3::new(0.0, p.cos(), p.sin()), 1e-12),
            "+pitch tilts toward +up"
        );
    }

    #[test]
    fn movement_axis_map_and_inverse_round_trip() {
        // forward -> local -Z; strafe -> local +X; vertical -> local +Y.
        assert_eq!(local_axes_from_movement([1.0, 0.0, 0.0]), DVec3::NEG_Z);
        assert_eq!(local_axes_from_movement([0.0, 1.0, 0.0]), DVec3::X);
        assert_eq!(local_axes_from_movement([0.0, 0.0, 1.0]), DVec3::Y);
        // inverse recovers the movement triple.
        assert_eq!(movement_from_local(DVec3::NEG_Z), [1.0, 0.0, 0.0]);
        assert_eq!(movement_from_local(DVec3::X), [0.0, 1.0, 0.0]);
        assert_eq!(movement_from_local(DVec3::Y), [0.0, 0.0, 1.0]);
    }

    #[test]
    fn movement_clamps_out_of_range_input() {
        // forward=5 -> local -Z clamped to -1; strafe=-5 -> +1... wait: axes=(strafe,vert,-fwd).
        assert_eq!(
            local_axes_from_movement([5.0, -5.0, 0.0]),
            DVec3::new(-1.0, 0.0, -1.0)
        );
        // local (9, 0, -9) -> movement [-(-9)->1, 9->1, 0] all clamped to unit.
        assert_eq!(
            movement_from_local(DVec3::new(9.0, 0.0, -9.0)),
            [1.0, 1.0, 0.0]
        );
    }

    #[test]
    fn secs_since_epoch_is_tick_over_hz() {
        // A 50 Hz shard at tick 50 and a 10 Hz shard at tick 10 are BOTH 1.0 s — tick_hz
        // is the per-shard knob, not a global const. Exact (these divide cleanly).
        assert_eq!(secs_since_epoch(0, 50.0), 0.0);
        assert_eq!(secs_since_epoch(50, 50.0), 1.0);
        assert_eq!(secs_since_epoch(10, 10.0), 1.0);
    }
}

#[cfg(test)]
mod the_level_carried {
    use super::*;

    /// The angle of the turn between two facings, radians.
    fn apart(a: DQuat, b: DQuat) -> f64 {
        let d = (a * b.inverse()).normalize();
        2.0 * d.xyz().length().atan2(d.w.abs())
    }

    /// ★ The twist (§3.31 gate 6): a yaw that takes `twist_between` rebuilds the facing that the smallest turn of the up
    /// carries, within 10⁻⁹ rad, for ups at least 10⁻⁶ rad from −Y and turns over 3 × 10⁻⁸ rad; an up that does not move
    /// takes no twist.
    #[test]
    fn a_yaw_that_takes_the_twist_keeps_the_facing_that_the_smallest_turn_carries() {
        let ups = [
            DVec3::new(0.3, 0.9, -0.2),
            DVec3::new(1.0, 0.0, 0.0),
            DVec3::new(-0.6, -0.7, 0.4),
            // 10⁻³ rad and 10⁻⁶ rad from the frame's pole at −Y
            DVec3::new(1.0e-3, -1.0, 0.0),
            DVec3::new(0.0, -1.0, 1.0e-6),
            // and 10⁻⁷ rad from +Y, just outside glam's floor (below)
            DVec3::new(1.0e-7, 1.0, 0.0),
        ];
        // No side lies along an up, so each pair gives a direction to turn toward.
        let sides = [
            DVec3::new(0.0, 0.0, 1.0),
            DVec3::new(0.0, 1.0, 0.3),
            DVec3::new(0.5, 0.5, -0.7),
        ];
        let mut cases = 0;
        for up in ups.map(DVec3::normalize) {
            for side in sides {
                let across = up.cross(side).normalize();
                for turn in [3.1e-8_f64, 4.7e-8, 1.0e-5, 0.2, 1.3] {
                    let to = (up * turn.cos() + across * turn.sin()).normalize();
                    for (yaw, pitch) in [(0.0, 0.0), (2.5, 0.4), (-1.1, -1.2)] {
                        let carried = carry(up, to) * orient_in_frame(up, yaw, pitch);
                        let rebuilt = orient_in_frame(to, yaw + twist_between(up, to), pitch);
                        let off = apart(carried, rebuilt);
                        assert!(
                            off <= 1.0e-9,
                            "up {up}, to {to}: the facing is off by {off} rad"
                        );
                        cases += 1;
                    }
                }
            }
        }
        assert_eq!(cases, 6 * 3 * 5 * 3);
        for up in ups.map(DVec3::normalize) {
            assert_eq!(twist_between(up, up), 0.0, "an up that does not move: {up}");
        }
        // Inside glam's floor (an up under 3 × 10⁻⁸ rad from +Y) the frame is the identity, so the facing is off by at
        // most that floor; the error does not add up, because the frame outside the floor is the arc again.
        let inside = DVec3::new(2.0e-8, 1.0, 1.0e-8).normalize();
        let to = (inside * 1.0e-5_f64.cos() + DVec3::Z * 1.0e-5_f64.sin()).normalize();
        let carried = carry(inside, to) * orient_in_frame(inside, 2.5, 0.4);
        let rebuilt = orient_in_frame(to, 2.5 + twist_between(inside, to), 0.4);
        assert!(apart(carried, rebuilt) <= 3.0e-8);
    }

    /// ★ The smallest turn (§3.31 gate 6): it takes `from` to `to` within 10⁻¹⁵, keeps a vector's length within 10⁻¹⁵
    /// relative, turns about `from × to`, and is the identity for one direction.
    #[test]
    fn the_smallest_turn_takes_one_up_to_the_other_and_keeps_a_length() {
        let from = DVec3::new(0.2, -0.9, 0.3).normalize();
        for to in [
            DVec3::new(0.2 + 4.7e-8, -0.9, 0.3).normalize(),
            DVec3::new(0.25, -0.88, 0.31).normalize(),
            DVec3::new(-0.7, 0.1, 0.7).normalize(),
        ] {
            let q = carry(from, to);
            assert!((q * from - to).length() <= 1.0e-15, "{from} to {to}");
            let v = DVec3::new(15.0, -2.0, 0.5);
            assert!(((q * v).length() - v.length()).abs() <= 1.0e-15 * v.length());
            // The axis is the cross product's: the turn moves no vector along it.
            let axis = from.cross(to).normalize();
            assert!((q * axis - axis).length() <= 1.0e-15);
        }
        assert_eq!(carry(from, from).xyz(), DVec3::ZERO);
        assert!((carry(from, from).w - 1.0).abs() <= f64::EPSILON);
    }

    /// The form of [`carry`] before S1.8's rider (s), kept as the reference for every input that is not opposite.
    fn carry_before(from: DVec3, to: DVec3) -> DQuat {
        let c = from.cross(to);
        DQuat::from_xyzw(c.x, c.y, c.z, 1.0 + from.dot(to)).normalize()
    }

    /// A quaternion's four words as bits.
    fn bits(q: DQuat) -> [u64; 4] {
        q.to_array().map(f64::to_bits)
    }

    /// `n` ups spread over the sphere (a Fibonacci lattice), each a unit vector.
    fn spread_ups(n: usize) -> Vec<DVec3> {
        let golden = std::f64::consts::PI * (3.0 - 5.0_f64.sqrt());
        (0..n)
            .map(|i| {
                let z = 1.0 - (2.0 * i as f64 + 1.0) / n as f64;
                let r = (1.0 - z * z).sqrt();
                let a = i as f64 * golden;
                DVec3::new(r * a.cos(), r * a.sin(), z).normalize()
            })
            .collect()
    }

    /// ★ THE STEADY TURN AND ITS INVERSE (F8-16a, rule 16): the turn that is read between two facings takes the first one to
    /// the second and as far again, forward and back; a quaternion and its negative are one facing; and where no time passed
    /// there is no turn.
    #[test]
    fn a_steady_turn_is_read_between_two_facings_and_goes_on() {
        let first = DQuat::from_axis_angle(DVec3::new(1.0, 2.0, -0.5).normalize(), 0.7);
        let spin = DVec3::new(0.3, -0.8, 0.2);
        let second = turned(first, spin, 0.05);
        let read = spin_between(first, second, 0.05);
        assert!((read - spin).length() < 1.0e-12, "{read}");
        assert!((spin_between(first, -second, 0.05) - spin).length() < 1.0e-12);
        assert!((spin_between(second, first, -0.05) - spin).length() < 1.0e-12);
        let off = |a: DQuat, b: DQuat| a.angle_between(b);
        assert!(off(turned(second, read, 0.05), turned(first, spin, 0.1)) < 1.0e-12);
        assert!(off(turned(second, read, -0.05), first) < 1.0e-12);
        assert_eq!(spin_between(first, second, 0.0), DVec3::ZERO);
        assert_eq!(turned(first, DVec3::ZERO, 0.05), first);
        assert_eq!(turned(first, spin, 0.0), first);
    }

    /// ★ G-CARRY-OPPOSITE (S1.8's rider (s); the step 1 plan §3.45 gate 9; its tolerance written there before the run).
    /// An up carried onto its opposite takes a half turn: a unit quaternion that turns `u` onto `−u` within 10⁻¹², for the
    /// six axis ups and for 100 spread ups. Every other input gives the same bits as the form before: spread pairs (the
    /// equal pairs too), ups 10⁻⁹ rad apart, and ups 10⁻⁹ rad short of opposite (their cross product is not nought).
    ///
    /// **Example.** Two ups of the home planet on opposite sides of its centre: the hold's level carried from one onto
    /// the other turns half a turn about a level axis, and never gives a number that is not a number.
    #[test]
    fn g_carry_opposite_an_up_carried_onto_its_opposite_takes_a_half_turn() {
        let axes = [
            DVec3::X,
            DVec3::Y,
            DVec3::Z,
            DVec3::NEG_X,
            DVec3::NEG_Y,
            DVec3::NEG_Z,
        ];
        let spread = spread_ups(100);
        let ups: Vec<DVec3> = axes.iter().copied().chain(spread.iter().copied()).collect();
        // The form before, as the red reading: the ups it gives no number for, and the ups it does not turn at all.
        let no_number = ups
            .iter()
            .filter(|u| !carry_before(**u, -**u).is_finite())
            .count();
        let no_turn = ups
            .iter()
            .filter(|u| (carry_before(**u, -**u) * **u - **u).length() == 0.0)
            .count();
        println!(
            "G-CARRY-OPPOSITE: the form before gives no number for {no_number} of {} ups and no turn for {no_turn}",
            ups.len()
        );
        for u in &ups {
            let q = carry(*u, -*u);
            assert!(q.is_finite(), "{u}: {q}");
            assert!((q.length() - 1.0).abs() <= 1.0e-12, "{u}: {q}");
            let off = (q * *u + *u).length();
            assert!(off <= 1.0e-12, "{u}: carried {off} off its opposite");
        }
        // Every other input: the same bits as the form before.
        let mut same = 0;
        for a in &spread {
            let side = a.any_orthonormal_vector();
            let near = (*a * 1.0e-9_f64.cos() + side * 1.0e-9_f64.sin()).normalize();
            let short = (-*a * 1.0e-9_f64.cos() + side * 1.0e-9_f64.sin()).normalize();
            assert!(a.cross(short) != DVec3::ZERO, "{a}: short of opposite");
            for b in spread.iter().copied().chain([near, short]) {
                assert_eq!(bits(carry(*a, b)), bits(carry_before(*a, b)), "{a} to {b}");
                same += 1;
            }
        }
        assert_eq!(same, 100 * 102);
    }
}

#[cfg(test)]
mod facing_round_trip {
    use super::*;

    /// THE RE-HOME FACING PROOF (owner-measured 2026-08-21): the angles a dot is rebuilt from must
    /// reproduce the orientation a crossing handed it, or looking and moving come apart after every
    /// re-home. Driven over the whole representable range, including the pitch limit and the yaw
    /// wrap, because a crossing can arrive at any facing.
    #[test]
    fn the_angles_reproduce_the_orientation_they_came_from() {
        let limit = PITCH_LIMIT;
        for yaw_step in -8..=8 {
            for pitch_step in -4..=4 {
                let yaw = f64::from(yaw_step) * core::f64::consts::PI / 8.0;
                let pitch = f64::from(pitch_step) * limit / 4.0;
                let orient = orient_from_yaw_pitch(yaw, pitch);
                let (got_yaw, got_pitch) = yaw_pitch_from_orient(orient);
                // The recovered angles must rebuild the SAME orientation. Compared through the
                // orientation rather than the angles, because yaw is only defined up to a turn at
                // the poles and the rebuild is what the integrator actually does.
                let rebuilt = orient_from_yaw_pitch(got_yaw, got_pitch);
                let forward = orient * DVec3::NEG_Z;
                let rebuilt_forward = rebuilt * DVec3::NEG_Z;
                // THE TOLERANCE IS DERIVED, not picked. Recovering a heading uses `asin`, whose
                // error is amplified by `1/cos(pitch)` — and at the pitch limit you are looking very
                // nearly straight down, where "which way is forward" is genuinely ill-conditioned.
                // So the bound is one double-precision step amplified by exactly that conditioning,
                // with a factor of two of headroom. Away from the pole the measured error is ~1e-16;
                // AT the pole it is ~1.4e-12, which this bound admits and a fixed 1e-12 did not.
                let bound = 2.0 * f64::EPSILON / limit.cos();
                let err = (forward - rebuilt_forward).length();
                assert!(
                    err < bound,
                    "facing lost by {err} (bound {bound}): yaw {yaw} pitch {pitch} rebuilt as {got_yaw} {got_pitch}"
                );
            }
        }
    }
}
