//! ★ SPEED-AWARE LOADING (ruling B380, the owner: *"Speed aware loading please"*) — the ground is asked for WHERE THE EYE
//! WILL BE (B86 item 4's send-ahead on the client's side, on F9's bounded ask): a piece the eye will have left before it
//! could land is not built, and the ones on its path are asked first.
//!
//! Three pure parts, each a unit test, which the renderer wires (`vd_client_render::terrain`):
//!
//! - [`LandLatency`] — THE LAND LATENCY: how long a piece asked at the path's class takes from its request to its harvest,
//!   MEASURED on the lane ([`crate::chunks::ChunkLane::land_latency_s`]), the median of the pieces that landed within the
//!   window. A window in which nothing landed carries no reading, and the last one stands (the builders' capacity's own
//!   rule, [`crate::ask_pace::Throughput`]).
//! - [`ahead_point`] — THE EYE AHEAD: the drawn eye carried along its own measured motion by that latency, and never past
//!   the drawn ground (a descent's lead stops where its path meets the ground).
//! - [`leave_unasked`] — THE PASSED NEVER: a wanted piece the eye will have left before it could land
//!   ([`crate::ladder_view::WantedSet::is_passing`]) is not asked — unless it is a piece of the eye's own columns (B373's
//!   landing), or no drawn ground stands over it (the current place is never left bare).
//!
//! ★ AN ASK, NEVER A POSE. The eye ahead chooses which ground the builders make first and which they skip; nothing is drawn
//! at it, and no pose, velocity or entity state the picture shows is derived from it — the picture still interpolates
//! delivered poses on the buffer (the crate's binding mandate). Its motion is the bounded ask's own reading: the direction
//! of the two delivered eyes (the drawn and the lead cursor's) and the held speed (`crate::ask_pace::PeakHold`).
//!
//! **Example.** The pilot descends at 400 m/s, 4 km over the plain; a piece asked at the path's class lands 1.6 s after its
//! request. The eye ahead stands 640 m lower along the descent. The pieces the eye wants now but will not want there — the
//! rung-3 ground under it, whose finer rung-2 ground the eye ahead wants — are left to the drawn rung-4 ground over them
//! (its quarter open, at its own height), and the rung-2 pieces are asked now, so they land as the eye reaches them.

use std::collections::VecDeque;

use crate::ladder_view::Column;

/// ★ THE PATH'S CLASS of a request priority (the layout of [`crate::ladder_view::WantedSet::priority_of`]: the class in the
/// top two bits): nought — the urgent ground, the eye's own columns (`crate::stand_in::eye_priority`) and the stand-ins
/// (`crate::stand_in::stand_in_priority`). The pieces on the eye's path are asked at it, so its latency is the lead's.
#[must_use]
pub fn on_path_class(priority: u32) -> bool {
    priority >> 30 == 0
}

/// ★ THE LAND LATENCY (ruling B380): the seconds from a piece's request at the path's class to its harvest, the median of
/// the pieces that landed within the window.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct LandLatency {
    /// Each landing in the window: the moment it landed and its latency, seconds, oldest first.
    samples: VecDeque<(f64, f64)>,
    /// The median of the window as the last landings left it; `None` before the first.
    value: Option<f64>,
}

impl LandLatency {
    /// THE LANDINGS OF ONE HARVEST at `landed_s`, each a latency in seconds: the window's samples older than `window_s`
    /// before it are dropped, and the median read again. A harvest with no landing carries no reading: the last stands.
    pub fn note(&mut self, landed_s: f64, latencies_s: &[f64], window_s: f64) {
        if latencies_s.is_empty() {
            return;
        }
        self.samples
            .extend(latencies_s.iter().map(|l| (landed_s, l.max(0.0))));
        while self
            .samples
            .front()
            .is_some_and(|(at, _)| landed_s - at > window_s)
        {
            self.samples.pop_front();
        }
        let mut sorted: Vec<f64> = self.samples.iter().map(|(_, l)| *l).collect();
        sorted.sort_by(f64::total_cmp);
        self.value = median_of(&sorted);
    }

    /// The median latency, seconds; `None` before any piece landed.
    #[must_use]
    pub fn value(&self) -> Option<f64> {
        self.value
    }

    /// The landings the window holds.
    #[must_use]
    pub fn samples(&self) -> usize {
        self.samples.len()
    }
}

/// The median of sorted values (the mean of the two middle ones for an even count); `None` for none.
fn median_of(sorted: &[f64]) -> Option<f64> {
    let n = sorted.len();
    let mid = n / 2;
    match n {
        0 => None,
        _ if n % 2 == 1 => Some(sorted[mid]),
        _ => Some(0.5 * (sorted[mid - 1] + sorted[mid])),
    }
}

/// ★ THE EYE'S HEADING (ruling B380): the unit direction from the drawn eye to the lead eye (two delivered poses, the
/// bounded ask's own pair), or `last` where the two stand on one point (the lead's sawtooth at its foot).
#[must_use]
pub fn heading(eye: [f64; 3], lead: [f64; 3], last: Option<[f64; 3]>) -> Option<[f64; 3]> {
    let d = [lead[0] - eye[0], lead[1] - eye[1], lead[2] - eye[2]];
    let len = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
    if len > 0.0 {
        Some([d[0] / len, d[1] / len, d[2] / len])
    } else {
        last
    }
}

/// ★ THE EYE AHEAD (ruling B380): where the drawn eye `eye` will stand `seconds` from now, moving along `heading` at
/// `speed_mps` (the bounded ask's held speed) — and NEVER PAST THE DRAWN GROUND: where the path meets the ground (`ground_m`
/// reads the drawn ground's radius along a unit direction), the eye ahead stops there, found by halving to
/// `resolution_m` (the finest cell: a finer answer asks no other piece). An eye already under the ground stays where it is.
///
/// Only the end and the eye are judged against the ground: a straight path that dips under a crest between them and
/// rises out again is not stopped (a hull flies over the crest, never through it; the descent's floor stands an eye under
/// the ground on it, `crate::ladder_view::floored_altitude_m`).
#[must_use]
pub fn ahead_point(
    eye: [f64; 3],
    heading: [f64; 3],
    speed_mps: f64,
    seconds: f64,
    ground_m: &dyn Fn([f64; 3]) -> f64,
    resolution_m: f64,
) -> [f64; 3] {
    let reach = (speed_mps * seconds).max(0.0);
    let at = |s: f64| {
        [
            eye[0] + heading[0] * reach * s,
            eye[1] + heading[1] * reach * s,
            eye[2] + heading[2] * reach * s,
        ]
    };
    // The height over the drawn ground at a point (negative under it); a point at the centre is under everything.
    let over = |p: [f64; 3]| {
        let len = (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt();
        if len > 0.0 {
            len - ground_m([p[0] / len, p[1] / len, p[2] / len])
        } else {
            -1.0
        }
    };
    if (reach == 0.0) | (over(at(1.0)) >= 0.0) | (over(eye) < 0.0) {
        return at(f64::from(u8::from(over(eye) >= 0.0)));
    }
    // The eye stands over the ground and the end under it: halve the path until the crossing is known to the resolution.
    let (mut lo, mut hi) = (0.0f64, 1.0f64);
    while (hi - lo) * reach > resolution_m.max(f64::MIN_POSITIVE) {
        let mid = 0.5 * (lo + hi);
        if over(at(mid)) >= 0.0 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    at(lo)
}

/// ★ THE PASSED NEVER, AND ITS GUARD (ruling B380): whether a wanted piece not yet resident is LEFT UNASKED — the eye will
/// have left it before it could land (`passing`, [`crate::ladder_view::WantedSet::is_passing`]), it is no piece of a column
/// the eye stands over (`eye_first`, B373's landing: those are asked first, always), and DRAWN GROUND COVERS IT: a coarser
/// column over it is in the picture (`drawn`, the nearest up the ladder, [`crate::arrival::covering_column`]), so its place
/// shows that ground at its own height (the open quarter) instead of nothing. A piece with no drawn ground over it is
/// asked, as every wanted piece was before.
#[must_use]
pub fn leave_unasked(
    passing: bool,
    eye_first: bool,
    drawn: &dyn Fn(Column) -> bool,
    key: vd_terrain::chunk::ChunkKey,
    rungs: u8,
) -> bool {
    passing && !eye_first && crate::arrival::covering_column(drawn, key, rungs).is_some()
}

#[cfg(test)]
mod tests {
    use super::*;
    use vd_seed::bend::Face;
    use vd_terrain::chunk::ChunkKey;

    #[test]
    fn the_path_class_is_the_top_two_bits_nought() {
        assert!(on_path_class(0));
        assert!(on_path_class(crate::stand_in::eye_priority(ChunkKey {
            face: Face::PosX,
            rung: 3,
            x: 0,
            y: 0,
            z: 0,
        })));
        assert!(on_path_class((1 << 30) - 1));
        assert!(!on_path_class(1 << 30));
        assert!(!on_path_class(2 << 30));
    }

    /// ★ THE LATENCY IS THE WINDOW'S MEDIAN, AND A HARVEST WITH NO LANDING KEEPS IT: one slow piece does not carry the
    /// lead; landings older than the window leave it; nothing landed reads nothing.
    #[test]
    fn the_land_latency_is_the_median_of_the_window_and_holds_through_an_empty_harvest() {
        let mut l = LandLatency::default();
        assert_eq!(l.value(), None);
        l.note(0.0, &[], 1.0);
        assert_eq!(l.value(), None);
        assert_eq!(l.samples(), 0);
        // Odd count: the middle one, never the mean (one slow piece among five).
        l.note(10.0, &[0.2, 0.3, 9.0, 0.25, 0.35], 1.0);
        assert_eq!(l.value(), Some(0.3));
        assert_eq!(l.samples(), 5);
        // A harvest with no landing: the last reading stands.
        l.note(30.0, &[], 1.0);
        assert_eq!(l.value(), Some(0.3));
        // Later landings: the old ones leave the window; an even count reads the two middle ones' mean.
        l.note(11.5, &[1.0, 2.0], 1.0);
        assert_eq!(l.samples(), 2);
        assert_eq!(l.value(), Some(1.5));
        // A negative latency (a clock that went back) reads nought.
        l.note(11.6, &[-1.0], 1.0);
        assert_eq!(l.value(), Some(1.0));
        assert_eq!(median_of(&[]), None);
    }

    #[test]
    fn the_heading_is_the_delivered_pair_s_direction_or_the_last_one() {
        assert_eq!(
            heading([0.0, 0.0, 0.0], [0.0, 3.0, 4.0], None),
            Some([0.0, 0.6, 0.8])
        );
        let last = Some([1.0, 0.0, 0.0]);
        assert_eq!(heading([5.0, 5.0, 5.0], [5.0, 5.0, 5.0], last), last);
        assert_eq!(heading([5.0, 5.0, 5.0], [5.0, 5.0, 5.0], None), None);
    }

    /// A flat ground at radius `r` in every direction.
    fn sphere(r: f64) -> impl Fn([f64; 3]) -> f64 {
        move |_| r
    }

    fn dist(a: [f64; 3], b: [f64; 3]) -> f64 {
        ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt()
    }

    /// ★ THE LEAD FROM THE VELOCITY AND THE LATENCY: the eye carried along its heading by speed × latency.
    #[test]
    fn the_eye_ahead_is_the_eye_carried_by_its_speed_over_the_latency() {
        let r = 1_000_000.0;
        let eye = [r + 5_000.0, 0.0, 0.0];
        // Level flight, along the ground: 400 m/s for 1.5 s is 600 m.
        let level = ahead_point(eye, [0.0, 1.0, 0.0], 400.0, 1.5, &sphere(r), 1.0);
        assert_eq!(level, [r + 5_000.0, 600.0, 0.0]);
        // A still eye, or no time, stays where it is.
        assert_eq!(
            ahead_point(eye, [0.0, 1.0, 0.0], 0.0, 1.5, &sphere(r), 1.0),
            eye
        );
        assert_eq!(
            ahead_point(eye, [0.0, 1.0, 0.0], 400.0, 0.0, &sphere(r), 1.0),
            eye
        );
        // A climb is never stopped.
        let up = ahead_point(eye, [1.0, 0.0, 0.0], 400.0, 10.0, &sphere(r), 1.0);
        assert_eq!(up, [r + 9_000.0, 0.0, 0.0]);
    }

    /// ★ BOUNDED AT THE GROUND: a descent's lead stops where its path meets the drawn ground, to the finest cell.
    #[test]
    fn a_descent_s_lead_stops_at_the_ground() {
        let r = 1_000_000.0;
        let eye = [r + 2_000.0, 0.0, 0.0];
        // 500 m/s straight down for 6 s would be 1 km under the ground: it stops on it, within a metre.
        let down = ahead_point(eye, [-1.0, 0.0, 0.0], 500.0, 6.0, &sphere(r), 1.0);
        assert!(down[0] >= r, "the lead went under the ground: {down:?}");
        assert!(down[0] - r <= 1.0, "the lead stopped short: {down:?}");
        // A slanted descent stops on the ground along its own line, past the eye's foot.
        let heading = [-0.6, 0.8, 0.0];
        let slant = ahead_point(eye, heading, 500.0, 60.0, &sphere(r), 1.0);
        let len = dist(slant, [0.0; 3]);
        assert!(
            (len - r).abs() <= 1.0,
            "the slanted lead ends {len} from the centre"
        );
        assert!(slant[1] > 0.0);
        // Its own line: the lead lies on the eye's heading.
        let along = dist(slant, eye);
        assert!(dist(slant, [eye[0] - 0.6 * along, 0.8 * along, 0.0]) < 1e-6);
        // An eye already under the drawn ground stays where it is (the descent's floor stands it on the ground).
        let under = [r - 10.0, 0.0, 0.0];
        assert_eq!(
            ahead_point(under, [0.0, 1.0, 0.0], 500.0, 6.0, &sphere(r), 1.0),
            under
        );
        // An eye at the body's centre is under everything.
        assert_eq!(
            ahead_point([0.0; 3], [1.0, 0.0, 0.0], 500.0, 6.0, &sphere(r), 1.0),
            [0.0; 3]
        );
        // A ground that rises ahead (about 1.5 m a metre): the lead stops at that ground, not the sphere's — over it, and
        // a resolution further along its line under it.
        let hill = |d: [f64; 3]| r + 1_500.0 * d[1].max(0.0) * 1_000.0;
        let over = |p: [f64; 3]| {
            let len = dist(p, [0.0; 3]);
            len - hill([p[0] / len, p[1] / len, p[2] / len])
        };
        let over_hill = ahead_point(eye, [0.0, 1.0, 0.0], 500.0, 10.0, &hill, 1.0);
        assert!(over(over_hill) >= 0.0);
        assert!(over([over_hill[0], over_hill[1] + 1.0, over_hill[2]]) < 0.0);
        assert!(
            over_hill[1] > 1_000.0,
            "the lead stopped at the eye: {over_hill:?}"
        );
    }

    fn key(rung: u8, x: i32, y: i32) -> ChunkKey {
        ChunkKey {
            face: Face::PosX,
            rung,
            x,
            y,
            z: 0,
        }
    }

    /// ★ THE PASSED NEVER, AND NO HOLE: a passing piece under drawn ground is left unasked; one with nothing drawn over it,
    /// one of the eye's own columns, and one not passing are asked.
    #[test]
    fn a_passing_piece_is_left_only_where_drawn_ground_stands_over_it() {
        let rungs = 6;
        // The rung-3 column over key(1, 4, 4) — (1, 1) — is drawn; nothing else is.
        let drawn = |c: Column| (c.rung == 3) & (c.x == 1) & (c.y == 1);
        let nothing = |_: Column| false;
        let k = key(1, 4, 4);
        assert!(leave_unasked(true, false, &drawn, k, rungs));
        // No hole: nothing drawn over it — asked.
        assert!(!leave_unasked(true, false, &nothing, k, rungs));
        // The eye's own column (B373): asked.
        assert!(!leave_unasked(true, true, &drawn, k, rungs));
        // Not passing: asked.
        assert!(!leave_unasked(false, false, &drawn, k, rungs));
        // A piece elsewhere on the face, with no drawn ground over it: asked.
        assert!(!leave_unasked(true, false, &drawn, key(1, 40, 40), rungs));
    }
}
