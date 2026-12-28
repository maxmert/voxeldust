//! ★ S1.9 PART 2's GATES OF THE FACING (PH32; the step 1 plan's §3.31 gates 1 and 2, every stand and every tolerance
//! written before the build and the run): the facing is carried by the smallest turn of the up (G-HEADING, cure 2), and
//! an arrival takes the realm's up (G-LOOK-ARRIVAL, cure 4). The rigs run the pure step (`stub::walker::walker_step`) on
//! the home planet's field, its told turn, its level and its plain ground, at the game's step.

use super::*;

/// The stand `d` metres of arc from the realm's −Y point, on the equator of the turn's axis (the direction
/// `(sin θ, −cos θ, 0)` with `θ = d / R`), with the walker's feet on the floor.
fn near_minus_y(d: f64) -> DVec3 {
    let theta = d / HOME_LEVEL_M;
    let dir = DVec3::new(theta.sin(), -theta.cos(), 0.0);
    dir * floor_at(&Round::PLAIN, dir * HOME_LEVEL_M)
}

/// A walker at `at` with `walker`'s records, its look toward −Z (the yaw derived in its up's frame), then turned `turn`
/// rad more about its up and pitched `pitch` rad.
fn looking_minus_z(at: DVec3, walker: Walker, turn: f64, pitch: f64) -> Dot {
    let mut dot = walker_at(at, walker);
    let (yaw, _) = kinematics::yaw_pitch_in_frame(dot.up, DQuat::IDENTITY);
    dot.yaw = yaw + turn;
    dot.pitch = pitch;
    dot.pose.orient = kinematics::orient_in_frame(dot.up, dot.yaw, dot.pitch);
    dot
}

/// The gaze of a walker: its facing's forward.
fn gaze(dot: &Dot) -> DVec3 {
    dot.pose.orient * DVec3::NEG_Z
}

/// The look's pitch against the walker's level: `asin(gaze · up)`.
fn pitch_on_level(dot: &Dot) -> f64 {
    gaze(dot).dot(dot.up).clamp(-1.0, 1.0).asin()
}

/// The angle between two directions, radians (exact for small angles, unlike `acos`).
fn angle(a: DVec3, b: DVec3) -> f64 {
    a.cross(b).length().atan2(a.dot(b))
}

/// What a walk reads: the worst distance of a place from the plane of the first step (through the realm's centre, the
/// place and the velocity after the first step), the worst change of the look's pitch against the level from its first
/// value, and the distance travelled.
fn heading_of(mut dot: Dot, stick: [f32; 3], steps: u64) -> (f64, f64, f64) {
    let ambient = home();
    let pitch0 = pitch_on_level(&dot);
    let start = at_of(&dot);
    step(&mut dot, 1, stick, &ambient, Some(&Round::PLAIN)).expect("the walker steps");
    let normal = at_of(&dot).cross(dot.pose.vel).normalize();
    let mut pitch_off = (pitch_on_level(&dot) - pitch0).abs();
    let mut off = 0.0_f64;
    for k in 2..=steps {
        step(&mut dot, k, stick, &ambient, Some(&Round::PLAIN)).expect("the walker steps");
        off = off.max(normal.dot(at_of(&dot)).abs());
        pitch_off = pitch_off.max((pitch_on_level(&dot) - pitch0).abs());
    }
    (off, pitch_off, (at_of(&dot) - start).length())
}

/// ★ G-HEADING (§3.31 gate 1; cure 2). On the home planet's floor, 10 m, 100 m and 1 km from the realm's −Y point on the
/// equator of the turn's axis, a walker looks toward −Z and walks the full stick forward with the switch off for 500
/// steps; at 100 m a walk with the look turned 0.7 rad and pitched 0.3 rad, and a cruise 10 m over the floor with the
/// switch on, the same look, 100 steps. THE TOLERANCES: every place within 1 mm of the plane of the first step; the
/// look's pitch against the level within 10⁻⁹ rad of its first value at every step. Every row is read before one
/// assertion; each case travels at least 10 m (the rig's own guard).
#[test]
fn g_heading_a_still_look_walks_a_great_circle_at_every_place() {
    let cruise_start = {
        let floor = near_minus_y(100.0);
        floor + floor.normalize() * 10.0
    };
    let cases: [(&str, Dot, u64); 5] = [
        (
            "a walk 10 m from −Y",
            looking_minus_z(near_minus_y(10.0), login(), 0.0, 0.0),
            500,
        ),
        (
            "a walk 100 m from −Y",
            looking_minus_z(near_minus_y(100.0), login(), 0.0, 0.0),
            500,
        ),
        (
            "a walk 1 km from −Y",
            looking_minus_z(near_minus_y(1_000.0), login(), 0.0, 0.0),
            500,
        ),
        (
            "a walk 100 m from −Y, the look turned 0.7 rad and pitched 0.3 rad",
            looking_minus_z(near_minus_y(100.0), login(), 0.7, 0.3),
            500,
        ),
        (
            "a cruise 10 m up, 100 m from −Y, the look turned 0.7 rad and pitched 0.3 rad",
            looking_minus_z(cruise_start, switched_on(), 0.7, 0.3),
            100,
        ),
    ];
    let rows: Vec<(String, bool)> = cases
        .into_iter()
        .map(|(name, dot, steps)| {
            let (off, pitch_off, travel) = heading_of(dot, [1.0, 0.0, 0.0], steps);
            let row = format!(
                "{name}: off the plane {off:.3e} m (1 mm); the pitch {pitch_off:.3e} rad (1e-9); travelled {travel:.3} m"
            );
            eprintln!("G-HEADING READING: {row}");
            (row, (off <= 1.0e-3) & (pitch_off <= 1.0e-9) & (travel >= 10.0))
        })
        .collect();
    let over: Vec<&String> = rows
        .iter()
        .filter(|(_, within)| !within)
        .map(|(row, _)| row)
        .collect();
    assert_eq!(
        over,
        Vec::<&String>::new(),
        "G-HEADING: the rows past the tolerance"
    );
}

/// ★ G-LOOK-ARRIVAL (§3.31 gate 2; cure 4). A walker hovers 10 m over the plain at the gate's place (`+X`), its switch on
/// and still. It adopts the facing `orient_in_frame(level_up, 2.5, 0.4)` by `Dot::adopt_pose` (`level_up` the realm's
/// up at the step's first instant) and takes one hold step. THE TOLERANCES: the forward turns by at most 10⁻⁹ rad; the
/// pitch against the level is 0.4 rad within 10⁻⁹ rad.
#[test]
fn g_look_arrival_an_arrival_keeps_its_look_on_the_realms_level() {
    let ambient = home();
    let floor = DVec3::X * floor_at(&Round::PLAIN, DVec3::X * HOME_LEVEL_M);
    let at = floor + DVec3::X * 10.0;
    let mut dot = walker_at(at, switched_on());
    let instants = (
        kinematics::secs_since_epoch(100, 1.0 / GAME_DT),
        kinematics::secs_since_epoch(101, 1.0 / GAME_DT),
    );
    let level_up = -(ambient.pull_at_time(at, instants.0)
        + vd_core::law::centrifugal(home_turn(), at))
    .normalize();
    let look = kinematics::orient_in_frame(level_up, 2.5, 0.4);
    let record = StampedPose {
        orient: look,
        ..dot.pose
    };
    dot.adopt_pose(record);
    let realm = WalkerRealm {
        ambient: &ambient,
        ground: Some(&Round::PLAIN),
        coming: false,
        instants,
        dt_s: GAME_DT,
        // An arrival's first step is a step of its catch-up.
        catching_up: true,
        spin: DVec3::ZERO,
        at_the_seam: false,
    };
    walker_step(&mut dot, Intent::Hold, &realm).expect("the walker steps");
    let turned = angle(look * DVec3::NEG_Z, gaze(&dot));
    let pitch = pitch_on_level(&dot);
    eprintln!(
        "G-LOOK-ARRIVAL READING: the forward turned {turned:.3e} rad (1e-9); the pitch against the level {pitch:.12} rad \
         (0.4 ± 1e-9); the walker moved {:.3e} m",
        (at_of(&dot) - at).length()
    );
    assert_eq!(
        ((turned <= 1.0e-9), ((pitch - 0.4).abs() <= 1.0e-9)),
        (true, true),
        "the forward turned {turned} rad, the pitch {pitch} rad"
    );
}

/// The two instants of an arrival's first step in these rigs (the gate's ticks 100 and 101).
fn promote_instants() -> (f64, f64) {
    (
        kinematics::secs_since_epoch(100, 1.0 / GAME_DT),
        kinematics::secs_since_epoch(101, 1.0 / GAME_DT),
    )
}

/// One arrival of G-LOOK-PROMOTE: a walker at `at`, its switch on and still, adopts `crossed` (`Dot::adopt_pose`), takes
/// `look` before its first step when one is given (`stub::dot::apply_look`, the one path of an input's look), forgets the
/// look's sum when `forget` holds (the rule before the rider), and takes one hold step of its catch-up in `ambient` on
/// `ground`. The dot after the look (before the step), and after the step.
fn promote_arrival(
    ambient: &Ambient,
    ground: Option<&dyn Ground>,
    at: DVec3,
    crossed: DQuat,
    look: Option<[f64; 2]>,
    forget: bool,
) -> (Dot, Dot) {
    promote_turning(ambient, ground, (at, crossed), look, forget, DVec3::ZERO)
}

/// [`promote_arrival`] of a walker at `at.0` with the facing `at.1`, whose body turns on in space by `spin` rad/s.
fn promote_turning(
    ambient: &Ambient,
    ground: Option<&dyn Ground>,
    (at, crossed): (DVec3, DQuat),
    look: Option<[f64; 2]>,
    forget: bool,
    spin: DVec3,
) -> (Dot, Dot) {
    let mut dot = walker_at(at, switched_on());
    let record = StampedPose {
        orient: crossed,
        ..dot.pose
    };
    dot.adopt_pose(record);
    if let Some(look) = look {
        crate::stub::dot::apply_look(&mut dot, look);
    }
    if forget {
        dot.walker_mut().looked = None;
    }
    let looked = dot;
    let realm = WalkerRealm {
        ambient,
        ground,
        coming: false,
        instants: promote_instants(),
        dt_s: GAME_DT,
        // An arrival's first step is a step of its catch-up.
        catching_up: true,
        spin,
        at_the_seam: false,
    };
    walker_step(&mut dot, Intent::Hold, &realm).expect("the walker steps");
    (looked, dot)
}

/// ★ THE LOOK SINCE THE LANDING ACTS ON A BODY THAT TURNS ON IN SPACE (F8-16a, the step 1 plan's §3.124 item 4; written after a
/// control showed that no gate held it). The stand of G-LOOK-PROMOTE: the walker's body turned at 0.7 rad/s with the hull that
/// it left. One takes no look before its first step, and one takes 10° of yaw and 5° of pitch. After that step the second one
/// is the first one with the look added, within 10⁻¹² rad.
///
/// **Example.** A player floats out of a ship that rolls, down to a planet, and moves the mouse in the ticks between. The view
/// turns by what the mouse said, and by nothing else.
#[test]
fn g_look_promote_a_look_acts_on_a_body_that_turns_on_in_space() {
    let ambient = home();
    let at = DVec3::X * (floor_at(&Round::PLAIN, DVec3::X * HOME_LEVEL_M) + 10.0);
    let crossed = kinematics::orient_in_frame(DVec3::X, 2.5, 0.1);
    let spin = DVec3::new(0.3, 0.6, -0.2);
    let look = [10.0_f64.to_radians(), 5.0_f64.to_radians()];
    let lands = |look| {
        promote_turning(
            &ambient,
            Some(&Round::PLAIN),
            (at, crossed),
            look,
            false,
            spin,
        )
        .1
    };
    let (still, looked) = (lands(None), lands(Some(look)));
    let want = kinematics::orient_in_frame(still.up, still.yaw + look[0], still.pitch + look[1]);
    let off = [DVec3::NEG_Z, DVec3::Y].map(|axis| angle(looked.pose.orient * axis, want * axis));
    assert!(off.iter().all(|off| *off <= 1.0e-12), "{off:?}");
}

/// ★ IN SPACE A LOOK TURNS A BODY THAT TURNED ON ABOUT ITS OWN UP (F8-16a, the step 1 plan's §3.124 item 4; written after a
/// control showed that no gate held it). A body comes out of a hull that rolls, and turns on by 0.7 rad/s in five steps of
/// its gap. Nothing pulls there. Then it looks 10° to the side and 5° up: its view turns by that in its own axes, within
/// 10⁻⁹ rad. (The body hangs head down against the realm's own up, so it keeps its own: rule 18. ★ CORRECTED: it leaned 97°
/// back, and there the up that its facing allows nearest to the deck's is not its own.)
///
/// **Example.** A player floats out of a ship that rolls. The first move of the mouse outside turns the view as the mouse
/// says. Without the rule the view also rolled back to the up that it had in the ship's door.
#[test]
fn g_look_in_space_a_look_turns_a_body_that_turned_on_about_its_own_up() {
    let ambient = vacuum();
    let spin = DVec3::new(0.3, 0.6, -0.2);
    let mut dot = walker_at(DVec3::new(30.0, 4.0, -7.0), switched_on());
    let record = StampedPose {
        orient: kinematics::orient_in_frame(DVec3::NEG_Y, 2.5, 0.1),
        ..dot.pose
    };
    dot.adopt_pose(record);
    let realm = WalkerRealm {
        ambient: &ambient,
        ground: None,
        coming: false,
        instants: promote_instants(),
        dt_s: GAME_DT,
        catching_up: true,
        spin,
        at_the_seam: false,
    };
    for _ in 0..5 {
        walker_step(&mut dot, Intent::Hold, &realm).expect("the walker steps");
    }
    let faced = dot.pose.orient;
    let look = [10.0_f64.to_radians(), 5.0_f64.to_radians()];
    crate::stub::dot::apply_look(&mut dot, look);
    let own_up = faced * DVec3::Y;
    assert_eq!(
        kinematics::up_beside(faced, DVec3::Y),
        own_up,
        "the fixture"
    );
    let (yaw, pitch) = kinematics::yaw_pitch_in_frame(own_up, faced);
    let want = kinematics::orient_in_frame(own_up, yaw + look[0], pitch + look[1]);
    let off = [DVec3::NEG_Z, DVec3::Y].map(|axis| angle(dot.pose.orient * axis, want * axis));
    let turned = angle(record.orient * DVec3::Y, own_up);
    assert!(
        turned > 0.01,
        "the fixture: the body's up turned by {turned} rad"
    );
    assert!(off.iter().all(|off| *off <= 1.0e-9), "{off:?}");
}

/// ★ G-LEVEL, THE DECK (F8-16a, ruling PH83; the step 1 plan's §3.124 item 3b, rule 18; written before its run): WHOEVER STEPS
/// ABOARD WITH A LOOK DOWN STANDS LEVEL ON THE DECK. In a ship nothing pulls. A walker lands there with each of eight
/// headings and five pitches. Required, after its first step:
/// (1) its up is the deck's, and its look's angles are the ones that the facing has against the deck, within 10⁻¹²; the
/// facing is the one that landed, bit for bit;
/// (2) a look of 10° to the side and 5° up since the landing turned it about the deck's up, within 10⁻¹²;
/// (3) where its body turned on in space beside a ship that rolls, its up is the one that its facing then allows nearest to
/// the deck's, within 10⁻¹².
///
/// PREDICTED on the rule before (the up of the facing itself): FAILS in (1) at each pitch but nought, by the pitch, 40° at
/// most; and in (2) and (3).
///
/// **Example.** A player on the home planet looks 40° down to the sill and walks into a parked ship. The floor of the ship is
/// level, and the player's eye stands 1.8 m over it. Before, the ship stood 40° askew for the whole stay.
#[test]
fn g_level_the_deck_is_level_for_whoever_steps_aboard_with_a_look_down() {
    const LOOK: [f64; 2] = [0.174_532_925, 0.087_266_463];
    let deck = vacuum();
    let at = DVec3::new(3.0, 1.0, -2.0);
    let rolls = DVec3::new(0.3, 0.2, -0.5);
    let pitches = [-40.0, -15.0, 0.0, 20.0, 60.0_f64].map(f64::to_radians);
    let (mut askew, mut turned) = (0.0_f64, 0.0_f64);
    for (heading, pitch) in
        (0..8).flat_map(|k| pitches.map(|pitch| (f64::from(k) * 0.7 - 2.6, pitch)))
    {
        let crossed = kinematics::orient_in_frame(DVec3::Y, heading, pitch);
        let (_, aboard) = promote_arrival(&deck, None, at, crossed, None, false);
        askew = askew.max(angle(aboard.up, DVec3::Y));
        askew = askew.max((aboard.pitch - pitch).abs());
        turned += (aboard.pose.orient - crossed).length();
        let (_, looked) = promote_arrival(&deck, None, at, crossed, Some(LOOK), false);
        let wants = kinematics::orient_in_frame(DVec3::Y, heading + LOOK[0], pitch + LOOK[1]);
        for axis in [DVec3::Y, DVec3::NEG_Z] {
            askew = askew.max(angle(looked.pose.orient * axis, wants * axis));
        }
        let (_, on) = promote_turning(&deck, None, (at, crossed), None, false, rolls);
        let faces = kinematics::turned(crossed, rolls, GAME_DT);
        askew = askew.max(angle(on.up, kinematics::up_beside(faces, DVec3::Y)));
        askew = askew.max(angle(on.pose.orient * DVec3::NEG_Z, faces * DVec3::NEG_Z));
    }
    let degrees = askew.to_degrees();
    assert!(askew <= 1.0e-12, "[G-LEVEL] {degrees}° askew at most");
    assert_eq!(turned, 0.0, "[G-LEVEL] the facing is the one that landed");
}

/// ★ G-LEVEL, STRAIGHT UP (rule 18; written before its run, after a random story of the camera had shown the fault): whoever
/// looks straight up or straight down as they step aboard stands level on the deck too: their up is the deck's within
/// 10⁻¹², and the facing is the one that landed, bit for bit. PREDICTED on the text before: FAILS by 90°.
///
/// **Example.** A player looks up at the hull of a ship while they walk in under its ramp. Before, the ship lay on its side for
/// the whole stay.
#[test]
fn g_level_whoever_looks_straight_up_stands_level_on_the_deck_too() {
    let at = DVec3::new(3.0, 1.0, -2.0);
    let limit = kinematics::PITCH_LIMIT;
    for (heading, pitch) in
        (0..8).flat_map(|k| [-limit, limit].map(|p| (f64::from(k) * 0.7 - 2.6, p)))
    {
        let crossed = kinematics::orient_in_frame(DVec3::Y, heading, pitch);
        let (_, aboard) = promote_arrival(&vacuum(), None, at, crossed, None, false);
        let askew = angle(aboard.up, DVec3::Y);
        assert!(askew <= 1.0e-12, "{}° askew", askew.to_degrees());
        assert_eq!(aboard.pose.orient, crossed);
    }
}

/// ★ G-LEVEL, STRAIGHT DOWN TO A PLANET (rule 18; written before its run, after the camera's gate of such a look had shown the
/// fault): a player falls out of space into the home planet's realm and looks down at its middle, straight down and up to
/// 8.6° beside it, with twelve headings of the picture. The planet's level is a new one, so the body's right-hand side comes to
/// it. Required, behind the first step:
/// (1) the whole picture turned by as little as that needs: by the tilt of its right-hand side, by six times that tilt about
/// the look, and by what the look stood past straight down (each look stops 10⁻⁴ rad before it);
/// (2) a look 17° beside straight down stays within 10⁻⁹ rad, and the picture rolls about it.
///
/// PREDICTED on the text before (the heading is the one of the look's level part, whatever is left of it): FAILS in (1) by up to
/// 180°; (2) holds.
///
/// **Example.** A player drops from a station and looks straight down at the coast. At the planet's edge the coast turned
/// round in the picture. Now it stands still.
#[test]
fn g_level_whoever_falls_to_a_planet_looking_straight_down_keeps_the_picture() {
    let ambient = home();
    let at = DVec3::X * (floor_at(&Round::PLAIN, DVec3::X * HOME_LEVEL_M) + 10.0);
    let first = promote_instants().0;
    let pull = ambient.pull_at_time(at, first) + vd_core::law::centrifugal(home_turn(), at);
    let level = -pull.normalize();
    let down = kinematics::orient_in_frame(level, 0.0, -std::f64::consts::FRAC_PI_2);
    let mut worst = 0.0_f64;
    for (heading, side) in (0..12).flat_map(|k| (0..4).map(move |side| (k, side))) {
        for off in [0.0, 1.0e-6, 1.0e-4, 1.0e-2, 0.15, 0.3] {
            let leans = DQuat::from_rotation_z(f64::from(side) * 1.3) * DVec3::X;
            let crossed = down
                * DQuat::from_rotation_z(f64::from(heading) * 0.52)
                * DQuat::from_axis_angle(leans, off);
            let (_, falls) =
                promote_arrival(&ambient, Some(&Round::PLAIN), at, crossed, None, false);
            let faces = falls.pose.orient;
            assert!(
                (faces * DVec3::X).dot(falls.up).abs() <= 1.0e-12,
                "it does not roll"
            );
            let looks = crossed * DVec3::NEG_Z;
            let moved = angle(looks, faces * DVec3::NEG_Z);
            if off > 0.2 {
                assert!(moved <= 1.0e-9, "(2) {heading}, {side}: {moved}");
                continue;
            }
            let right = crossed * DVec3::X;
            let tilt = right.dot(level).abs().asin();
            let past = looks.dot(level.cross(right)).min(0.0).abs().asin();
            let rolls = (5.7 * tilt.tan()).min(1.0).asin();
            let turned = kinematics_turn(crossed, faces);
            let more = turned - (tilt + rolls + past + 2.0e-4);
            worst = worst.max(more);
        }
    }
    assert!(worst <= 0.0, "(1) by {}° more", worst.to_degrees());
}

/// ★ G-LEVEL, STRAIGHT DOWN WHILE THE BODY TURNS ON (rule 18; written after a control showed that no gate held it): a player
/// leaves a ship that rolls, 10 km/s over the home planet, and looks straight down. In the first step behind the hand-over the
/// body turns on by what the ship turned it, and then the level goes round the planet under it by 0.002°. Twelve headings of the
/// picture. Required: against the facing that the roll alone gives, the whole picture turned by at most seven times what the
/// level turned, and by what the look stands off straight down.
///
/// **Example.** A player lets go of a ship in low orbit and watches the ground right under their feet. The coast goes by as before,
/// and it does not turn round in the picture.
#[test]
fn g_level_whoever_turns_on_with_a_look_straight_down_keeps_the_picture() {
    let ambient = home();
    let at = DVec3::X * (HOME_LEVEL_M + 100_000.0);
    let instants = promote_instants();
    let pull = ambient.pull_at_time(at, instants.0) + vd_core::law::centrifugal(home_turn(), at);
    let level = -pull.normalize();
    let spin = DVec3::new(0.3, 0.6, -0.2);
    let realm = WalkerRealm {
        ambient: &ambient,
        ground: None,
        coming: false,
        instants,
        dt_s: GAME_DT,
        catching_up: true,
        spin,
        at_the_seam: false,
    };
    let mut worst = f64::NEG_INFINITY;
    for heading in 0..12 {
        let faces =
            kinematics::orient_in_frame(level, f64::from(heading) * 0.52, -kinematics::PITCH_LIMIT);
        let mut dot = walker_at(at, switched_on());
        let record = StampedPose {
            orient: kinematics::turned(faces, -spin, GAME_DT),
            vel: DVec3::Z * 10_000.0,
            ..dot.pose
        };
        dot.adopt_pose(record);
        walker_step(&mut dot, Intent::Hold, &realm).expect("the walker steps");
        let went = angle(level, dot.up);
        assert!(went > 2.0e-5, "the fixture: the level turned by {went} rad");
        let turned = kinematics_turn(faces, dot.pose.orient);
        worst = worst.max(turned - (7.0 * went + 2.0e-4));
    }
    assert!(worst <= 0.0, "by {}° more", worst.to_degrees());
}

/// How a ship turns in the gates of the up, degrees a second: a slow yaw, a quick one, a pilot's hard one, and one about an axis
/// that leans.
fn turns_of_a_ship() -> [DVec3; 4] {
    [
        DVec3::Y * 1.0_f64.to_radians(),
        DVec3::Y * -10.0_f64.to_radians(),
        DVec3::Y * 50.0_f64.to_radians(),
        DVec3::new(1.0, 1.0, -0.5).normalize() * 20.0_f64.to_radians(),
    ]
}

/// A ship that turns by `turn`, rad/s, and pulls nothing.
fn a_ship_that_turns(turn: DVec3) -> Ambient {
    Ambient {
        turn: Some(turn),
        ..vacuum()
    }
}

/// ★ G-LEVEL, WHO FLOATS (F8-16a, ruling PH83; the step 1 plan's §3.124 item 3b, rule 18; written before its run, after M32 and
/// M36 had shown the fault): A SHIP THAT TURNS DOES NOT LAY ITS PASSENGERS DOWN. A ship pulls nothing. A player lands in it 18 m
/// from its middle, looks 40° to the side and 23° down, and their suit holds them there. The ship turns, slowly, quickly and
/// about a leaning axis. For a second and a half the player stands, flies with `W`, and turns the mouse. Required, for each turn:
/// (1) from its first step on the player's up is the deck's within 10⁻¹² rad, and it stays bit for bit;
/// (2) after each step the player faces as the mouse said, about that up, within 10⁻¹² rad.
///
/// PREDICTED on the text before: FAILS in (1) with each turn, by about 90°: the push of the ship's turn, 5.5 mm/s² at one degree a
/// second, said that the up is the way to the ship's axis.
///
/// **Example.** A pilot yaws the ship by one degree a second. Before, each passenger lay on their side in the next tick, with the
/// head toward the ship's axis, and the pilot too.
#[test]
fn g_level_who_floats_in_a_ship_that_turns_stands_as_before() {
    const HEADING: [f64; 2] = [0.7, -0.4];
    const LOOK: [f64; 2] = [0.035, -0.009];
    let at = DVec3::new(18.0, 1.0, -3.0);
    let crossed = kinematics::orient_in_frame(DVec3::Y, HEADING[0], HEADING[1]);
    let mut askew = Vec::new();
    for turn in turns_of_a_ship() {
        let ship = a_ship_that_turns(turn);
        let (_, mut dot) = promote_arrival(&ship, None, at, crossed, None, false);
        let up = dot.up;
        let (mut worst, mut moved) = (angle(up, DVec3::Y), 0_u32);
        let mut looks = HEADING;
        for k in 1..=75 {
            let turns_the_mouse = k > 50;
            if turns_the_mouse {
                crate::stub::dot::apply_look(&mut dot, LOOK);
                looks = [looks[0] + LOOK[0], looks[1] + LOOK[1]];
            }
            let pushes = f32::from(u8::from(k > 25));
            step(&mut dot, k, [pushes, 0.0, 0.0], &ship, None).expect("the walker steps");
            moved += u32::from(dot.up != up);
            let wants = kinematics::orient_in_frame(DVec3::Y, looks[0], looks[1]);
            worst = worst.max(kinematics_turn(wants, dot.pose.orient));
        }
        askew.push((turn.length().to_degrees().round(), worst, moved));
    }
    assert!(
        askew
            .iter()
            .all(|(_, worst, moved)| (*worst <= 1.0e-12) & (*moved == 0)),
        "[G-LEVEL] degrees a second, the player askew at most, rad, and the ticks in which the up moved: {askew:?}"
    );
}

/// ★ G-LEVEL, WHO STANDS (rule 18; ruling PH-Q13; written before its run): the turn of a realm says the up to a body that stands on
/// a floor there. The floor turns once in 105 minutes, so its push is 6.3 m/s², and nothing pulls. After one step the up of the
/// body is the reverse of that push, within 10⁻⁹ rad. (The law has no inner wall of a ring yet, P8, so the body stands on the
/// outer side of the rig's ball for the one step that the gate reads.) PREDICTED: PASSES before and after.
///
/// **Example.** On the inner wall of a spinning station a player stands upright, with the head toward the station's axis.
#[test]
fn g_level_who_stands_on_a_floor_that_turns_has_the_up_of_its_push() {
    let ring = a_ship_that_turns(DVec3::Z * 1.0e-3);
    let start = DVec3::X * floor_at(&Round::PLAIN, DVec3::X * HOME_LEVEL_M);
    let mut dot = walker_at(start, login());
    step(&mut dot, 1, [0.0; 3], &ring, Some(&Round::PLAIN)).expect("the walker steps");
    let push = vd_core::law::centrifugal(DVec3::Z * 1.0e-3, at_of(&dot));
    assert!((6.0..7.0).contains(&push.length()), "the fixture: {push}");
    let off = angle(dot.up, -push);
    assert!(
        off <= 1.0e-9,
        "[G-LEVEL] {off} rad beside the reverse of the push"
    );
}

/// ★ G-LEVEL, WHO FLIES BY A FLOOR (rule 18; written before its run): in a hand-over a body flies straight on beside the realm at
/// the seam, and it does not go round with that realm. So it stands on nothing there, also in the tick in which its feet touch a
/// floor. The floor is the one of the gate before, and nothing pulls. Over three steps of the hold at the seam the body keeps its
/// up and its facing bit for bit. In the realm round the seam the same body on the same floor takes the up of the push.
/// PREDICTED: PASSES; with the floor's push for one that flies the body turns head over heels in the first step.
///
/// **Example.** A player steps out of a station that spins, and the soles touch the sill once more. The player keeps the
/// attitude, and the station's sill does not turn the picture round.
#[test]
fn g_level_who_flies_by_a_floor_at_the_seam_keeps_the_up() {
    let ring = a_ship_that_turns(DVec3::Z * 1.0e-3);
    let start = DVec3::X * floor_at(&Round::PLAIN, DVec3::X * HOME_LEVEL_M);
    let ups = [true, false].map(|at_the_seam| {
        let mut dot = walker_at(start, login());
        let had = (dot.up, dot.pose.orient);
        let mut kept = 0;
        for k in 1..=3 {
            let instants = (
                kinematics::secs_since_epoch(99 + k, 1.0 / GAME_DT),
                kinematics::secs_since_epoch(100 + k, 1.0 / GAME_DT),
            );
            let realm = WalkerRealm {
                ambient: &ring,
                ground: Some(&Round::PLAIN),
                coming: false,
                instants,
                dt_s: GAME_DT,
                catching_up: false,
                spin: DVec3::ZERO,
                at_the_seam,
            };
            walker_step(&mut dot, Intent::Hold, &realm).expect("the walker steps");
            kept += u32::from((dot.up, dot.pose.orient) == had);
        }
        (kept, angle(dot.up, had.0) > 1.0)
    });
    assert_eq!(
        ups,
        [(3, false), (0, true)],
        "[G-LEVEL] the steps with the up and the facing as they were, and whether the up turned: at the seam, round it"
    );
}

/// The readings of a passenger, tick by tick, through the realm's own system on a shard of `kind`: a player logs in 18 m from the
/// middle of a ship that turns by `turn`, stands, flies with `W`, and turns the mouse.
fn a_passenger(kind: NodeKind, turn: DVec3) -> Vec<Reading> {
    let mut rig = Rig::with_config_and_kind(
        StubConfig {
            login_suit: EVA_SUIT,
            tick_dt_s: GAME_DT,
            ..config()
        },
        kind,
    );
    rig.grant_realm();
    let spawn = StampedPose::at_rest(
        config().frame,
        DVec3::new(18.0, 1.0, -3.0),
        UniverseTick(100),
    );
    let _ = rig.attach_request_with(SESSION, GATEWAY, Some(spawn));
    let _ = rig.confirm_entity_grant(SESSION);
    let ticks = 0..60_u64;
    let reads = ticks.map(|i| {
        at_tick(&mut rig, 100 + i);
        rig.world.resource_mut::<ToldPlacement>().0 = Some(HeldRow {
            placement: FramePlacement {
                angular_velocity: turn,
                ..FramePlacement::identity()
            },
            parent_fence: Fence(1),
            at: UniverseTick(100 + i),
        });
        let pushes = f32::from(u8::from(i > 20));
        let look = [0.02 * f32::from(u8::from(i > 40)), 0.0];
        let _ = rig.tick(vec![input_msg(i + 1, Fence(1), [pushes, 0.0, 0.0], look)]);
        assert_eq!(
            rig.world.resource::<FrameTurn>().0,
            Some(turn),
            "the realm reads its told turn"
        );
        reading(&rig.world.resource::<Dots>().0[&SESSION])
    });
    reads.collect()
}

/// ★ G-LEVEL ON THREE SHARD KINDS (HR4; rule 18; written before its run): a passenger of a ship that turns, through the realm's own
/// system on a ship's, a star system's and a planet's shard. The readings are the same bits at every tick, and the up is the
/// deck's bit for bit. PREDICTED on the text before: FAILS at the up.
#[test]
fn g_level_a_passenger_stands_upright_on_each_shard_kind() {
    let ship_kind = NodeKind::Shard(crate::capability::profiles::ship().expect("the profile"));
    let deck = DVec3::Y.to_array().map(f64::to_bits);
    for turn in turns_of_a_ship() {
        let flown = [ship_kind, system_kind(), planet_kind()].map(|kind| a_passenger(kind, turn));
        let askew = flown[0].iter().filter(|read| read.4 != deck).count();
        assert_eq!(
            askew, 0,
            "[G-LEVEL] the ticks in which the passenger's up is not the deck's: {turn}"
        );
        assert_eq!(flown[0], flown[1], "a ship's shard and a star system's");
        assert_eq!(flown[0], flown[2], "a ship's shard and a planet's");
    }
}

/// The angle between two whole facings, the roll about the look too.
fn kinematics_turn(from: DQuat, to: DQuat) -> f64 {
    let turn = to * from.inverse();
    2.0 * turn.xyz().length().atan2(turn.w.abs())
}

/// ★ THE UP OF A BODY THAT FLIES ON AT THE SEAM IS THE REALM'S OWN LEVEL, where a body pulls there (F8-16a, the step 1 plan's
/// §3.124 item 4; written after a control showed that no gate held it). The home planet turns once in three days, and at 45°
/// of latitude its level leans by 0.17 mrad against its pull. The walker flies on beside the planet for some ticks, and then
/// it is stepped as any other. Its up is the level of its place in both, within 10⁻⁹ rad, so its view does not roll in the
/// tick in which the flight ends.
#[test]
fn g_up_at_the_seam_is_the_level_that_it_has_behind_it() {
    let ambient = home();
    let at = DVec3::new(1.0, 0.0, 1.0).normalize() * (HOME_LEVEL_M + 10.0);
    let level = |at: DVec3, t: f64| {
        -(ambient.pull_at_time(at, t) + vd_core::law::centrifugal(home_turn(), at)).normalize()
    };
    let mut leans = Vec::new();
    let mut dot = walker_at(at, switched_on());
    dot.adopt_pose(dot.pose);
    for (k, at_the_seam) in [(1, true), (2, true), (3, false)] {
        let instants = (
            kinematics::secs_since_epoch(100 + k, 1.0 / GAME_DT),
            kinematics::secs_since_epoch(101 + k, 1.0 / GAME_DT),
        );
        let realm = WalkerRealm {
            ambient: &ambient,
            ground: None,
            coming: false,
            instants,
            dt_s: GAME_DT,
            catching_up: at_the_seam,
            spin: DVec3::ZERO,
            at_the_seam,
        };
        walker_step(&mut dot, Intent::Hold, &realm).expect("the walker steps");
        leans.push(angle(dot.up, level(at_of(&dot), instants.1)));
    }
    let pull = -ambient.pull_at_time(at, 0.0).normalize();
    let leans_by = angle(pull, level(at, 0.0));
    assert!(
        (1.0e-4..1.0e-2).contains(&leans_by),
        "the fixture: {leans_by}"
    );
    assert!(leans.iter().all(|lean| *lean <= 1.0e-9), "{leans:?}");
}

/// ★ G-LOOK-PROMOTE (S1.9 part 3, rider (t); the step 1 plan's §3.52 gate 1, every tolerance written before the run).
/// The home planet's field: a walker 10 m over the plain at `+X`, its switch on and still, adopts a facing whose own up
/// stands 30° off the realm's up. Walker A takes no look; walker B takes +10° of yaw (an `f32`, as the window sends it)
/// before its first step. (a) After that step B's forward and B's own up are A's, turned by that yaw about A's up: each
/// within 10⁻¹² rad. (b) With +5° of pitch beside the yaw, B is
/// `orient_in_frame(A's up, A's yaw + yaw, clamp(A's pitch + pitch))` within 10⁻¹² rad. (c) The look is live: right
/// after it, before any step, B's facing is the look about the crossed up (today's rule), bit for bit. (d) Where nothing
/// pulls, the look acts about the up that the facing takes there (F8-16a; the step 1 plan's §3.124 item 3b, rule 18): the
/// realm's own as far as the facing allows it, within 10⁻¹² rad. ★ RESTATED: before, the up there was the facing's own,
/// and the sum changed no step.
#[test]
fn g_look_promote_a_look_before_the_first_step_turns_about_the_realms_up() {
    let ambient = home();
    let floor = DVec3::X * floor_at(&Round::PLAIN, DVec3::X * HOME_LEVEL_M);
    let at = floor + DVec3::X * 10.0;
    let level_up = -(ambient.pull_at_time(at, promote_instants().0)
        + vd_core::law::centrifugal(home_turn(), at))
    .normalize();
    let crossed_up = DQuat::from_axis_angle(DVec3::Z, 30.0_f64.to_radians()) * level_up;
    let crossed = kinematics::orient_in_frame(crossed_up, 2.5, 0.0);
    let off = angle(crossed * DVec3::Y, level_up);
    let yaw = f64::from(10.0_f32.to_radians());
    let pitch = f64::from(5.0_f32.to_radians());
    let plain: Option<&dyn Ground> = Some(&Round::PLAIN);
    let (_, a) = promote_arrival(&ambient, plain, at, crossed, None, false);
    let (looked, b) = promote_arrival(&ambient, plain, at, crossed, Some([yaw, 0.0]), false);
    let (_, b2) = promote_arrival(&ambient, plain, at, crossed, Some([yaw, pitch]), false);
    // (a) B is A turned by the yaw about A's up.
    let turn = DQuat::from_axis_angle(a.up, yaw);
    let fwd = angle(
        b.pose.orient * DVec3::NEG_Z,
        turn * (a.pose.orient * DVec3::NEG_Z),
    );
    let own_up = angle(b.pose.orient * DVec3::Y, turn * (a.pose.orient * DVec3::Y));
    // (b) With the pitch: the angles summed in A's frame, the pitch clamped after the sum.
    let want =
        kinematics::orient_in_frame(a.up, a.yaw + yaw, kinematics::clamp_pitch(a.pitch + pitch));
    let fwd2 = angle(b2.pose.orient * DVec3::NEG_Z, want * DVec3::NEG_Z);
    let up2 = angle(b2.pose.orient * DVec3::Y, want * DVec3::Y);
    // (c) The look is live, about the crossed up.
    let mut arrived = walker_at(at, switched_on());
    arrived.adopt_pose(StampedPose {
        orient: crossed,
        ..arrived.pose
    });
    let live = kinematics::orient_in_frame(
        arrived.up,
        arrived.yaw + yaw,
        kinematics::clamp_pitch(arrived.pitch + 0.0),
    );
    // (d) Where nothing pulls: about the up that the facing takes there.
    let space = vacuum();
    let (_, aboard) = promote_arrival(&space, None, at, crossed, Some([yaw, pitch]), false);
    let deck = kinematics::up_beside(crossed, DVec3::Y);
    let (deck_yaw, deck_pitch) = kinematics::yaw_pitch_in_frame(deck, crossed);
    let looks = kinematics::orient_in_frame(
        deck,
        deck_yaw + yaw,
        kinematics::clamp_pitch(deck_pitch + pitch),
    );
    let on_deck =
        [DVec3::NEG_Z, DVec3::Y].map(|axis| angle(aboard.pose.orient * axis, looks * axis));
    let took = angle(deck, crossed * DVec3::Y);
    assert!(
        took > 0.1,
        "the fixture: the up came {took} rad nearer to the deck's"
    );
    // ★ ADDED after the run (a reading, no tolerance; the step 1 plan's §3.53): how far the take-up step itself turns the
    // forward, against the facing just before it. The rule before the rider kept the forward; A took no look.
    let (_, b_before_rider) = promote_arrival(&ambient, plain, at, crossed, Some([yaw, 0.0]), true);
    let step_b = angle(
        looked.pose.orient * DVec3::NEG_Z,
        b.pose.orient * DVec3::NEG_Z,
    );
    let step_b_before_rider = angle(
        looked.pose.orient * DVec3::NEG_Z,
        b_before_rider.pose.orient * DVec3::NEG_Z,
    );
    let step_a = angle(crossed * DVec3::NEG_Z, a.pose.orient * DVec3::NEG_Z);
    eprintln!(
        "G-LOOK-PROMOTE READING: the crossed up {:.6}° off the realm's up; (a) the forward {fwd:.3e} rad, the own up \
         {own_up:.3e} rad (1e-12); (b) the forward {fwd2:.3e} rad, the own up {up2:.3e} rad (1e-12); A's up turned \
         {:.6}° at the take-up; the take-up step turned B's forward {step_b:.3e} rad (the rule before the rider \
         {step_b_before_rider:.3e} rad; A with no look {step_a:.3e} rad)",
        off.to_degrees(),
        angle(crossed * DVec3::Y, a.up).to_degrees()
    );
    assert_eq!(
        ((fwd <= 1.0e-12), (own_up <= 1.0e-12)),
        (true, true),
        "(a) the forward {fwd} rad, the own up {own_up} rad"
    );
    assert_eq!(
        ((fwd2 <= 1.0e-12), (up2 <= 1.0e-12)),
        (true, true),
        "(b) the forward {fwd2} rad, the own up {up2} rad"
    );
    assert_eq!(
        looked.pose.orient.to_array().map(f64::to_bits),
        live.to_array().map(f64::to_bits),
        "(c) the look turns the facing at once, about the crossed up"
    );
    assert!(
        on_deck.iter().all(|off| *off <= 1.0e-12),
        "(d) the look aboard: {on_deck:?} rad"
    );
}
