//! ★ F8-6, THE STICK'S LIFE AT ONE SHARD (ruling PH70; the step 1 plan's §3.100 item 4): N12's red run and its gates.
//!
//! A stick is the newest input's statement of what the player holds. The client restates it at the input lane's rate,
//! so a stick that is not restated for longer than its life is stale: the shard takes it as released (the ruling of
//! 2026-08-15 item 3 (a): two of the lane's periods and one tick; SL1 clause 6: a stale reading is refused). The unit
//! rig ticks at the lane's own 20 Hz, so the life is 3 ticks: a stick is held at the ages 0 to 3 and released at 4.
//!
//! **Example.** A player holds `W` and the link from the gateway to the planet's shard stops. Today the player walks
//! on for as long as the link is down; with the stick's life the player stops 0.2 s after the last input.

use super::*;
use crate::capability::profiles;
use crate::stub::drive::OwnBody;

/// The stick's life at the rig's 20 Hz: two of the input lane's periods (one tick each) and one tick (§3.100 item 4 (b)).
/// The design's value, written: the gates test the two readers against it, and G-STICK-LIFE-SIZE pins the shipped rule
/// ([`crate::stub::stick_life_ticks`]) to it, so a rule that changes fails both.
const LIFE: u64 = 3;

/// The local tick of the first input.
const T0: u64 = 10;

/// The ticks that each gate reads after its first input.
const READ_TICKS: u64 = 20;

/// The rig's walk: its suit reaches 2 m/s in one tick ([`config`]).
const WALK_MPS: f64 = 2.0;

/// One tick of `rig` at the local tick `t`, with `inbound`.
fn at(rig: &mut Rig, t: u64, inbound: Vec<Inbound>) -> Vec<(NodeId, MsgClass, Vec<u8>)> {
    rig.set_local_tick(t);
    rig.tick(inbound)
}

/// A shard of the kind `kind` that holds its realm, with a player logged in at its origin: the rig's suit holds the
/// player in the air.
fn walking_rig(kind: NodeKind) -> Rig {
    let mut rig = Rig::with_config_and_kind(config(), kind);
    rig.grant_realm();
    let _ = rig.attach();
    rig
}

/// The player's speed and place at the end of a tick, bit for bit.
fn walk_reading(rig: &Rig) -> (f64, [u64; 3]) {
    let dot = &rig.world.resource::<Dots>().0[&SESSION];
    (
        dot.pose.vel.length(),
        total_m(&dot.pose.pos).to_array().map(f64::to_bits),
    )
}

/// The walker's readings at the local ticks `T0` to `T0 + READ_TICKS`, with one input of the full forward stick at
/// each tick of `inputs` (each with the next seq).
fn walk_run(kind: NodeKind, inputs: &[u64]) -> Vec<(f64, [u64; 3])> {
    let mut rig = walking_rig(kind);
    let mut seq = 0;
    (T0..=T0 + READ_TICKS)
        .map(|t| {
            let inbound = if inputs.contains(&t) {
                seq += 1;
                vec![input_msg(seq, Fence(1), [1.0, 0.0, 0.0], [0.0, 0.0])]
            } else {
                vec![]
            };
            let _ = at(&mut rig, t, inbound);
            walk_reading(&rig)
        })
        .collect()
}

/// A walk run as one letter a tick: `W` where the player walks at [`WALK_MPS`] (within 1 nm/s), `S` where it stands
/// (under 1 nm/s), and `?` at any other speed.
fn gait(run: &[(f64, [u64; 3])]) -> String {
    run.iter()
        .map(|(speed, _)| {
            if (speed - WALK_MPS).abs() <= 1.0e-9 {
                'W'
            } else if *speed <= 1.0e-9 {
                'S'
            } else {
                '?'
            }
        })
        .collect()
}

/// ★ G-STICK-LIFE-WALK (§3.100 item 4, gate 1; HR4 on two shard kinds): a player's one input of the full forward stick
/// at the tick `T0`, and no input after it. The stick is held at the ages 0 to [`LIFE`] (the player walks at 2 m/s),
/// and from the age `LIFE + 1` it reads as released: the suit stops the player in that tick, and the player stands to
/// the end. The two kinds give the same readings, bit for bit. **Example.** A player holds `W`, and the gateway's link
/// to the star system's shard stops: the player walks 0.2 s more and stops. Predicted on `66426685`: FAILS (the player
/// walks on at 2 m/s to the end).
#[test]
fn g_stick_life_walk_a_player_whose_input_stops_stands_after_the_sticks_life() {
    let runs = [system_kind(), planet_kind()].map(|kind| walk_run(kind, &[T0]));
    let expected: String = (0..=READ_TICKS)
        .map(|age| if age <= LIFE { 'W' } else { 'S' })
        .collect();
    assert_eq!(
        gait(&runs[0]),
        expected,
        "the player's gait at the ages 0 to {READ_TICKS} of its stick"
    );
    assert_eq!(runs[0], runs[1], "G-IDENTICAL: the two kinds, bit for bit");
}

/// ★ G-STICK-LIFE-BRIDGE (§3.100 item 4, gate 2): the same stick restated each `k` ticks. Up to `k = LIFE + 1` the
/// largest age is `LIFE`, so the stick is never released and the player walks at 2 m/s at every tick. At `k = LIFE + 2`
/// the age `LIFE + 1` comes once in each `k` ticks: the player stops in that tick and walks again at the next input.
/// **Example.** A player holds `W` over a lossy link: up to three lost inputs in a row change nothing; at four the
/// player stops for one tick (0.05 s). Predicted on `66426685`: FAILS at `k = 5` (the player never stops).
#[test]
fn g_stick_life_bridge_a_restated_stick_never_lapses_and_a_longer_gap_lets_go_for_one_tick() {
    for k in 1..=LIFE + 2 {
        let inputs: Vec<u64> = (T0..=T0 + READ_TICKS).step_by(k as usize).collect();
        let run = walk_run(system_kind(), &inputs);
        let expected: String = (0..=READ_TICKS)
            .map(|n| if n % k <= LIFE { 'W' } else { 'S' })
            .collect();
        assert_eq!(
            gait(&run),
            expected,
            "an input each {k} ticks: the player's gait at each tick"
        );
    }
}

/// A hull's shard (the ship's profile, a built body, a parent at [`ANCESTOR`]) with its pilot logged in.
fn pilot_rig() -> Rig {
    let profile = profiles::ship().expect("a hull that pushes itself");
    let mut rig = Rig::with_config_and_kind(config(), NodeKind::Shard(profile));
    rig.grant_realm();
    rig.world.resource_mut::<ParentRealmNode>().0 = Some(ANCESTOR);
    let _ = rig.attach();
    rig.world
        .insert_resource(OwnBody(Some(super::pilot::a_built_hull())));
    rig
}

/// The pushes that the hull's shard states to its parent at the local ticks `T0` to `T0 + READ_TICKS`, with one input
/// of the full forward stick at each tick of `inputs`: one entry a tick (`None` where it states none).
fn push_run(inputs: &[u64]) -> Vec<Option<[i64; 3]>> {
    let mut rig = pilot_rig();
    let mut seq = 0;
    (T0..=T0 + READ_TICKS)
        .map(|t| {
            let inbound = if inputs.contains(&t) {
                seq += 1;
                vec![input_msg(seq, Fence(1), [1.0, 0.0, 0.0], [0.0, 0.0])]
            } else {
                vec![]
            };
            let sent = at(&mut rig, t, inbound);
            let drives: Vec<[i64; 3]> = sent
                .iter()
                .filter_map(
                    |(_, _, bytes)| match postcard::from_bytes::<InterShardFlow>(bytes) {
                        Ok(InterShardFlow::ChildDrive(d)) => Some(d.push),
                        _ => None,
                    },
                )
                .collect();
            assert!(drives.len() <= 1, "one hull, at most one push a tick");
            drives.first().copied()
        })
        .collect()
}

/// The hull's full forward push ([`super::pilot::a_built_hull`]'s rating along its nose).
pub(super) const FULL_PUSH: [i64; 3] = [0, 0, -98_100_000];

/// ★ G-STICK-LIFE-PILOT (§3.100 item 4, gate 3): a pilot's one input of the full forward stick at the tick `T0`, and a
/// second at `T0 + 12`. The hull's shard states the full push at the ages 0 to [`LIFE`] of each stick and a push of
/// nought after it, at every tick (the pilot keeps the seat: the first slot that holds a stick, S1.7's interim). The
/// second input gives the full push back. **Example.** A pilot holds full thrust and the gateway's link to the ship's
/// shard stops: the ship pushes 0.2 s more and then coasts. Predicted on `66426685`: FAILS (the full push at every
/// tick).
#[test]
fn g_stick_life_pilot_a_hulls_push_ends_after_its_pilots_sticks_life() {
    let again = T0 + 12;
    let run = push_run(&[T0, again]);
    let expected: Vec<Option<[i64; 3]>> = (T0..=T0 + READ_TICKS)
        .map(|t| {
            let since = if t >= again { t - again } else { t - T0 };
            Some(if since <= LIFE { FULL_PUSH } else { [0; 3] })
        })
        .collect();
    assert_eq!(
        run, expected,
        "the hull's stated push at each tick from the first input"
    );
}

/// The push that `sent` states to the parent, if any.
pub(super) fn pushed(sent: &[(NodeId, MsgClass, Vec<u8>)]) -> Option<[i64; 3]> {
    sent.iter()
        .filter_map(|(_, _, bytes)| postcard::from_bytes::<InterShardFlow>(bytes).ok())
        .find_map(|flow| match flow {
            InterShardFlow::ChildDrive(drive) => Some(drive.push),
            _ => None,
        })
}

/// ★ G-CONTROLS (F8-16a, rule 4; ADDED after two controls showed no red gate): THE CONTROLS ANSWER WHOEVER STANDS IN THE SHIP.
/// Two players hold a stick aboard: the first one pushes ahead, and the second one, who stands there, pushes back. The first
/// one is
/// 1. standing in the ship too: it goes ahead (S1.7's interim: the first one aboard has the seat);
/// 2. gone into another realm (a ghost); 3. paused; 4. frozen; 5. on the way in, in the tick of its first step here; 6. on
///    the way in, still flying to its stand; 7. without its records.
///
/// In 2 to 7 the ship goes back, in the same tick.
///
/// PREDICTED: PASSES. On F8-15's text (the first copy with a stick, whatever it is) the ship goes ahead in each of them.
///
/// **Example.** Two players fly in one ship, and the pilot steps out of the door with `W` held. The other one pulls back, and
/// the ship answers them at once. It does not wait until the pilot's copy is gone.
#[test]
fn g_controls_a_ship_answers_whoever_stands_in_it() {
    use crate::stub::walker::Walker;
    const OTHER: SessionId = SessionId(0xBB);
    let is =
        |walker: fn(Walker) -> Walker| move |dot: &mut Dot| dot.walker = dot.walker.map(walker);
    let owns = |authority: Authority| move |dot: &mut Dot| dot.authority = authority;
    let ghost = Authority::Ghost {
        source_fence: Fence(2),
        since_tick: TickId(T0),
    };
    let frozen = Authority::Frozen {
        transfer: TransferId(7),
        fence: Fence(1),
    };
    let lands = |walker| Walker {
        catches_up: true,
        ..walker
    };
    let flies = |walker| Walker {
        flies_until: Some(UniverseTick(u64::MAX)),
        ..walker
    };
    type Becomes = Box<dyn Fn(&mut Dot)>;
    let first: [Becomes; 7] = [
        Box::new(|_| {}),
        Box::new(owns(ghost)),
        Box::new(owns(Authority::Paused { fence: Fence(1) })),
        Box::new(owns(frozen)),
        Box::new(is(lands)),
        Box::new(is(flies)),
        Box::new(|dot| dot.walker = None),
    ];
    let pushes = first.map(|becomes| {
        let mut rig = pilot_rig();
        insert_owned_dot(&mut rig, OTHER, player(2), DVec3::ZERO);
        let now = UniverseTick(rig.world.resource::<ClockSample>().universe_tick.0 + 1);
        let mut dots = rig.world.resource_mut::<Dots>();
        for (session, way) in [(SESSION, DVec3::NEG_Z), (OTHER, DVec3::Z)] {
            let dot = dots.0.get_mut(&session).expect("aboard");
            dot.last_stick = Some((way, [0.0; 3]));
            (dot.stick_at, dot.stick_said) = (TickId(T0), now);
        }
        becomes(dots.0.get_mut(&SESSION).expect("the first one"));
        pushed(&goes(&mut rig, T0, 1, vec![]))
    });
    let back = Some(FULL_PUSH.map(|axis| -axis));
    assert_eq!(
        pushes,
        [Some(FULL_PUSH), back, back, back, back, back, back]
    );
}

/// How long the computer hangs in the gates below: as long as its clock goes on without a word of the orchestrator, 2.35 s.
const HANG: u64 = 47;

/// The rig's configuration with the game's window (57 ticks), so each thing lives a hang of [`HANG`] ticks.
fn with_a_window() -> StubConfig {
    StubConfig {
        handoff_hold_ttl_ticks: 56,
        ..config()
    }
}

/// [`walking_rig`] with the game's window.
fn floating_rig(kind: NodeKind) -> Rig {
    let mut rig = Rig::with_config_and_kind(with_a_window(), kind);
    rig.grant_realm();
    let _ = rig.attach();
    rig
}

/// One own tick of `rig` at its local tick `t`, in which the universe goes on by `by` ticks: a computer that hung takes one
/// tick for all the periods that it missed (`ShardNode::run_schedule`).
fn goes(rig: &mut Rig, t: u64, by: u64, inbound: Vec<Inbound>) -> Vec<(NodeId, MsgClass, Vec<u8>)> {
    let mut clock = rig.world.resource_mut::<ClockSample>();
    clock.universe_tick = UniverseTick(clock.universe_tick.0 + by);
    clock.elapsed = by;
    at(rig, t, inbound)
}

/// What the player of [`floating_rig`] did in the ticks after the first one: how far it flew, metres, and its reading at the
/// end. It holds the forward stick at the first tick, and at each tick of `said` it says the forward axis there, or
/// nothing. On a computer that hangs (`hangs`) all those ticks are one tick, and their inputs stand in one line.
fn flown(kind: NodeKind, said: &[Option<f32>], hangs: bool) -> (f64, (f64, [u64; 3])) {
    let mut rig = floating_rig(kind);
    let word = |seq: u64, axis: f32| input_msg(seq, Fence(1), [axis, 0.0, 0.0], [0.0, 0.0]);
    let _ = goes(&mut rig, T0, 1, vec![word(1, 1.0)]);
    let place = |rig: &Rig| total_m(&rig.world.resource::<Dots>().0[&SESSION].pose.pos);
    let from = place(&rig);
    let line: Vec<Vec<Inbound>> = said
        .iter()
        .zip(2..)
        .map(|(axis, seq)| axis.iter().map(|axis| word(seq, *axis)).collect())
        .collect();
    if hangs {
        let _ = goes(&mut rig, T0 + 1, line.len() as u64, line.concat());
    } else {
        for (t, inbound) in (T0 + 1..).zip(line) {
            let _ = goes(&mut rig, t, 1, inbound);
        }
    }
    (place(&rig).distance(from), walk_reading(&rig))
}

/// ★ G-STICK-LIFE-HANG (F8-16b, rule 6; FOUND by a reader before the commit; written before the cure), two shard kinds: A
/// STICK LIVES ITS LIFE IN A HANG TOO, AND EACH INPUT ACTS IN ITS OWN TICK. A player floats with the suit on and holds the
/// forward stick, 2 m/s. Then the realm's computer hangs for 47 ticks and takes them in one tick. In its line it finds:
/// 1. no input (the whole machine stood): the player flies on for the stick's life, 0.3 m, and stands;
/// 2. 46 inputs with a still stick and then one with the forward stick: the player stands, and flies in the last tick alone;
/// 3. 46 inputs with the forward stick and then a still one: the player flies for 46 ticks, 4.6 m, and stands;
/// 4. the forward stick in the first three of them, and nothing behind (the line was cut in the hang).
///
/// Each is, bit for bit, where the player is on a computer that ticks one by one, but in case 4 for the ticks in which the
/// player stands: the computer cannot know when in the hang these three came, so they act in its last three ticks.
///
/// PREDICTED before the cure: FAILS: 4.7 m in the cases 1, 2 and 4, and 0 m in case 3.
///
/// **Example.** A shard reads a slow disk for two seconds. A player who stood and presses `W` in the last moment walks one
/// step, and not two seconds long, over the edge of a roof.
#[test]
fn g_stick_life_hang_a_stick_lives_its_life_in_a_hang_too() {
    let n = HANG as usize;
    let (still, full) = (Some(0.0), Some(1.0));
    let cases = [
        ("no input", vec![None; n], 0.3),
        (
            "a late press",
            [vec![still; n - 1], vec![full]].concat(),
            0.1,
        ),
        (
            "a late release",
            [vec![full; n - 1], vec![still]].concat(),
            4.6,
        ),
        (
            "a line that was cut",
            [vec![full; 3], vec![None; n - 3]].concat(),
            0.6,
        ),
    ];
    let (mut off, mut apart) = (Vec::new(), Vec::new());
    for (kind, (what, said, metres)) in [system_kind(), planet_kind()]
        .into_iter()
        .flat_map(|kind| cases.clone().map(|case| (kind, case)))
    {
        let [even, hung] = [false, true].map(|hangs| flown(kind, &said, hangs));
        let far = (even.0 - metres).abs().max((hung.0 - metres).abs());
        off.extend((far > 0.051).then_some((kind, what, even.0, hung.0)));
        let is_one = (even == hung) | (what == "a line that was cut");
        apart.extend((!is_one).then_some((kind, what, even, hung)));
    }
    assert_eq!(
        off,
        vec![],
        "(the case, metres tick by tick, metres behind the hang)"
    );
    assert_eq!(apart, vec![], "G-IDENTICAL with a computer that never hung");
}

/// ★ G-OWN-TICK (F8-16b, rule 6; written before the cure), two shard kinds: ON A COMPUTER THAT HANGS A PLAYER IS WHERE THEY ARE
/// ON ONE THAT NEVER DID. A client says one input a tick, drawn by a seed: the stick, the look, the boost and the presses of
/// the suit's switch. One computer ticks one by one. The clock of the other goes on by 1, 2, 3, 7 and 47 ticks at once, and
/// its line holds the inputs of all of them. Required at each of its ticks: the player's place, speed, facing, up and suit
/// are the ones of the first computer at that tick, bit for bit.
///
/// PREDICTED before the cure: FAILS for each seed (all the missed steps take the newest stick, look and boost).
///
/// **Example.** A player flies a curve round a station with the boost held, and System 7's computer hangs for two seconds.
/// When it goes on, the player is on the curve, two seconds farther, and looks where they looked.
#[test]
fn g_own_tick_a_player_on_a_computer_that_hangs_does_what_the_client_said() {
    use vd_core::controls::{BOOST_INDEX, SUIT_SWITCH_INDEX, mask_of};
    let clock = [1, 1, 1, 47, 1, 1, 2, 3, 1, 7, 1, 1, 47, 2, 1, 1];
    let ticks = clock.iter().sum::<u64>();
    let mut apart = Vec::new();
    for (kind, seed) in [system_kind(), planet_kind()]
        .into_iter()
        .flat_map(|kind| (0..12_u64).map(move |seed| (kind, seed)))
    {
        let mut draw = vd_core::rng::SplitMix64::new(0x0051_9764 ^ seed);
        let (mut stick, mut presses) = ([0.0_f32; 3], 0_u32);
        let line: Vec<Inbound> = (1..=ticks)
            .map(|seq| {
                let mut one = |of: u64| draw.next_u64() % of;
                if one(3) == 0 {
                    stick = [(); 3].map(|()| one(5) as f32 * 0.5 - 1.0);
                }
                presses += u32::from(one(16) == 0);
                let look = [(); 2].map(|()| (one(101) as f32 - 50.0) * 1.0e-3);
                let boost = u32::from(one(4) == 0) * mask_of(BOOST_INDEX);
                let bits = boost | ((presses & 1) * mask_of(SUIT_SWITCH_INDEX));
                input_msg_bits(seq, Fence(1), stick, look, bits)
            })
            .collect();
        let [mut even, mut hangs] = [(); 2].map(|()| floating_rig(kind));
        let (mut now, mut own) = (0_usize, T0);
        for by in clock {
            let words = &line[now..now + by as usize];
            for word in words {
                let t = T0 + even.world.resource::<ClockSample>().universe_tick.0;
                let _ = goes(&mut even, t, 1, vec![word.clone()]);
            }
            let _ = goes(&mut hangs, own, by, words.to_vec());
            (now, own) = (now + by as usize, own + 1);
            let is = [&even, &hangs].map(|rig| {
                let dot = rig.world.resource::<Dots>().0[&SESSION];
                (
                    dot.pose,
                    dot.yaw,
                    dot.pitch,
                    dot.up,
                    dot.walker,
                    dot.walk_stick,
                    dot.last_stick,
                )
            });
            if is[0] != is[1] {
                apart.push((kind, seed, now, by));
                break;
            }
        }
    }
    assert_eq!(
        apart,
        vec![],
        "(the seed, the tick, by how many ticks the clock went on)"
    );
}

/// ★ G-STICK-LIFE-PILOT, BEHIND A HANG (F8-16b, rule 6; written before the cure): a pilot holds full thrust, and the ship's
/// computer hangs for 47 ticks. Where its line holds no input it states a push of nought: the stick is 47 ticks old. Where
/// the line holds the client's inputs it states the push of the newest one.
///
/// PREDICTED before the cure: FAILS in the first case (the full push).
#[test]
fn g_stick_life_pilot_behind_a_hang_a_ship_pushes_by_a_stick_that_lives() {
    let pushes = [vec![], vec![0.0, 1.0], vec![1.0, 0.0]].map(|said: Vec<f32>| {
        let mut rig = pilot_rig();
        let word = |seq: u64, axis: f32| input_msg(seq, Fence(1), [axis, 0.0, 0.0], [0.0, 0.0]);
        let _ = goes(&mut rig, T0, 1, vec![word(1, 1.0)]);
        let line = said.iter().zip(2..).map(|(axis, seq)| word(seq, *axis));
        pushed(&goes(&mut rig, T0 + 1, HANG, line.collect()))
    });
    assert_eq!(pushes, [Some([0; 3]), Some(FULL_PUSH), Some([0; 3])]);
}

/// ★ G-STICK-LIFE-SIZE (§3.100 item 6, gate 6): the stick's life at the shard's tick rates of 20, 50, 60 and 10 Hz is 3,
/// 7, 7 and 3 ticks: two of the input lane's periods (in the shard's ticks, rounded up, at least one) and one tick.
/// **Example.** The shipped DEV shard ticks at 50 Hz: a held key whose link stops lets go after 7 ticks (0.14 s).
#[test]
fn g_stick_life_size_the_life_is_two_of_the_lanes_periods_and_one_tick_at_each_tick_rate() {
    let at = |tick_dt_s: f64| {
        crate::stub::stick_life_ticks(&StubConfig {
            tick_dt_s,
            ..config()
        })
    };
    assert_eq!(
        [at(0.05), at(0.02), at(1.0 / 60.0), at(0.1)],
        [3, 7, 7, 3],
        "the stick's life in ticks at 20, 50, 60 and 10 Hz"
    );
}

/// The count of the stale sticks read as released after G-STICK-LIFE-WALK's run (one input at `T0`) on a rig of `kind`.
fn stale_count_walk(kind: NodeKind) -> u64 {
    let mut rig = walking_rig(kind);
    for t in T0..=T0 + READ_TICKS {
        let inbound = if t == T0 {
            vec![input_msg(1, Fence(1), [1.0, 0.0, 0.0], [0.0, 0.0])]
        } else {
            vec![]
        };
        let _ = at(&mut rig, t, inbound);
    }
    rig.world.resource::<StubStats>().stale_stick_ticks
}

/// ★ G-STICK-LIFE-SAYS (§3.100 item 6, gate 7; SL1 clause 6: a consumer past its bound degrades and says so): in
/// G-STICK-LIFE-WALK's run the realm counts each tick at which it reads the player's stick as released, from the age
/// `LIFE + 1` to the end (17 ticks of 21) on each kind; in G-STICK-LIFE-PILOT's run the hull's shard counts each tick past
/// each stick's life (8 after the first input and 5 after the second: 13). **Example.** A player's link stops for 3 s:
/// the planet's shard counts about one stale stick a tick from 0.15 s after the last input.
#[test]
fn g_stick_life_says_the_realm_counts_each_read_of_a_stale_stick() {
    let walks = [system_kind(), planet_kind()].map(stale_count_walk);
    let mut rig = pilot_rig();
    for t in T0..=T0 + READ_TICKS {
        let inbound = match t - T0 {
            0 => vec![input_msg(1, Fence(1), [1.0, 0.0, 0.0], [0.0, 0.0])],
            12 => vec![input_msg(2, Fence(1), [1.0, 0.0, 0.0], [0.0, 0.0])],
            _ => vec![],
        };
        let _ = at(&mut rig, t, inbound);
    }
    assert_eq!(
        (walks, rig.world.resource::<StubStats>().stale_stick_ticks),
        ([17, 17], 13),
        "the stale sticks read as released: (the walker on each kind, the pilot)"
    );
}

/// One timing of [`reading_the_cost_of_a_sticks_age`]: `read` over each slot of `dots` at each tick of `nows`, in
/// nanoseconds a read. `black_box` keeps each read and its inputs.
// The reading times its own run: the wall clock is the reading, never the law's input.
#[allow(clippy::disallowed_methods, clippy::cast_precision_loss)]
fn ns_a_read(dots: &[Dot], nows: &[TickId], read: impl Fn(&Dot, TickId) -> f32) -> f64 {
    let start = std::time::Instant::now();
    let mut sum = 0.0_f32;
    for now in nows {
        for dot in dots {
            sum += read(std::hint::black_box(dot), std::hint::black_box(*now));
        }
    }
    std::hint::black_box(sum);
    start.elapsed().as_secs_f64() * 1.0e9 / (dots.len() * nows.len()) as f64
}

/// ★ THE COST OF A STICK'S AGE, A READING (§3.100 item 8; NOT A GATE; a release build on this Mac): the walker's reads at
/// each tick as built (its stick by its age, and whether the stick is stale, for the count) against the plain read of
/// the field that they replace, over 10 000 slots for 1 000 ticks, half the sticks held and half stale; the median of
/// five runs of each, in nanoseconds a read. **Example.** A planet's shard steps 10 000 walkers: the reading gives the
/// time that the stick's age adds to each tick.
/// `cargo test --release -p vd-sim --lib reading_the_cost_of_a_sticks_age -- --ignored --nocapture`
#[test]
#[ignore = "a timing reading: run in a release build on the owner's word"]
fn reading_the_cost_of_a_sticks_age() {
    const SLOTS: u64 = 10_000;
    const TICKS: usize = 1_000;
    const NOW: u64 = 1_000;
    let mut rig = walking_rig(system_kind());
    let _ = at(
        &mut rig,
        T0,
        vec![input_msg(1, Fence(1), [1.0, 0.0, 0.0], [0.0, 0.0])],
    );
    let template = rig.world.resource::<Dots>().0[&SESSION];
    // Slot `i` heard its stick `i % 8` ticks before the tick `NOW`: the ages 0 to 7, so half are held (0 to LIFE).
    let dots: Vec<Dot> = (0..SLOTS)
        .map(|i| Dot {
            stick_at: TickId(NOW - i % 8),
            session_ask_at: TickId(0),
            ..template
        })
        .collect();
    let nows = vec![TickId(NOW); TICKS];
    let median = |mut runs: Vec<f64>| {
        runs.sort_by(f64::total_cmp);
        runs[runs.len() / 2]
    };
    let plain = median(
        (0..5)
            .map(|_| ns_a_read(&dots, &nows, |dot, _| dot.walk_stick.map_or(0.0, |s| s[0])))
            .collect(),
    );
    let aged = median(
        (0..5)
            .map(|_| {
                ns_a_read(&dots, &nows, |dot, now| {
                    let now = (now, UniverseTick(0));
                    let stale = !dot.stick_is_held(now, LIFE);
                    dot.walk_stick_at(now, LIFE).map_or(0.0, |s| s[0]) + f32::from(u8::from(stale))
                })
            })
            .collect(),
    );
    println!(
        "STICK AGE COST READING: a walker's reads as built {aged:.3} ns, the plain read {plain:.3} ns: the age adds \
         {:.3} ns a walker a tick, {:.4} ms a tick at 10 000 walkers",
        aged - plain,
        (aged - plain) * 1.0e4 / 1.0e6
    );
}
