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
const FULL_PUSH: [i64; 3] = [0, 0, -98_100_000];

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
