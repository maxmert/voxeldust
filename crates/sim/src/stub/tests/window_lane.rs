//! The Q2 window-relay lane and THE WINDOW LANE Slice A (banner 15096): sealed batches held verbatim with fail-closed admission, forwarded send-on-change and TTL-pruned, byte-identical across two hops, egress and union over-draw measured, the structural proof that production never opens a seal; the ship half (a shard sealing its own self-authored statements up to its resolved parent on resolve/change/cadence) and the read-only accessors; what a realm states about itself on a window (SL3 self-look) and the membership verdict's anti-flicker grace hold; then one frame per tick per open window, the pre-inverted hop row, self-look and point-of-light marker bodies, the send-on-change beat, the derived TTL, the Child-scope guards, the Q1 one-level fence and the membership verdict fold. Locals that travel: window_relays (13708), window_bodies (15127, used at 14082-14131 which is inside this module), WINDOW_CHILD_CENTER, window_rig, drive_window_emit.
//!
//! Split out of the single `stub::tests` module in slice S10 (the file had reached 16,139 lines).
//! The assertions are VERBATIM; only their module path changed. Every fixture they use still lives
//! in the parent, which is what `use super::*` reaches.

use super::held_lists::HeldLists;
use super::*;
use vd_wire::held::{ListDigest, ListEntry};

/// The gateway of `place` opens a window for everybody at the tick of `clock`, or says it again, and holds no list. Whether it is a new one.
fn opens_for_everybody(
    windows: &mut OpenWindows,
    place: (NodeId, WindowId),
    clock: &ClockSample,
) -> bool {
    let now = (clock.local_tick, window_life_ticks(&config()));
    windows.open(place, WindowScope::Occupants, None, now)
}

/// One forward of what the children say, at the tick of `clock`, by a realm that holds itself at `fence` and judges no range, so each child counts.
fn forward(
    clock: &ClockSample,
    fence: Fence,
    held: &mut RelayHeld,
    windows: &mut OpenWindows,
    (stats, outbox): (&mut StubStats, &mut OutboundBox),
) {
    let mut says = crate::stub::window::Says {
        realm_fence: fence,
        now: clock.universe_tick,
        is_judged: false,
        stats,
        outbox,
    };
    emit_window_relays(&mut says, held, windows);
    windows.spoke();
}

/// `child` says `own` of itself at the local tick `seen`, at its own fence `fence`, and nothing of what stands in it.
fn says_of_itself(held: &mut RelayHeld, child: RealmId, seen: TickId, fence: Fence, own: &[u8]) {
    let word = RelayHeldEntry {
        seen,
        fence,
        own: own.to_vec(),
        interior: Vec::new(),
    };
    held.hear(child, word);
}

/// Slice C1, the Q2-relay receive (the tombstoned shape lane's successor — owner-approved
/// 2026-08-16, owner_decisions_2026-08-15.md addendum + window_lane.md §5 RULINGS): a live
/// child's sealed batch is HELD VERBATIM (byte-equal, unopened — the parent's whole lawful
/// vocabulary is forward-or-drop), a receipt is a last-wins replace, and every admission arm
/// refuses fail-closed + counted: mis-route, unattested sender, a deposed incarnation's stale
/// fence.
#[test]
fn on_window_relay_holds_the_sealed_batch_verbatim_and_admits_fail_closed() {
    use vd_core::realm_path::{RealmKindTag, RealmLevel, RealmPath};
    let story = Story::new();
    let cfg = story_config(&story, story.system);
    let clock = ClockSample {
        local_tick: vd_core::TickId(4),
        universe_tick: UniverseTick(0),
        epoch: vd_core::EpochId(1),
        synced: true,
        ..ClockSample::default()
    };
    let mut held = RelayHeld::default();
    let mut stats = StubStats::default();
    let seal = vd_wire::session_flow::seal_relay_statements(&[
        vd_wire::session_flow::RelayedStatement::Body {
            subject: story.planet,
            stmt: vd_wire::session_flow::BodyStmt::SelfLook {
                bag: vd_core::look::look_bag(&Boundary::Shell { r: 1.0 }),
            },
            authored_at: UniverseTick(9),
        },
    ]);
    let child_coord = vd_core::realm_coord::RealmCoord::from_path(RealmPath::from_levels(vec![
        level_of(story.system),
        level_of(story.planet),
    ]))
    .expect("two-level path");
    let attested = ChildRealmNodes(BTreeMap::from([(story.planet, NodeId(70))]));
    on_window_relay(
        vd_wire::intershard::WindowRelay {
            child: child_coord.clone(),
            realm_fence: Fence(3),
            own: seal.clone(),
            interior: Vec::new(),
        },
        NodeId(70),
        &cfg,
        &clock,
        &attested,
        &mut held,
        &mut stats,
    );
    assert_eq!(stats.window_relays_received, 1);
    let held_word = RelayHeldEntry {
        seen: clock.local_tick,
        fence: Fence(3),
        own: seal.clone(),
        interior: Vec::new(),
    };
    assert_eq!(
        held.word_of(story.planet),
        Some(&held_word),
        "held VERBATIM — byte-equal, unopened — and the child's own fence rides intact"
    );
    // LAST-WINS REPLACE: a same-or-newer fence's batch replaces the held one whole.
    let newer = vd_wire::session_flow::seal_relay_statements(&[
        vd_wire::session_flow::RelayedStatement::Level {
            at: UniverseTick(10),
            rows: Vec::new(),
        },
    ]);
    on_window_relay(
        vd_wire::intershard::WindowRelay {
            child: child_coord.clone(),
            realm_fence: Fence(4),
            own: newer.clone(),
            interior: Vec::new(),
        },
        NodeId(70),
        &cfg,
        &clock,
        &attested,
        &mut held,
        &mut stats,
    );
    let own = |held: &RelayHeld| held.statements_for(story.planet);
    assert_eq!(own(&held), Some(newer), "replaced, not merged");
    // STALE FENCE: a deposed incarnation (fence below the held one) is refused counted.
    on_window_relay(
        vd_wire::intershard::WindowRelay {
            child: child_coord.clone(),
            realm_fence: Fence(3),
            own: seal.clone(),
            interior: Vec::new(),
        },
        NodeId(70),
        &cfg,
        &clock,
        &attested,
        &mut held,
        &mut stats,
    );
    assert_eq!(stats.window_relay_stale, 1);
    let fence = |held: &RelayHeld| held.word_of(story.planet).map(|word| word.fence);
    assert_eq!(fence(&held), Some(Fence(4)), "the zombie replaced nothing");
    // UNATTESTED: a sender the head does not name is refused fail-closed, counted.
    on_window_relay(
        vd_wire::intershard::WindowRelay {
            child: child_coord,
            realm_fence: Fence(9),
            own: seal.clone(),
            interior: Vec::new(),
        },
        NodeId(71),
        &cfg,
        &clock,
        &attested,
        &mut held,
        &mut stats,
    );
    assert_eq!(stats.window_relay_unattested, 1);
    assert_eq!(fence(&held), Some(Fence(4)), "nothing new believed");
    // MIS-ROUTE: a sender whose parent link is not this realm drops counted, stores nothing.
    let foreign = vd_core::realm_coord::RealmCoord::from_path(RealmPath::from_levels(vec![
        RealmLevel::new(RealmKindTag::System, 999),
        RealmLevel::new(RealmKindTag::Planet, 1),
    ]))
    .expect("two-level path");
    on_window_relay(
        vd_wire::intershard::WindowRelay {
            child: foreign,
            realm_fence: Fence(1),
            own: seal,
            interior: Vec::new(),
        },
        NodeId(70),
        &cfg,
        &clock,
        &attested,
        &mut held,
        &mut stats,
    );
    assert_eq!(stats.window_relay_misrouted, 1);
    assert_eq!(held.children().collect::<Vec<_>>(), [story.planet]);
}

/// ★ G-ONCE at the forward (Slice C1, the Q2-relay forward; RESTATED by F8-17b, rule (n); ruling PH83; the step 1 plan's §3.128): each word that a child says
/// of itself goes on ONCE to each window for everybody, also where it says the same as before, and never without a new word of the child. A window that
/// opens is told the word that is held. The forwarded bytes are the held bytes VERBATIM with the child's fence intact, and with no window nothing goes on
/// while the holder lives on. A word that its child did not say again within the derived time is let go of.
///
/// (Before, the forward compared: the same word was said again only where a gateway said its window again. Then a gateway with a thousand windows heard each
/// word a thousand times in each beat.)
///
/// **Example.** A city says twice a second who is in it. The gateway hears each of these words once, and so it knows that the city's computer still speaks.
#[test]
fn emit_window_relays_forwards_each_word_once_verbatim_and_a_new_window_hears_what_is_held() {
    let cfg = config();
    let clock = ClockSample {
        local_tick: vd_core::TickId(10),
        universe_tick: UniverseTick(10),
        epoch: vd_core::EpochId(1),
        synced: true,
        ..ClockSample::default()
    };
    let mut held = RelayHeld::default();
    let mut windows = OpenWindows::default();
    let mut stats = StubStats::default();
    let mut outbox = OutboundBox::default();
    let seal = vd_wire::session_flow::seal_relay_statements(&[
        vd_wire::session_flow::RelayedStatement::Body {
            subject: OTHER_REALM,
            stmt: vd_wire::session_flow::BodyStmt::SelfLook {
                bag: vd_core::look::look_bag(&Boundary::Shell { r: 2.0 }),
            },
            authored_at: UniverseTick(9),
        },
    ]);
    says_of_itself(&mut held, OTHER_REALM, clock.local_tick, Fence(3), &seal);
    let mut go = |held: &mut RelayHeld, windows: &mut OpenWindows| {
        let before = stats.window_relays_forwarded;
        forward(&clock, Fence(1), held, windows, (&mut stats, &mut outbox));
        let sent = std::mem::take(&mut outbox.0);
        let sent: Vec<_> = sent
            .into_iter()
            .map(|(to, _, bytes, _)| (to, bytes.to_vec()))
            .collect();
        assert_eq!(stats.window_relays_forwarded - before, sent.len() as u64);
        sent
    };
    // ZERO WINDOWS: nothing forwards, nothing panics, the holder survives.
    assert_eq!(go(&mut held, &mut windows), []);
    assert_eq!(held.children().collect::<Vec<_>>(), [OTHER_REALM]);
    // ONE constructed-expected equality (HR5: no decode-match with an unreachable
    // wildcard): the forwarded bytes ARE the envelope below — the forwarder's OWN fence,
    // the child's fence INTACT, the sealed statements byte-for-byte, unopened.
    let told = |window: u64| {
        let word = ShardToGateway::WindowRelayed {
            realm_fence: Fence(1),
            window: WindowId(window),
            child: OTHER_REALM,
            child_fence: Fence(3),
            statements: seal.clone(),
            interior: Vec::new(),
        };
        (GATEWAY, postcard::to_allocvec(&word).expect("encodes"))
    };
    let opens = |windows: &mut OpenWindows, window: u64| {
        opens_for_everybody(windows, (GATEWAY, WindowId(window)), &clock)
    };
    // A WINDOW OPENS: it is told the word that is held, VERBATIM, and nothing more where the child says nothing new.
    assert!(opens(&mut windows, 1));
    assert_eq!(go(&mut held, &mut windows), [told(1)], "a new window");
    assert_eq!(
        go(&mut held, &mut windows),
        [],
        "the child said nothing new"
    );
    // ★ THE GATEWAY SAYS THE WINDOW AGAIN: that asks for no word of the children.
    assert!(!opens(&mut windows, 1));
    assert_eq!(go(&mut held, &mut windows), [], "a keep-alive");
    // ★ THE CHILD SAYS THE SAME AGAIN, as it does in each of its beats: the word goes on once more.
    says_of_itself(&mut held, OTHER_REALM, clock.local_tick, Fence(3), &seal);
    assert_eq!(go(&mut held, &mut windows), [told(1)], "said again");
    assert_eq!(go(&mut held, &mut windows), [], "once");
    // A SECOND WINDOW hears what is held, and the first one nothing.
    assert!(opens(&mut windows, 2));
    assert_eq!(go(&mut held, &mut windows), [told(2)], "a second window");
    // TTL: a word past the derived retain time is let go of. Said again, it goes on to both windows.
    let later = TickId(10 + relay_ttl_ticks(&cfg));
    held.prune(later, relay_ttl_ticks(&cfg));
    assert_eq!(held.children().count(), 1, "still within its time");
    let later = TickId(later.0 + 1);
    held.prune(later, relay_ttl_ticks(&cfg));
    assert_eq!(held.children().count(), 0, "let go of by the derived time");
    assert_eq!(go(&mut held, &mut windows), []);
    says_of_itself(&mut held, OTHER_REALM, later, Fence(3), &seal);
    assert_eq!(
        go(&mut held, &mut windows),
        [told(1), told(2)],
        "it speaks again"
    );
}

/// G-VERBATIM (look_horizon.md §6 slice 3; owner-approved 2026-08-17 — RULINGS + §2 ASK A):
/// the bytes a GRANDPARENT forwards are BYTE-IDENTICAL to what the author sealed, across
/// both hops — a measurement that could fail. The full path, on the story world's real
/// lineage: the planet seals its own batch → the SYSTEM holds it and selects it into its
/// up-relay's interior (membership-gated, §3.4.5 — the out-of-verdict arm is driven too) →
/// the GALAXY holds the pair and forwards to a window subscriber — where the encoded
/// `interior[0].own` must be the planet's sealed bytes exactly, its fence intact. Plus the
/// §5.4 staleness law as a measurement: a grandchild-only change (same system own batch) goes on.
#[test]
fn g_verbatim_a_grandchilds_sealed_bytes_survive_both_hops_byte_identical() {
    let story = Story::new();
    let clock = ClockSample {
        local_tick: vd_core::TickId(4),
        universe_tick: UniverseTick(0),
        epoch: vd_core::EpochId(1),
        synced: true,
        ..ClockSample::default()
    };
    // THE AUTHOR: the planet's own sealed batch (its own look about ITSELF — SL3).
    let sealed_p = vd_wire::session_flow::seal_relay_statements(&[
        vd_wire::session_flow::RelayedStatement::Body {
            subject: story.planet,
            stmt: vd_wire::session_flow::BodyStmt::SelfLook {
                bag: vd_core::look::look_bag(&Boundary::Shell { r: 1.0 }),
            },
            authored_at: UniverseTick(9),
        },
    ]);
    // HOP 1 — the SYSTEM holds the planet's batch sealed.
    let cfg_s = story_config(&story, story.system);
    let p_coord = cfg_s.own_coord.child(level_of(story.planet));
    let mut s_held = RelayHeld::default();
    let mut stats = StubStats::default();
    on_window_relay(
        vd_wire::intershard::WindowRelay {
            child: p_coord,
            realm_fence: Fence(3),
            own: sealed_p.clone(),
            interior: Vec::new(),
        },
        NodeId(70),
        &cfg_s,
        &clock,
        &ChildRealmNodes(BTreeMap::from([(story.planet, NodeId(70))])),
        &mut s_held,
        &mut stats,
    );
    // The §3.4.5 forward gate, BOTH arms: out of the verdict ⇒ the batch stays home;
    // in the verdict ⇒ it joins the interior, fence + bytes VERBATIM.
    assert!(
        build_relay_interior(&s_held, &BTreeSet::new()).is_empty(),
        "a child outside the realm's own in-band verdict is not forwarded (§3.4.5)"
    );
    let interior = build_relay_interior(&s_held, &BTreeSet::from([story.planet]));
    assert_eq!(interior.len(), 1);
    assert_eq!(interior[0].child, story.planet);
    assert_eq!(
        interior[0].child_fence,
        Fence(3),
        "the author's OWN fence, intact"
    );
    assert_eq!(interior[0].own, sealed_p, "hop 1: byte-identical");
    // HOP 2 — the GALAXY holds the system's (own + interior) pair sealed...
    let sealed_s = vd_wire::session_flow::seal_relay_statements(&[
        vd_wire::session_flow::RelayedStatement::Level {
            at: UniverseTick(9),
            rows: Vec::new(),
        },
    ]);
    let cfg_g = story_config(&story, story.galaxy);
    let s_coord = cfg_g.own_coord.child(level_of(story.system));
    let mut g_held = RelayHeld::default();
    let g_attested = ChildRealmNodes(BTreeMap::from([(story.system, NodeId(71))]));
    on_window_relay(
        vd_wire::intershard::WindowRelay {
            child: s_coord.clone(),
            realm_fence: Fence(5),
            own: sealed_s.clone(),
            interior: interior.clone(),
        },
        NodeId(71),
        &cfg_g,
        &clock,
        &g_attested,
        &mut g_held,
        &mut stats,
    );
    // ...and forwards it to a window subscriber. ONE constructed-expected byte equality:
    // the wire bytes ARE the planet's sealed bytes riding inside, unopened at every hop.
    let mut windows = OpenWindows::default();
    opens_for_everybody(&mut windows, (GATEWAY, WindowId(1)), &clock);
    let mut outbox = OutboundBox::default();
    let out = (&mut stats, &mut outbox);
    forward(&clock, Fence(6), &mut g_held, &mut windows, out);
    let expected = postcard::to_allocvec(&ShardToGateway::WindowRelayed {
        realm_fence: Fence(6),
        window: WindowId(1),
        child: story.system,
        child_fence: Fence(5),
        statements: sealed_s.clone(),
        interior: interior.clone(),
    })
    .expect("encodes");
    assert_eq!(outbox.0.len(), 1);
    let (to, _, bytes, _) = &outbox.0[0];
    assert_eq!(*to, GATEWAY);
    assert_eq!(
        &bytes[..],
        &expected[..],
        "G-VERBATIM: what the grandparent forwards is what the author sealed, byte for byte"
    );
    // THE §5.4 STALENESS LAW, measured: the planet's picture changes while the system's
    // OWN statements stay identical, and the word goes on all the same, or
    // a grandchild's change would be invisible on the load-bearing draw path.
    let sealed_p2 = vd_wire::session_flow::seal_relay_statements(&[
        vd_wire::session_flow::RelayedStatement::Body {
            subject: story.planet,
            stmt: vd_wire::session_flow::BodyStmt::SelfLook {
                bag: vd_core::look::look_bag(&Boundary::Shell { r: 2.0 }),
            },
            authored_at: UniverseTick(10),
        },
    ]);
    on_window_relay(
        vd_wire::intershard::WindowRelay {
            child: s_coord,
            realm_fence: Fence(5),
            own: sealed_s.clone(), // the system's own half UNCHANGED
            interior: vec![vd_wire::intershard::InteriorRelay {
                child: story.planet,
                child_fence: Fence(3),
                own: sealed_p2.clone(),
            }],
        },
        NodeId(71),
        &cfg_g,
        &clock,
        &g_attested,
        &mut g_held,
        &mut stats,
    );
    let out = (&mut stats, &mut outbox);
    forward(&clock, Fence(6), &mut g_held, &mut windows, out);
    assert_eq!(
        stats.window_relays_forwarded, 2,
        "a grandchild-only change goes on (§5.4)"
    );
    // The read-only gate views hand back BYTES, never values (the same seal discipline):
    // the held own half and the held interior half, verbatim.
    assert_eq!(g_held.statements_for(story.system), Some(sealed_s));
    assert_eq!(
        g_held.interior_for(story.system),
        Some(vec![vd_wire::intershard::InteriorRelay {
            child: story.planet,
            child_fence: Fence(3),
            own: sealed_p2,
        }])
    );
}

/// look_horizon.md §6 SLICE 6 — RELAY EGRESS, measured against §5.2's formula
/// `W × C × blob × rate`, WITH the gateway multiplier MEASURED rather than assumed (★ since F8-17b's rule (n) W is the number of
/// GATEWAYS, one window for everybody each, and no more the number of lookers): the same
/// held children speak the same number of times under one open window and under two, and
/// the two-window egress must be EXACTLY double; with a second held child the egress must be
/// exactly the per-child blob sum times W times the re-ship count. The blob is the
/// DEPARTURE-FIXTURE class, built through the REAL codecs at THE world's own numbers (the
/// home system's sealed batch: its 5-row level + its own look + 5 markers, plus the 5
/// slice-3 interior batches), and its size is PINNED — §5.4's law that this design does not
/// change rows per fold has its bytes-per-relay counterpart pinned here.
#[test]
fn slice6_relay_egress_measured_equals_w_times_c_times_blob_times_rate() {
    let cfg_w = vd_physics::worldgen::UniverseConfig::world(15.0, 0.05);
    let galaxy = vd_core::worldgen::GALAXY;
    // The layer of the star systems names the home and the system beside it. Each of the two is built as its own shard
    // boots it. (The whole world holds 3.5 million bodies, and a test that builds it needs 7 GB of memory.)
    let layer = vd_physics::worldgen::system_layer_view(0, &cfg_w);
    let home = vd_core::worldgen::default_home_realm(layer.regions()).expect("home");
    let sibling = layer
        .regions()
        .iter()
        .filter(|r| r.parent == Some(galaxy))
        .map(|r| r.realm)
        .find(|s| *s != home)
        .expect("a ring sibling");
    let two: BTreeMap<RealmId, vd_physics::worldgen::LitBootWorld> = [home, sibling]
        .into_iter()
        .map(|system| {
            let held = BTreeSet::from([system]);
            let boot = vd_physics::worldgen::shard_boot_world_lit(0, &cfg_w, &held, system, &held);
            (system, boot)
        })
        .collect();
    let luma: BTreeMap<RealmId, (u8, f64)> = two
        .values()
        .flat_map(|(_, _, lit)| lit)
        .map(|(r, p)| (*r, vd_physics::worldgen::marker_datum(p)))
        .collect();
    let shape_of = |realm: RealmId| {
        two.values()
            .flat_map(|(regions, _, _)| regions)
            .find(|r| r.realm == realm)
            .expect("rostered")
            .shape
    };
    // ONE system's departure-fixture batch at tick `t`, through the real codecs: the level
    // rows carry the planets' true closed-form positions, so consecutive ticks genuinely
    // change the bytes (the re-ship trigger is the fingerprint over row VALUES).
    let batch_at =
        |system: RealmId, t: u64| -> (Vec<u8>, Vec<vd_wire::intershard::InteriorRelay>) {
            let at = UniverseTick(t);
            let movers = &two[&system].1;
            // The 9 planets, and the moons the system authors about them (ruling B137 Q2).
            assert_eq!(
                movers
                    .iter()
                    .filter(|(_, m)| m.kepler_elements().is_some())
                    .count(),
                9,
                "THE world's systems orbit the derived 9 planets"
            );
            let sys_frame = vd_core::pose::frame_for_realm(system, Some(galaxy)).expect("frame");
            let rows: Vec<vd_wire::channels::RealmSnap> = movers
                .iter()
                .map(|(p, m)| {
                    let st = m.state_at(t as f64 * cfg_w.interest.tick_dt_s);
                    vd_wire::channels::RealmSnap {
                        realm: *p,
                        frame: vd_core::pose::frame_for_realm(*p, Some(system)).expect("frame"),
                        pose: vd_core::pose::StampedPose {
                            frame: sys_frame,
                            pos: st.anchor(),
                            vel: st.velocity,
                            orient: vd_core::glam::DQuat::IDENTITY,
                            universe_tick: at,
                        },
                    }
                })
                .collect();
            let mut stmts = vec![
                vd_wire::session_flow::RelayedStatement::Level { at, rows },
                vd_wire::session_flow::RelayedStatement::Body {
                    subject: system,
                    stmt: vd_wire::session_flow::BodyStmt::SelfLook {
                        bag: vd_core::look::look_bag(&shape_of(system)),
                    },
                    authored_at: at,
                },
            ];
            for (p, _) in movers {
                stmts.push(vd_wire::session_flow::RelayedStatement::Body {
                    subject: *p,
                    stmt: vd_wire::session_flow::BodyStmt::Marker {
                        luma: vd_core::look::marker_bag(
                            luma.get(p).copied(),
                            shape_of(*p).circumscribed_extent(),
                        ),
                    },
                    authored_at: at,
                });
            }
            let own = vd_wire::session_flow::seal_relay_statements(&stmts);
            let interior = movers
                .iter()
                .map(|(p, _)| vd_wire::intershard::InteriorRelay {
                    child: *p,
                    child_fence: Fence(3),
                    own: vd_wire::session_flow::seal_relay_statements(&[
                        vd_wire::session_flow::RelayedStatement::Level {
                            at,
                            rows: Vec::new(),
                        },
                        vd_wire::session_flow::RelayedStatement::Body {
                            subject: *p,
                            stmt: vd_wire::session_flow::BodyStmt::SelfLook {
                                bag: vd_core::look::look_bag(&shape_of(*p)),
                            },
                            authored_at: at,
                        },
                    ]),
                })
                .collect();
            (own, interior)
        };
    // One measured run: `w` open windows (one of each gateway), `children` held, each of them speaks `N_RESHIPS` times.
    const N_RESHIPS: u64 = 3;
    let run = |w: u64, children: &[RealmId]| -> (u64, BTreeMap<RealmId, usize>, u64) {
        let clock = ClockSample {
            local_tick: vd_core::TickId(4),
            universe_tick: UniverseTick(0),
            epoch: vd_core::EpochId(1),
            synced: true,
            ..ClockSample::default()
        };
        let mut held = RelayHeld::default();
        let mut windows = OpenWindows::default();
        for i in 0..w {
            opens_for_everybody(&mut windows, (NodeId(400 + i), WindowId(1)), &clock);
        }
        let mut stats = StubStats::default();
        let mut outbox = OutboundBox::default();
        for t in 0..N_RESHIPS {
            for c in children {
                let (own, interior) = batch_at(*c, t);
                let word = RelayHeldEntry {
                    seen: clock.local_tick,
                    fence: Fence(5),
                    own,
                    interior,
                };
                held.hear(*c, word);
            }
            let out = (&mut stats, &mut outbox);
            forward(&clock, Fence(6), &mut held, &mut windows, out);
        }
        // THE WIRE, matched byte-for-byte against a CONSTRUCTED expectation (g_verbatim's
        // move): the emit order is deterministic (BTreeMap: windows by node, then held
        // children by realm), so every message's full bytes are re-derivable — no decode,
        // no refutable match, and per-child blob sizes fall out of the zip. One child's
        // blob size must be constant across re-ships (values change, layout does not).
        let mut kids: Vec<RealmId> = children.to_vec();
        kids.sort_unstable();
        let mut blobs: BTreeMap<RealmId, usize> = BTreeMap::new();
        let mut total = 0u64;
        let mut i = 0usize;
        for t in 0..N_RESHIPS {
            for wi in 0..w {
                for c in &kids {
                    let (own, interior) = batch_at(*c, t);
                    let expected = postcard::to_allocvec(&ShardToGateway::WindowRelayed {
                        realm_fence: Fence(6),
                        window: WindowId(1),
                        child: *c,
                        child_fence: Fence(5),
                        statements: own,
                        interior,
                    })
                    .expect("encodes");
                    let (to, _, bytes, _) = &outbox.0[i];
                    assert_eq!(*to, NodeId(400 + wi), "the emit order is the derived one");
                    assert_eq!(
                        &bytes[..],
                        &expected[..],
                        "each relay is byte-identical to its constructed expectation"
                    );
                    total += bytes.len() as u64;
                    let prior = blobs.insert(*c, bytes.len());
                    assert_eq!(
                        prior.unwrap_or(bytes.len()),
                        bytes.len(),
                        "one child's blob size is constant across re-ships"
                    );
                    i += 1;
                }
            }
        }
        assert_eq!(i, outbox.0.len(), "every emitted message was matched");
        (total, blobs, stats.window_relays_forwarded)
    };
    // W = 1, C = 1 — the base measurement.
    let (total_w1, blobs_w1, fwd_w1) = run(1, &[home]);
    let blob = *blobs_w1.get(&home).expect("the home blob was measured");
    assert_eq!(fwd_w1, N_RESHIPS, "each word of the child goes on once");
    assert_eq!(
        total_w1,
        blob as u64 * N_RESHIPS,
        "W=1, C=1: egress == blob × rate"
    );
    // THE GATEWAY MULTIPLIER, measured: two windows double the egress exactly.
    let (total_w2, _, fwd_w2) = run(2, &[home]);
    assert_eq!(fwd_w2, 2 * N_RESHIPS);
    assert_eq!(
        total_w2,
        2 * total_w1,
        "W=2 doubles the egress: the W term is real, not assumed"
    );
    // THE CHILD MULTIPLIER, measured: a second held child (the ring sibling, same 5-planet
    // class) adds exactly its own per-child blob, per window, per re-ship.
    let (total_c2, blobs_c2, fwd_c2) = run(2, &[home, sibling]);
    let blob_sib = *blobs_c2
        .get(&sibling)
        .expect("the sibling blob was measured");
    assert_eq!(fwd_c2, 2 * 2 * N_RESHIPS);
    assert_eq!(
        total_c2,
        2 * N_RESHIPS * (blob as u64 + blob_sib as u64),
        "W=2, C=2: egress == W × Σ_child blob × rate",
    );
    // THE PIN (slice 6): the departure-fixture blob in bytes — §5.2's ~1 045 B estimate,
    // measured. A wire or codec change that moves this number flips it loudly.
    // RE-BASELINED 1118 → 1142 B at the cell activation (real-scale addendum §A6.4, the ONE
    // measured wire cost): every pose now rides normalized, so the postcard varints carry the
    // integer cells (+24 B here). Schema unchanged, PROTO_MINOR unmoved.
    // ★ RE-BASELINED 2124 → 2123 B in S12 (2026-08-28). The galaxy shape moved every placement,
    // so one pose's postcard varint fell to a shorter length. Schema unchanged, PROTO_MINOR unmoved
    // — a codec or wire change would move this number by far more than one byte, which is what the
    // pin is here to catch.
    // ★ RE-BASELINED 2123 → 2124 B on 2026-08-31. A pushed star now SNAPS to the galaxy's own
    // cell grid: a galaxy counts in whole cells and a catalogue row carries no sub-cell part, so an
    // off-cell star was drawn up to half a cell from where the world placed it. The snap moved one
    // pose's integer cell by one, and a postcard varint carrying a larger cell is one byte longer.
    //
    // A ONE-BYTE MOVE IS THE PIN WORKING. A codec or schema change moves it by far more, which is
    // what this pin exists to catch. Schema unchanged, PROTO_MINOR unmoved.
    // ★ RE-BASELINED 2124 → 2213 B on 2026-09-09 (ruling V13 L27): the home system is the NAMED
    // earth-like one, which the galaxy places 1.9 × 10¹⁸ m from its origin, so every pose of the
    // departure fixture carries a large integer cell and its postcard varint grows (+89 B over the
    // fixture's rows). Schema unchanged, PROTO_MINOR unmoved.
    // ★ RE-BASELINED 2213 → 2692 B on 2026-10-27 (ruling B137 Q2): the star system authors its planets' MOONS, so the
    // home system's departure batch carries a row, a marker and an interior for each of its moons as well as its planets
    // (+479 B). Schema unchanged, PROTO_MINOR unmoved.
    assert_eq!(
        blob, 2692,
        "the pinned departure-fixture relay blob (bytes)"
    );
    eprintln!(
        "[slice6] RELAY EGRESS measured == formula: blob {blob} B (sibling {blob_sib} B; \
         §5.2 modelled ~1045 B) · W=1 egress {total_w1} B / {N_RESHIPS} re-ships · W=2 \
         doubles exactly · W=2,C=2 {total_c2} B == 2 × {N_RESHIPS} × ({blob}+{blob_sib}). \
         At the §5.1 reference model (W=50, C=3, 50 Hz re-ship): {:.1} MB/s per shard",
        50.0 * 3.0 * blob as f64 * 50.0 / 1.0e6,
    );
}

/// look_horizon.md §6 SLICE 6 — THE UNION OVER-DRAW, measured at interim scale (D-LOOK-2):
/// the shared per-realm verdict is the UNION over every observer's in-band set (the owner's
/// one-verdict-per-realm ruling), so rows are drawn for one observer because ANOTHER
/// observer's verdict is more generous. Two occupants of THE world's galaxy — one parked
/// near the home star, one 300 m short of a ring sibling — and the measurement: the fold's
/// published verdict equals the union of the two out-of-band singleton sets, and each
/// observer over-draws exactly the OTHER's child (its own look + its 5-planet interior = 6
/// drawn realm rows per fold, at the departure-fixture row model). The number the D-LOOK-2
/// ledger row records; UNMEASURED at near-real scale, by design.
#[test]
fn slice6_the_union_over_draw_is_measured_at_interim_scale() {
    let cfg_w = vd_physics::worldgen::UniverseConfig::world(15.0, 0.05);
    // What a galaxy's shard sees: the star systems, and nothing that is inside them.
    let world = vd_physics::worldgen::system_layer_view(0, &cfg_w);
    let galaxy = vd_core::worldgen::GALAXY;
    let scope = world.neighbourhood(&BTreeSet::from([galaxy]));
    let galaxy_row = scope
        .iter()
        .find(|r| r.realm == galaxy)
        .expect("the galaxy is rostered");
    let home = vd_core::worldgen::default_home_realm(world.regions()).expect("home");
    // ★ AT THE GALAXY'S RUNG, NOT THE CHILD'S (slice S9). Every region read here is a direct child of
    // the galaxy, so its `center` is stated in the GALAXY's frame — and reading it with the child's
    // own ruler was out by 2048×. What made this one instructive is that the ORACLE and the fixture's
    // observer positions both used the wrong ruler, so they agreed with each other perfectly; only
    // the REAL fold, which reads the centre correctly, disagreed. Two wrongs that agree look exactly
    // like a right answer until something honest shows up.
    // The step is read off the galaxy ROW, which is the parent of every region this closure sees —
    // `metres_in` takes the parent itself, so a child's step cannot be substituted for it.
    let centre_of = |r: &vd_core::geometry::RealmRegion| r.center.metres_in(galaxy_row);
    let systems: Vec<(RealmId, DVec3)> = scope
        .iter()
        .filter(|r| r.parent == Some(galaxy))
        .map(|r| (r.realm, centre_of(r)))
        .collect();
    // DERIVED: the literal 3 was a retired census. What this test needs is that the galaxy
    // holds MORE THAN ONE system, so a sibling exists to measure the home against.
    assert!(
        systems.len() >= 2,
        "the galaxy holds a home system and at least one sibling: {}",
        systems.len()
    );
    let (sib, sib_centre) = *systems
        .iter()
        .find(|(s, _)| *s != home)
        .expect("a ring sibling");
    // Observer A: 300 m from the home star (deep inside its 11 458 m visibility band) — measured
    // from the home's AUTHORED placement, which since 2026-09-09 (ruling V13 L27) is not the
    // galaxy's origin: the named home stands where the galaxy puts it.
    // Observer B: 300 m from the ring sibling, along the same fixed axis — never "toward the
    // galaxy origin", because the sibling may BE the system at the origin (it is, since the named
    // home moved off it), and a step along a zero vector is no position.
    let (_, home_centre) = *systems
        .iter()
        .find(|(s, _)| *s == home)
        .expect("the galaxy authors the home's placement");
    let pos_a = home_centre + DVec3::new(0.0, 0.0, -300.0);
    let pos_b = sib_centre + DVec3::new(0.0, 0.0, -300.0);
    // THE OUT-OF-BAND SINGLETON SETS (the oracle): which children each observer's own
    // position puts in band — the per-observer verdict a per-session fold WOULD have
    // computed. Asserted disjoint singletons so the union measurement has teeth.
    let in_band_of = |pos: DVec3| -> BTreeSet<RealmId> {
        scope
            .iter()
            .filter(|r| r.parent == Some(galaxy))
            .filter(|r| r.aoi.in_range(false, (centre_of(r) - pos).length()))
            .map(|r| r.realm)
            .collect()
    };
    let set_a = in_band_of(pos_a);
    let set_b = in_band_of(pos_b);
    // ★ THE ORACLE IS "THE SETS DIFFER", NOT "THEY ARE SINGLETONS" (2026-08-31). These asserted one
    // star each, which was true while a galaxy held three and its stars were far apart. A galaxy now
    // holds a real census, so a position 300 m from one star has several others in band — that is the
    // world being dense, not the fold being wrong.
    //
    // What the assertion below actually needs is that the two observers see DIFFERENT things, so the
    // union has something to unite and `verdict == union` is not a trivial identity.
    assert!(
        set_a.contains(&home),
        "A stands at the home star: {set_a:?}"
    );
    assert!(set_b.contains(&sib), "B stands at its sibling: {set_b:?}");
    assert_ne!(
        set_a, set_b,
        "the two observers must see different sets, or the union proves nothing"
    );
    // THE REAL FOLD, both observers held: the galaxy shard's own AoI tick publishes the
    // SHARED verdict.
    let cfg = StubConfig {
        realm: galaxy,
        held_realms: StubConfig::single_realm(galaxy),
        frame: galaxy_row.frame,
        own_coord: vd_core::worldgen::coord_of_realm(&scope, galaxy)
            .expect("the galaxy has a lineage"),
        ..config()
    };
    let mut rig = Rig::with_config(cfg);
    // The grant, keyed on THE GALAXY (the shared `grant_realm` helper grants the default
    // rig realm, which this fixture is not).
    {
        let reply = DirectoryReply::Head {
            key: DirectoryKey::Realm(galaxy),
            record: Some(vd_wire::seams::directory::OwnerRecord {
                authority: AuthorityRef::Shard(SHARD),
                fence: Fence(1),
                lease_expires: UniverseTick(1_000),
                in_transfer: None,
            }),
        };
        let bytes = crate::io::bytes(
            postcard::to_allocvec(&InterShardFlow::DirectoryReply(reply)).expect("encode"),
        );
        let _ = rig.tick(vec![Inbound::Wire {
            from: ORCH,
            class: MsgClass::Saga,
            bytes,
        }]);
    }
    plant_aoi(&mut rig, scope.clone());
    let own_frame = galaxy_row.frame;
    for (i, pos) in [(1u32, pos_a), (2, pos_b)] {
        let entity = EntityId::pack(EntityKind::Player, 60, u64::from(i), i);
        let mut dot = slice6_dot(entity, own_frame, Authority::Owned { fence: Fence(1) });
        dot.pose = vd_core::pose::StampedPose::at_rest(own_frame, pos, UniverseTick(100));
        rig.world
            .resource_mut::<Dots>()
            .0
            .insert(SessionId(u128::from(i)), dot);
    }
    let _ = rig.tick(vec![]);
    let verdict = rig.world.resource::<InBandVerdict>().0.clone();
    let union: BTreeSet<RealmId> = set_a.union(&set_b).copied().collect();
    assert_eq!(
        verdict, union,
        "the shared verdict IS the union of the observers' own sets"
    );
    // THE OVER-DRAW, recorded (D-LOOK-2's interim-scale measurement): each observer's fold
    // carries the OTHER observer's child — its own look plus one row for each body that moves inside it —
    // drawn realm rows per fold that this observer's own position never asked for.
    // ★ CORRECTED (F8-15, ruling PH83): each over-drawn system is built as its own shard boots it, and its movers are
    // counted. Before, the test built every mover of the world and looked each one's parent up among the star systems
    // alone, so it found no planet and counted one row for each system.
    let interior_rows_of = |system: RealmId| {
        let held = BTreeSet::from([system]);
        let (_, movers) = vd_physics::worldgen::shard_boot_world(0, &cfg_w, &held, system, &held);
        1 + movers.len()
    };
    let overdraw_a: usize = union.difference(&set_a).map(|s| interior_rows_of(*s)).sum();
    let overdraw_b: usize = union.difference(&set_b).map(|s| interior_rows_of(*s)).sum();
    // ★ THE OVER-DRAW IS RECORDED, NOT PINNED (2026-08-31). This is D-LOOK-2's MEASUREMENT of what a
    // shared fold costs an observer — the literal (10, 10) was that cost when a galaxy held three
    // stars and each observer over-drew exactly one other system. With a real census each observer
    // over-draws however many systems the other can see, so a fixed pair of numbers records a world
    // that no longer exists.
    //
    // What must stay true is that the cost is REAL — if it were zero there would be nothing to
    // record, and the ledger entry this test feeds would be measuring nothing. The numbers
    // themselves are printed below, which is what the entry reads.
    assert!(
        overdraw_a > 0 && overdraw_b > 0,
        "a shared fold costs each observer rows it never asked for: ({overdraw_a}, {overdraw_b})"
    );
    eprintln!(
        "[slice6] UNION OVER-DRAW at interim scale (D-LOOK-2): union verdict {} children \
         (A's own {}, B's own {}); over-draw {overdraw_a} rows per fold for A and {overdraw_b} for B \
         (each child only the OTHER observer needs: 1 own look + 1 row for each mover inside it) — \
         measured at interim scale ONLY; the near-real-scale number stays owed on the ledger row",
        union.len(),
        set_a.len(),
        set_b.len(),
    );
}

/// G-STRUCTURAL-SEAL (look_horizon.md §6 slice 3): production code in `vd-sim` contains NO
/// call to any relay-open function — the HR1 guarantee across two hops as a TEST, not a
/// claim. The scan strips line comments and stops at each file's `#[cfg(test)]` boundary
/// (tests may lawfully open a seal to assert its content; a realm never does). Two positive
/// controls keep it honest: the needle exists in the raw sources (so the scanner hunts a
/// real name), and the crate's own files were actually walked.
///
/// ★ CORRECTED (F8-13; ruling PH83; the step 1 plan's §3.114 item 8): A FILE OF THE `tests` FOLDER IS TEST CODE AS A
/// WHOLE. It holds no `#[cfg(test)]` line of its own, because `stub.rs` declares the folder's module under one, so the
/// scan read such a file as production code and refused gate 5's helper, which opens a batch to read its rows. The scan
/// checks that declaration first: a `tests` folder that joins the production build makes this gate fail.
#[test]
fn g_structural_seal_vd_sim_production_code_calls_no_open_function() {
    let needle = ["open_", "relay"].concat(); // split so this file's own scan cannot self-trip
    let src = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let mut files = Vec::new();
    let mut pending = vec![src.clone()];
    while let Some(dir) = pending.pop() {
        for entry in std::fs::read_dir(&dir).expect("vd-sim src dir reads") {
            let path = entry.expect("dir entry reads").path();
            if path.is_dir() {
                pending.push(path);
            } else {
                // EVERY file — a stray non-source file reads lossily and scans inert,
                // which is cheaper than an uncoverable extension-filter arm (HR5).
                files.push(path);
            }
        }
    }
    let holder = files
        .iter()
        .find(|p| p.ends_with("stub.rs"))
        .expect("anti-vacuity: the holder's own file is in the walk");
    assert!(
        std::fs::read_to_string(holder)
            .expect("source reads")
            .contains(&["#[cfg", "(test)]\nmod tests;"].concat()),
        "the `tests` folder is test code only while `stub.rs` declares its module under the test configuration"
    );
    let mut raw_hits = 0usize;
    for path in &files {
        let content =
            String::from_utf8_lossy(&std::fs::read(path).expect("source reads")).into_owned();
        raw_hits += content.matches(&needle).count();
        let production = content
            .split_once("#[cfg(test)]")
            .map_or(content.as_str(), |(prod, _)| prod);
        let in_src = path.strip_prefix(&src).expect("a walked file is under src");
        let test_code = in_src.iter().any(|part| part == "tests");
        let scanned = if test_code { "" } else { production };
        for (n, line) in scanned.lines().enumerate() {
            let code = line.split("//").next().expect("split yields a first part");
            let clean = !code.contains(&needle);
            let at = format!("{}:{}", path.display(), n + 1);
            assert!(
                clean,
                "G-STRUCTURAL-SEAL: {at} calls a relay-open function in production code — \
                 a realm may hold and forward sealed bytes, never read them (HR1; the Q2 \
                 ruling; look_horizon.md §2 ASK A)"
            );
        }
    }
    assert!(
        raw_hits > 0,
        "anti-vacuity: the needle never appears anywhere — the scanner hunts a dead name"
    );
}

/// Slice C1, the Q2-relay ship (the up-shape ship's rewritten successor — owner-approved
/// 2026-08-16, owner_decisions_2026-08-15.md addendum + window_lane.md §5 RULINGS): with a
/// resolved parent this shard ships its VERBATIM self-authored statements — sealed — on the
/// parent's resolve (the relay-subscription moment), holds its tongue while nothing changed
/// off the cadence, re-asserts on the AoI cadence (a restarted parent holds relays only in
/// RAM), ships nothing with no parent, and a shard with no self-look and no markers ships
/// nothing at all (absence of data, never an empty batch).
#[test]
fn the_relay_ship_sends_sealed_statements_on_resolve_change_and_cadence() {
    let mut rig = Rig::new();
    rig.grant_realm();
    plant_aoi(
        &mut rig,
        vec![
            root_region(),
            own_region(),
            aoi_child(OTHER_REALM, OWN_REALM, 100.0, 0),
        ],
    );
    // Parent resolves at an OFF-cadence tick: the memo never matches a fresh parent, so the
    // resolve itself ships (the relay-subscription moment) — no waiting for a beat.
    rig.world.resource_mut::<ParentRealmNode>().0 = Some(ANCESTOR);
    rig.set_local_tick(31);
    let ships = window_relays(&rig.tick(vec![]));
    assert_eq!(ships.len(), 1, "the parent's resolve ships immediately");
    assert_eq!(ships[0].0, ANCESTOR, "addressed to the resolved parent");
    assert_eq!(
        ships[0].1.child.lowered(),
        OWN_REALM,
        "the routing key is this shard's own coord"
    );
    // The seal opens (HERE, in the test — the PARENT never opens it) to the child's verbatim
    // statements. ONE constructed-expected equality (HR5: no let-else destructure whose
    // refusal arm a green test can never take): the authored interior level FIRST — built
    // from the same placement head the producer read — then the realm's own look about
    // ITSELF (SL3: the boot extent, nothing else).
    let opened = vd_wire::session_flow::open_relay_statements(&ships[0].1.own)
        .expect("the child's own seal opens");
    let (expected_rows, at) = {
        let cfg_realm = rig.world.resource::<StubConfig>().realm;
        let at = rig.world.resource::<ClockSample>().universe_tick;
        let placements = rig.world.resource::<Placements>();
        let head = placements.0.head(cfg_realm).expect("the writer authored");
        let regions = rig.world.resource::<RealmRegions>();
        (regions.authored_realm_snaps(cfg_realm, head), at)
    };
    assert_eq!(
        expected_rows.iter().map(|r| r.realm).collect::<Vec<_>>(),
        vec![OTHER_REALM],
        "the authored interior — one row per direct child, nothing deeper"
    );
    // ★ NOBODY LOOKS, SO THE CHILD SLEEPS, AND A SLEEPING CHILD RIDES NO RELAY (owner decision 3,
    // 2026-09-02 — R10). The level carries no row and no marker for it: the relay states the
    // children in range, exactly as a window does. The realm's own look still goes up.
    assert_eq!(
        opened,
        vec![
            vd_wire::session_flow::RelayedStatement::Level { at, rows: vec![] },
            vd_wire::session_flow::RelayedStatement::Body {
                subject: OWN_REALM,
                stmt: vd_wire::session_flow::BodyStmt::SelfLook {
                    bag: vd_core::look::look_bag(&own_region().shape),
                },
                authored_at: at,
            },
        ],
        "verbatim: the level leads (empty — its one child sleeps), the self-look follows"
    );
    // A LOOKER ARRIVES: the child comes into range on this tick's fold, and the relay of this same tick
    // carries its row. (★ RESTATED with F8-17b, rule (o): the realm judges who is in range first, and speaks behind that. Before, the relay
    // read the verdict of the tick before, and the row came one tick later.)
    insert_owned_dot(&mut rig, SESSION, player(7), DVec3::new(500.0, 0.0, 0.0));
    rig.set_local_tick(33);
    let ships = window_relays(&rig.tick(vec![]));
    assert_eq!(
        ships.len(),
        1,
        "the interior changed, so the relay ships off-cadence"
    );
    let opened = vd_wire::session_flow::open_relay_statements(&ships[0].1.own)
        .expect("the child's own seal opens");
    assert_eq!(
        opened[0],
        vd_wire::session_flow::RelayedStatement::Level {
            at,
            rows: expected_rows,
        },
        "the child in range rides the level"
    );
    assert_eq!(
        opened.len(),
        2,
        "the level and the self-look, and no marker: a parent draws no child (step 5)"
    );
    // Unchanged + off-cadence: send-on-change holds its tongue.
    rig.set_local_tick(35);
    assert!(
        window_relays(&rig.tick(vec![])).is_empty(),
        "nothing changed, no beat — no ship"
    );
    // The AoI cadence re-asserts (tick 40, cadence 10): a restarted parent re-learns the seal.
    rig.set_local_tick(40);
    assert_eq!(
        window_relays(&rig.tick(vec![])).len(),
        1,
        "the cadence re-assert ships"
    );
    // Parent unresolved (the root; a boot race): nothing ships, even on the cadence.
    rig.world.resource_mut::<ParentRealmNode>().0 = None;
    rig.set_local_tick(50);
    assert!(
        window_relays(&rig.tick(vec![])).is_empty(),
        "no resolved parent, no ship"
    );
    // A shard whose realm is absent from its forest states no look, and with no marker roster
    // it has NO bodies: parent resolved and on the cadence, it still ships nothing.
    rig.world.resource_mut::<ParentRealmNode>().0 = Some(ANCESTOR);
    plant_aoi(&mut rig, vec![root_region()]);
    rig.set_local_tick(60);
    assert!(
        window_relays(&rig.tick(vec![])).is_empty(),
        "no bodies to state — an empty batch is never sent"
    );
}

#[test]
fn the_read_only_diagnosis_accessor_answers_both_ways() {
    // `RelayHeld::statements_for` is the ONLY window a harness or a gate has onto a private store, so both arms
    // of it are driven here rather than only from the crates that read it (HR5: a crate covers its own surface).
    let mut held = RelayHeld::default();
    assert_eq!(
        held.statements_for(OTHER_REALM),
        None,
        "nothing held for a child that never spoke"
    );
    says_of_itself(&mut held, OTHER_REALM, TickId(1), Fence(2), &[7, 7, 7]);
    assert_eq!(
        held.statements_for(OTHER_REALM),
        Some(vec![7, 7, 7]),
        "the SEALED bytes come back verbatim — this hands them over, it never opens them"
    );
    // ★ WHOEVER LEFT THE REALM HAS NO WORD HERE ANY MORE, and there is no news of it (ADDED by F8-17b behind the control s107). So a ship that flies out and is back
    // a second later is not spoken of by its word from before that, with whoever was in it then.
    held.forget(OTHER_REALM);
    assert_eq!(held.statements_for(OTHER_REALM), None);
    assert!(held.take_news().is_empty());
}

#[test]
fn a_realm_states_its_own_look_with_no_child_and_no_parent() {
    // THE ROOM, STATED BY THE PARTY THAT OWNS IT. The box a player is standing INSIDE used to
    // be authored by the router out of its own copy of the seed forest. It is stated here
    // instead, by the shard that owns the realm, out of the one geometric fact a realm holds
    // about ITSELF: its own boundary. Nothing about where it sits is involved, so the ground
    // rule is untouched — and since Slice C2 nobody else can state it at all (SL3 reached).
    //
    // The fixture is deliberately BARE: no AoI child anywhere, no parent, nothing arriving.
    let mut rig = Rig::new();
    rig.grant_realm();
    plant_aoi(&mut rig, vec![root_region(), own_region()]);
    insert_owned_dot(&mut rig, TRIG_SESSION, player(7), DVec3::ZERO);
    let open = GatewayToShard::WindowOpen {
        window: WindowId(1),
        scope: WindowScope::Occupants,
        static_held: None,
    };
    let bodies = window_bodies(&rig.tick(vec![wire_msg(GATEWAY, MsgClass::Control, &open)]));
    assert_eq!(bodies.len(), 1, "exactly one body: this realm's own look");
    let (to, window, subject, stmt) = &bodies[0];
    assert_eq!(*to, GATEWAY, "routed to the window's opener");
    assert_eq!(*window, WindowId(1));
    assert_eq!(
        *subject, OWN_REALM,
        "a realm states a look only about itself"
    );
    // Compared as a WHOLE constructed value (HR5: a `let…else { panic! }` leaves an
    // uncoverable false arm): the statement IS a self-look carrying this realm's own boundary,
    // verbatim — and no position, because the type has no such field.
    assert_eq!(
        *stmt,
        BodyStmt::SelfLook {
            bag: vd_core::look::look_bag(&own_region().shape)
        },
        "a realm's own body is a SelfLook of its own boundary, never a marker"
    );
    // Send-on-change: an unchanged look is not re-stated next tick.
    assert!(
        window_bodies(&rig.tick(vec![])).is_empty(),
        "the room does not re-state itself every tick"
    );
}

#[test]
fn a_shard_whose_own_realm_is_absent_from_its_forest_states_no_look() {
    // The refusal arm of `own_shape`. A shard planted with a forest its own realm is not in
    // cannot state a boundary for itself — and the honest answer is to say nothing, not to
    // invent one. (`own_frame` degrades the same way, to the ambient root's frame.) With no
    // child carrying a marker either, the window is served no body at all.
    let mut rig = Rig::new();
    rig.grant_realm();
    plant_aoi(&mut rig, vec![root_region()]); // no `own_region()`
    insert_owned_dot(&mut rig, TRIG_SESSION, player(7), DVec3::ZERO);
    assert_eq!(
        rig.world
            .resource::<RealmRegions>()
            .own_shape(OWN_REALM)
            .map(|s| s.realm),
        None,
        "a realm absent from the planted forest has no outline to state"
    );
    let open = GatewayToShard::WindowOpen {
        window: WindowId(1),
        scope: WindowScope::Occupants,
        static_held: None,
    };
    assert!(
        window_bodies(&rig.tick(vec![wire_msg(GATEWAY, MsgClass::Control, &open)])).is_empty(),
        "no look invented for a realm this shard was never told the shape of"
    );
}

#[test]
fn the_membership_verdict_holds_a_passed_realm_across_grace() {
    // No flicker: a realm the dot has PASSED stays in the verdict for the whole grace window
    // (the grace latch holds `next_in` true), so NOTHING ships until the grace lapses — then
    // exactly one removal. The verdict's anti-blink guarantee, the direct twin of the demand
    // grace hold, on the SAME transition (HR3 — no second AoI derivation exists).
    let grace = 3;
    let mut rig = Rig::new();
    rig.grant_realm();
    plant_aoi(
        &mut rig,
        vec![
            root_region(),
            own_region(),
            aoi_child(OTHER_REALM, OWN_REALM, 100.0, grace),
        ],
    );
    insert_owned_dot(
        &mut rig,
        TRIG_SESSION,
        player(7),
        DVec3::new(500.0, 0.0, 0.0),
    );
    // Tick 1: acquire ⇒ the realm is ADDED.
    let v = window_memberships(&rig.tick(opens_inside(OWN_REALM)));
    assert_eq!(v.len(), 1, "one add on acquire");
    assert_eq!(v[0].2, vec![OTHER_REALM], "the child it acquired");
    // Move OUT of the AoI band ⇒ grace begins; the realm is HELD (still `next_in`) ⇒ nothing
    // ships for `grace` ticks.
    move_dot(&mut rig, TRIG_SESSION, DVec3::new(3000.0, 0.0, 0.0));
    for _ in 0..grace {
        assert!(
            window_memberships(&rig.tick(vec![])).is_empty(),
            "a passed realm is held across the grace window — no flicker"
        );
    }
    // Grace lapses ⇒ the realm finally leaves the verdict (exactly one removal), and for this gateway it stands still no more (stage S4t).
    let gone = |window| (GATEWAY, WindowId(window), vec![], vec![OTHER_REALM]);
    let v = window_memberships(&rig.tick(vec![]));
    assert_eq!(v, [gone(2), gone(1)], "one removal once grace lapses");
}

/// ★ A STATIC ROSTER IS STATED ONCE, NOT TWENTY TIMES A SECOND (slice S10; owner-approved
/// 2026-08-27). THIS IS THE TEST THE CHANGE EXISTS FOR.
///
/// Before the split, the author's FULL direct-child roster rode the per-tick frame on the latest-wins
/// UNRELIABLE lane, where repetition IS the loss story. That is right for a mover and wrong for a star.
/// MEASURED at the target census: 150,000 rows × 95 bytes × 20 Hz = **285 MB/s per subscriber**, and not
/// one byte of it changes — a galaxy's systems do not move, which the world's own placement golden pins
/// across ticks 0, 1,000 and 50,000. The 14.2 MB message does not fit a datagram at all.
///
/// Driven over MANY ticks so a per-tick regression cannot hide inside a two-tick window.
#[test]
fn a_static_roster_is_stated_once_and_the_frame_keeps_only_its_stamp() {
    let mut rig = window_rig();
    let sent = rig.tick(opens_inside(OWN_REALM));
    let (still, ends) = still_and_ends(&sent, &[WindowId(1)]);
    assert_eq!(still.len(), 1, "stated on open");
    assert_eq!(
        ends,
        [(GATEWAY, WindowId(2))],
        "and the players' opening ends"
    );

    // TWENTY MORE TICKS — one second of a world where nothing moves.
    let mut rosters = 0usize;
    let mut frames = 0usize;
    for t in 2..=21 {
        rig.set_local_tick(t);
        let sent = rig.tick(vec![]);
        rosters += window_static_rows(&sent).len();
        frames += window_frames(&sent).len();
    }
    // ★ THE ASSERTION. Under the old lane this would be TWENTY — one full roster per tick.
    assert_eq!(
        rosters, 0,
        "a roster that never changes must say nothing for a whole second"
    );
    // …and the frame still arrives every tick, because its STAMP is what the composer aligns chains
    // on. The saving is the rows, never the beat: a missing frame would be a different defect.
    assert_eq!(frames, 20, "the per-tick stamp is still owed every tick");
    // …carrying no rows at all, because every child here is static.
    rig.set_local_tick(22);
    let sent = rig.tick(vec![]);
    assert!(window_frames(&sent)[0].4.is_empty());
    let stats = rig.world.resource::<StubStats>();
    let said = (stats.window_static_rows_sent, stats.window_openings_ended);
    assert_eq!(said, (1, 1), "once, across 22 ticks");
    assert_eq!(
        stats.window_frame_rows_sent, 0,
        "no row rode the lossy lane"
    );
}

/// ★ A CHANGED BODY STILL SHIPS (slice S10) — the half a DIGEST could break.
///
/// The send-on-change baseline used to keep each subject's WHOLE bag and compare it byte by byte. It
/// keeps an 8-byte digest now, which removes one held vector per direct child per subscriber (150,000
/// of them at the target census), the per-tick comparison over all of them, and the free-plus-realloc
/// of every one on each keep-alive beat.
///
/// The existing suite pins the "unchanged holds its tongue" half. NOTHING pinned the other half, and it
/// is the one a digest can get wrong: if the baseline stopped noticing a real change, a subscriber would
/// keep drawing a stale body and no test would say so. This drives it — the same subject, a genuinely
/// different bag, must re-ship.
#[test]
fn a_changed_body_re_ships_past_the_digest_baseline() {
    let mut rig = window_rig();
    let open = GatewayToShard::WindowOpen {
        window: WindowId(1),
        scope: WindowScope::Occupants,
        static_held: None,
    };
    let sent = rig.tick(vec![wire_msg(GATEWAY, MsgClass::Control, &open)]);
    let first = window_bodies(&sent);
    assert!(!first.is_empty(), "bodies ship on open");

    // Tick again, unchanged: the baseline holds its tongue. (Also the control for the assertion
    // below — without it, a re-ship could be the lane shipping every tick regardless.)
    rig.set_local_tick(2);
    assert!(
        window_bodies(&rig.tick(vec![])).is_empty(),
        "unchanged — nothing re-ships"
    );

    // NOW CHANGE THE REALM'S OWN DATUM (the light its self-look carries — since step 5 a parent
    // states no child body, so the own look is the one bag that can change). It genuinely differs,
    // so the baseline must notice.
    rig.world
        .resource_mut::<ChildLuma>()
        .0
        .insert(OWN_REALM, (6, 0.75));
    rig.set_local_tick(3);
    let after = window_bodies(&rig.tick(vec![]));
    assert!(
        after.iter().any(|b| b.2 == OWN_REALM),
        "a changed body must re-ship: a digest that stopped noticing would leave the subscriber \
         drawing a stale marker forever, and only this assertion would see it. Got {after:?}"
    );
}

#[test]
fn an_occupants_window_ships_rows_bodies_and_membership_send_on_change() {
    // §2.9 steps 1/3/4/5 for a gateway whose player stands here (RESTATED by F8-17b, rule (n)): on the
    // window for everybody ONE WindowFrame per tick (hop: None, the authored roster verbatim, stamped at
    // the one universe tick) and the self-look ON OPEN; on the players' own window the SL7 verdict as one
    // added-batch and the end of the opening — then a SECOND tick ships the per-tick frame again and
    // NOTHING else (send-on-change holds its tongue).
    let mut rig = window_rig();
    let sent = rig.tick(opens_inside(OWN_REALM));
    let frames = window_frames(&sent);
    assert_eq!(frames.len(), 1, "ONE frame per tick for everybody");
    let (to, window, at, hop, rows) = &frames[0];
    assert_eq!(*to, GATEWAY);
    assert_eq!(*window, WindowId(1));
    assert_eq!(*at, UniverseTick(100), "stamped at the one universe tick");
    assert_eq!(*hop, None, "an occupant already stands in this frame");
    // ★ RE-BASED IN S10: the per-tick frame carries the children that MOVE. Both children in this
    // fixture are static, so the frame's row list is EMPTY and the roster arrives once on the reliable
    // lane instead — 285 MB/s per subscriber saved at the target census, for bytes that never change.
    assert!(
        rows.is_empty(),
        "a static child does not ride the per-tick frame: {rows:?}"
    );
    // …and the FULL roster arrived ONCE, on the reliable lane, in the sender's own frame.
    let (statics, ends) = still_and_ends(&sent, &[WindowId(1)]);
    assert_eq!(statics.len(), 1, "one static roster for everybody");
    assert_eq!(ends, [(GATEWAY, WindowId(2))], "the end of the opening");
    let rows = &statics[0].2;
    // ★ THE CHILDREN IN RANGE (owner decision 3, 2026-09-02 — R10): the dot at 500 m puts the
    // armed child in its band; the quiet child 40 km out has an inert band and sleeps. A sleeping
    // child rides no roster and states no marker — the star field, not the window, shows a star
    // nobody is near.
    assert_eq!(
        rows.len(),
        1,
        "the sleeping child rides no roster: {rows:?}"
    );
    assert_eq!(rows[0].realm, OTHER_REALM);
    assert_eq!(rows[0].frame, frame_of(OTHER_REALM));
    assert_eq!(rows[0].pose.frame, frame_of(OWN_REALM));
    assert_eq!(fm(rows[0].pose.pos), WINDOW_CHILD_CENTER);
    // The bodies: the realm's OWN look (its boot extent, SL3) and nothing about its children —
    // a parent positions them and never draws them (step 5, 2026-09-04).
    let bodies = window_bodies(&sent);
    assert_eq!(bodies.len(), 1, "{bodies:?}");
    assert_eq!(bodies[0].2, OWN_REALM);
    assert_eq!(
        bodies[0].3,
        BodyStmt::SelfLook {
            bag: vd_core::look::look_bag(&Boundary::Shell { r: 100_000.0 })
        },
        "the look IS the realm's own boot extent, framed by the one shared codec"
    );
    // The verdict: the armed child is in the dot's band; the quiet child (inert band) is not.
    assert_eq!(
        window_memberships(&sent),
        vec![(GATEWAY, WindowId(2), vec![OTHER_REALM], vec![])]
    );
    // Second tick: the per-tick frame repeats (its STAMP is what the composer aligns chains on, so it
    // is owed every tick even when it carries no rows); bodies, membership and the static roster are
    // all send-on-change quiet.
    rig.set_local_tick(2);
    let sent = rig.tick(vec![]);
    assert_eq!(window_frames(&sent).len(), 1);
    assert_eq!(window_bodies(&sent), vec![]);
    assert_eq!(window_memberships(&sent), vec![]);
    assert_eq!(
        window_static_rows(&sent),
        vec![],
        "★ THE WHOLE POINT: a roster that did not change says nothing on the second tick"
    );
    let stats = rig.world.resource::<StubStats>();
    assert_eq!(stats.window_frames_sent, 2);
    // ★ RE-BASED IN S10, 4 → 0: both children are static, so no row rides the per-tick frame at all.
    // This counter is now the MOVING row count, which is what the lossy lane should ever carry.
    assert_eq!(stats.window_frame_rows_sent, 0);
    assert_eq!(
        stats.window_bodies_sent, 1,
        "the own look alone — a parent draws no child (step 5)"
    );
    // (The list has a beginning, and then its names: stage S4t.)
    assert_eq!(stats.window_memberships_sent, 2);
    // …and the static roster was stated ONCE across BOTH ticks — not twice.
    assert_eq!(stats.window_static_rows_sent, 1);
    assert_eq!(stats.window_openings_ended, 1);
    assert_eq!(stats.windows_open, 2);
}

/// ★ B140: a parent STATES each bodied child's charter on the window body lane — only for a child the window holds in
/// range (SL9: never the whole roster), send-on-change.
#[test]
fn a_parent_states_its_in_range_childs_charter_and_says_it_once() {
    let mut rig = window_rig();
    let charter = |g: u32| {
        vd_core::look::charter_bag(&vd_core::look::BodyCharter {
            gravity_mm_s2: g,
            bulk_density_kgm3: 5_513,
            escape_velocity_mps: 11_185,
            insolation_q12: 3_065,
            t_eq_mk: 236_785,
            t_surface_mk: None,
            bond_albedo_q12: 1_228,
            mu_q8: None,
            scale_height_m: None,
            p_surf_pa: None,
            tau_vis_q12: None,
            tau_ir_q12: None,
            day_s: Some(259_597),
            obliquity_cos_q1024: Some(586),
            water_km3: None,
            sea_offset_mm: None,
            elastic_thickness_m: None,
            ecc_q16: 1_130,
            year_s: 34_766_100,
            flags: vd_core::look::CHARTER_FLAG_SOLID_SURFACE,
            gm_m3_s2: 398_600_441_800_000,
        })
    };
    let quiet = RealmId::Planet(43);
    rig.world
        .resource_mut::<crate::stub::window::ChildCharters>()
        .0
        .extend([(OTHER_REALM, charter(9_818)), (quiet, charter(1_620))]);
    let sent = rig.tick(opens_inside(OWN_REALM));
    let bodies = window_bodies(&sent);
    assert_eq!(
        bodies
            .iter()
            .map(|(_, _, subject, stmt)| (*subject, stmt.clone()))
            .filter(|(subject, _)| *subject != OWN_REALM)
            .collect::<Vec<_>>(),
        vec![(
            OTHER_REALM,
            BodyStmt::Charter {
                bag: charter(9_818)
            }
        )],
        "the child in range is stated; the sleeping child is not"
    );
    // Send-on-change: nothing on the next tick.
    rig.set_local_tick(2);
    assert_eq!(window_bodies(&rig.tick(vec![])), vec![]);
}

/// THE PRESENCE FLOOR's producer half (look_horizon.md slice 1, Q2 APPROVED 2026-08-17 — the
/// STATION-LAPSE gate's root cause, DECLARED RED BEFORE THE SLICE): EVERY direct child states
/// a point-of-light marker — a glowing child's carries its photometric datum plus its
/// circumscribed extent, a non-glowing child's the extent alone. Before the floor, a
/// non-glowing child (a station, a city, a ship) had NO lawful bag content at all, so the
/// moment its own picture lapsed it VANISHED instead of degrading to a correctly-sized point.
#[test]
fn a_child_in_range_states_a_point_of_light_marker_and_a_sleeping_child_states_none() {
    // ★ THE PRESENCE FLOOR IS GONE FOR A SLEEPER (owner decision 3, 2026-09-02 — R10). This test
    // used to assert one marker per direct child, glowing or not. A child out of every looker's
    // range sleeps, and nobody draws a sleeping realm: the star field shows a sleeping star, and
    // a sleeping station shows nothing until reach gives it a bright point. The child in range
    // still states its marker, datum and extent in one bag.
    let mut rig = window_rig();
    let open = GatewayToShard::WindowOpen {
        window: WindowId(1),
        scope: WindowScope::Occupants,
        static_held: None,
    };
    let sent = rig.tick(vec![wire_msg(GATEWAY, MsgClass::Control, &open)]);
    let bodies = window_bodies(&sent);
    assert_eq!(
        bodies.len(),
        1,
        "the realm's own look and nothing about its children (step 5): {bodies:?}",
    );
    // Neither the child in range nor the sleeping one 40 km out gets a marker: a child in reach
    // runs and draws itself, a child out of reach is drawn by nobody.
    assert!(
        !bodies
            .iter()
            .any(|(_, _, subject, _)| *subject == OTHER_REALM || *subject == RealmId::Planet(43)),
        "a parent states no marker: {bodies:?}"
    );
}

#[test]
fn the_keep_alive_re_assert_re_serves_the_whole_set_so_silence_means_a_dead_realm() {
    // WINDOW LANE SLICE D — the beat the gateway's roster-loss window is derived from. A
    // send-on-change lane that only ever speaks on CHANGE cannot distinguish "nothing changed"
    // from "the realm behind this statement stopped speaking", so a keep-alive `WindowOpen`
    // (which the subscriber already sends on its own derived cadence) clears the baselines and
    // re-serves the whole body set. Without this, a departed
    // system's last look would sit in the composer forever and never shrink back to a dot.
    // ★ RESTATED by F8-17b, stage S4t: the list of who is in range is not said again by that. The keep-alive says which list the gateway holds, and a
    // wrong one is put right once in a window's life (`the_keep_alive_compares_a_counter_and_does_not_re_ship_the_static_roster`).
    let mut rig = window_rig();
    let sent = rig.tick(opens_inside(OWN_REALM));
    let first_bodies = window_bodies(&sent);
    assert_eq!(
        window_memberships(&sent),
        [(GATEWAY, WindowId(2), vec![OTHER_REALM], vec![])]
    );
    assert_eq!(
        first_bodies.len(),
        1,
        "the full set on open: the own look alone (step 5)"
    );
    // A quiet tick is still quiet — the re-assert is the BEAT, not every tick.
    rig.set_local_tick(2);
    assert_eq!(window_bodies(&rig.tick(vec![])), vec![]);
    // The keep-alive: the SAME windows, the SAME scopes. Byte-for-byte the same statements come
    // back out (the realm is still stating exactly what it stated), counted as a re-assert.
    rig.set_local_tick(3);
    let sent = rig.tick(opens_inside(OWN_REALM));
    assert_eq!(window_bodies(&sent), first_bodies);
    assert_eq!(words_of_names(&sent), []);
    let stats = rig.world.resource::<StubStats>();
    assert_eq!(stats.window_reasserted, 2);
    assert_eq!(stats.windows_opened, 2, "a keep-alive is not a new window");
    assert_eq!(
        stats.window_bodies_sent, 2,
        "the one own look, served twice"
    );
    assert_eq!(
        stats.window_memberships_sent, 2,
        "a beginning and the names"
    );
    assert_eq!(stats.window_openings_ended, 1, "an opening ends once");
}

/// [`window_rig`] with the shard's own realm NAMED, so the roster can adopt a child at runtime (the
/// production boot names it; the plain rig's forest does not).
fn window_rig_owned() -> Rig {
    let mut rig = window_rig();
    let forest = vec![
        root_region(),
        own_region(),
        RealmRegion {
            aoi: aoi_band(3),
            ..region(OTHER_REALM, Some(OWN_REALM), WINDOW_CHILD_CENTER, 100.0)
        },
        region(
            RealmId::Planet(43),
            Some(OWN_REALM),
            DVec3::new(-40_000.0, 0.0, 0.0),
            100.0,
        ),
    ];
    *rig.world.resource_mut::<RealmRegions>() = RealmRegions::new(forest).with_own_realm(OWN_REALM);
    rig
}

/// A Child window on a child adopted AFTER the boot's static rows were folded has no hop row in the
/// book that tick: counted as a missing hop, said once per keep-alive beat (both arms of the beat).
#[test]
fn a_child_window_whose_hop_row_is_missing_is_counted_and_said_once_per_beat() {
    let mut rig = window_rig_owned();
    let late = RealmId::Planet(77);
    rig.world.resource_mut::<RealmRegions>().adopt_child(region(
        late,
        Some(OWN_REALM),
        DVec3::new(-30_000.0, 0.0, 0.0),
        100.0,
    ));
    let open = GatewayToShard::WindowOpen {
        window: WindowId(5),
        scope: WindowScope::Child(late),
        static_held: None,
    };
    rig.set_local_tick(10); // ON the keep-alive beat (cadence 10 at 20 Hz)
    rig.tick(vec![wire_msg(GATEWAY, MsgClass::Control, &open)]);
    rig.set_local_tick(11); // off the beat
    rig.tick(vec![]);
    // ★ 2026-09-05: a child adopted BEFORE the tick is in this tick's book (the static layer is
    // rebuilt on adoption), so its hop is never missing on the schedule's own path.
    assert_eq!(rig.world.resource::<StubStats>().window_hop_missing, 0);
    // The arm that stays reachable: a child adopted AFTER this tick's book was authored (the
    // adoption lands in the same tick's inbound, after `author_placements`) — the book has no row
    // for it, the frame is withheld and counted, said once per beat. Driven with a book that
    // lacks the child, on the beat and off it.
    let at = rig.world.resource::<ClockSample>().universe_tick;
    let anchor = rig
        .world
        .resource::<RealmRegions>()
        .author_book(OWN_REALM, 20.0, at)
        .anchor();
    let empty = vd_core::placement::PlacementBook::layered(
        anchor,
        at,
        std::sync::Arc::new(Vec::new()),
        Vec::new(),
    );
    let mut stats = StubStats::default();
    let mut outbox = crate::runtime::OutboundBox::default();
    for local in [10u64, 11] {
        rig.set_local_tick(local);
        let config = rig.world.resource::<StubConfig>();
        let clock = rig.world.resource::<ClockSample>();
        let regions = rig.world.resource::<RealmRegions>();
        let windows = rig.world.resource::<OpenWindows>();
        crate::stub::window::emit_window_frames(
            config,
            clock,
            Fence(1),
            regions,
            &empty,
            &[],
            windows,
            &mut stats,
            &mut outbox,
        );
    }
    assert_eq!(stats.window_hop_missing, 2, "counted every tick");
}

/// ★ EACH PART NAMES ITS PLACE IN ITS TICK (minor 35, owner-approved 2026-09-27 under SL6, after the
/// far planets that blink): a frame over the datagram budget goes out in parts numbered from 0, each
/// with the tick's part count and the tick's one stamp, each within the budget; together the
/// parts carry every row once, in the author's order. A tick with no rows still sends part 0 of 1.
///
/// ★ RESTATED by F8-17b, rule (n): the rows go to the window for everybody alone, with no hop; the window of the lookers in a child hears in one part of its
/// own where that child is, and no row. Before, each window heard all rows, and each part carried the hop.
///
/// Example: forty planets under a 600-byte budget go out in several parts; the gateway can see that
/// the tick is whole only when it holds every number below the count.
#[test]
fn a_frame_over_the_budget_goes_out_in_numbered_parts_and_the_hop_in_one_of_its_own() {
    let mut rig = window_rig();
    rig.tick(vec![
        opens(GATEWAY, 1, WindowScope::Occupants),
        opens(GATEWAY, 2, WindowScope::Child(OTHER_REALM)),
    ]);
    const BUDGET: usize = 600;
    rig.world
        .resource_mut::<StubConfig>()
        .snapshot_datagram_budget = BUDGET;
    let at = rig.world.resource::<ClockSample>().universe_tick;
    let rows: Vec<RealmSnap> = (0u64..40)
        .map(|i| RealmSnap {
            realm: RealmId::Planet(1000 + i),
            frame: FrameRef::PlanetCentered {
                planet_seed: 1000 + i,
            },
            pose: StampedPose::at_rest(frame_of(OWN_REALM), DVec3::new(i as f64, 0.0, 0.0), at),
        })
        .collect();
    let book = rig
        .world
        .resource::<RealmRegions>()
        .author_book(OWN_REALM, 20.0, at);
    let emit = |rig: &Rig, rows: &[RealmSnap]| {
        let mut stats = StubStats::default();
        let mut outbox = crate::runtime::OutboundBox::default();
        crate::stub::window::emit_window_frames(
            rig.world.resource::<StubConfig>(),
            rig.world.resource::<ClockSample>(),
            Fence(1),
            rig.world.resource::<RealmRegions>(),
            &book,
            &[((GATEWAY, WindowId(1)), rows.to_vec())],
            rig.world.resource::<OpenWindows>(),
            &mut stats,
            &mut outbox,
        );
        (stats, outbox)
    };
    // What one emission says: every frame as it is read, and where each stands in its tick.
    let said = |outbox: &crate::runtime::OutboundBox| {
        let sent = outbox.0.iter().map(|(to, class, bytes, _)| {
            assert_eq!(*class, MsgClass::RealmSnapshot);
            assert!(
                bytes.len() <= BUDGET,
                "a part of {} bytes over the budget",
                bytes.len()
            );
            (*to, *class, bytes.to_vec())
        });
        let sent: Vec<(NodeId, MsgClass, Vec<u8>)> = sent.collect();
        let places = sent.iter().map(|(_, _, bytes)| {
            window_frame_place(bytes).expect("the emitter sends window frame parts only")
        });
        let places: Vec<_> = places.collect();
        let of_whom = window_frames(&sent).into_iter();
        let of_whom = of_whom.map(|(_, window, _, hop, _)| (window, hop.map(|h| h.child)));
        (places, of_whom.collect::<Vec<_>>())
    };
    let (stats, outbox) = emit(&rig, &rows);
    let (mut parts, of_whom) = said(&outbox);
    // The last one is the hop's: one part, and no row in it.
    let everybodys = (WindowId(1), None);
    let the_hops = (WindowId(2), Some(OTHER_REALM));
    assert_eq!(of_whom.last(), Some(&the_hops));
    assert_eq!(parts.pop(), Some((at, 0, 1, Vec::new())));
    assert_eq!(of_whom[..parts.len()], vec![everybodys; parts.len()]);
    assert!(parts.len() > 1, "forty planets do not fit one part");
    let count = u32::try_from(parts.len()).expect("a handful of parts");
    let mut carried = Vec::new();
    for (k, (stamp, part, of, part_rows)) in (0u32..).zip(parts.iter()) {
        assert_eq!((*stamp, *part, *of), (at, k, count));
        carried.extend(part_rows.iter().map(|r| r.realm));
    }
    assert_eq!(carried, rows.iter().map(|r| r.realm).collect::<Vec<_>>());
    assert_eq!(stats.window_frames_sent, u64::from(count) + 1);
    assert_eq!(stats.window_frame_rows_sent, 40);
    // A tick with no rows: one part to each window, number 0 of 1.
    let (_, outbox) = emit(&rig, &[]);
    let one = (at, 0, 1, Vec::new());
    assert_eq!(
        said(&outbox),
        (vec![one.clone(), one], vec![everybodys, the_hops])
    );
    // Any other message is not a part.
    assert_eq!(
        window_frame_place(
            &postcard::to_allocvec(&ShardToGateway::SessionDetached { session: SESSION })
                .expect("encode")
        ),
        None
    );
}

/// A gateway can hear of a realm that is no child here (its player's ship left, and the window round it stays for some ticks) and of a child that has no look:
/// no statement is made about either of them, the child has its row and the stranger none, and the emitter never panics on either. (RESTATED by F8-17b, rule
/// (n): whom a gateway hears of is what its windows name.)
#[test]
fn a_realm_that_is_no_child_here_and_a_look_less_child_get_no_statement() {
    let mut rig = window_rig_owned();
    let blind = RealmId::Planet(78);
    rig.world
        .resource_mut::<RealmRegions>()
        .adopt_child(RealmRegion {
            look: None,
            ..region(
                blind,
                Some(OWN_REALM),
                DVec3::new(-35_000.0, 0.0, 0.0),
                100.0,
            )
        });
    let stranger = RealmId::Planet(99); // never on this roster
    let sent = rig.tick(vec![
        opens(GATEWAY, 1, WindowScope::Occupants),
        opens(GATEWAY, 6, WindowScope::Child(stranger)),
        opens(GATEWAY, 7, WindowScope::Child(blind)),
    ]);
    let about: Vec<RealmId> = window_bodies(&sent).into_iter().map(|b| b.2).collect();
    assert_eq!(about, [OWN_REALM], "the realm's own look alone");
    let still = window_static_rows(&sent);
    let names = |rows: &[RealmSnap]| rows.iter().map(|row| row.realm).collect::<Vec<_>>();
    let still: Vec<_> = still.iter().map(|(_, w, rows)| (*w, names(rows))).collect();
    assert_eq!(
        still[0],
        (WindowId(1), vec![blind]),
        "the child has its row, the stranger none"
    );
}

#[test]
fn a_child_window_ships_the_hop_row_pre_inverted_at_the_author() {
    // §2.2 R1: the hop row is the author's own frame expressed in the child's frame, the ONE
    // inversion made at the author. Identity orientation + zero spin (every placement of THE
    // world today) ⇒ the inversion is exactly the negated placement — asserted EXACTLY.
    let mut rig = window_rig();
    let sent = rig.tick(vec![
        opens(GATEWAY, 1, WindowScope::Occupants),
        opens(GATEWAY, 2, WindowScope::Child(OTHER_REALM)),
    ]);
    let frames = window_frames(&sent);
    assert_eq!(
        frames.iter().map(|f| f.1).collect::<Vec<_>>(),
        [WindowId(1), WindowId(2)]
    );
    assert_eq!(frames[0].3, None, "no hop for everybody");
    let (_, _, _, hop, rows) = &frames[1];
    assert!(rows.is_empty(), "the lookers' own window carries no row");
    // ★ RE-BASED IN S10, and by F8-17b's rule (n): the roster rides the reliable lane, once, on the window for everybody.
    let (statics, ends) = still_and_ends(&sent, &[WindowId(1)]);
    assert_eq!(statics.len(), 1);
    assert_eq!(ends, [(GATEWAY, WindowId(2))]);
    // The roster is the children in range plus the hop child (owner decision 3, R10): the armed
    // child is both, the quiet child is neither, so one row rides.
    assert_eq!(
        statics[0].2.iter().map(|r| r.realm).collect::<Vec<_>>(),
        vec![OTHER_REALM],
        "the children in range, plus the hop child"
    );
    let hop = hop.as_ref().expect("a Child window carries the hop row");
    assert_eq!(hop.child, OTHER_REALM);
    // The inverted row is NORMALIZED (transfer_frame's output invariant since the cell
    // activation): the negated placement's value rides the integer anchor.
    // THE AUTHORED PLACEMENT, not an inversion (owner ruling 2026-09-02 R1): where the child sits
    // in THIS realm's frame, at this realm's step — the roster row, stated beside the level.
    assert_eq!(fm(hop.placement.anchor()), WINDOW_CHILD_CENTER);
    assert_eq!(hop.placement.origin, DVec3::ZERO, "sub-cell residual only");
    assert_eq!(hop.placement.velocity, DVec3::ZERO);
    assert_eq!(hop.placement.orientation, DQuat::IDENTITY);
    assert_eq!(hop.placement.angular_velocity, DVec3::ZERO);
}

#[test]
fn the_hop_carries_the_movers_velocity_and_spin_as_authored() {
    // A MOVING, SPINNING child (identity orientation, cell zero — invertible today): the hop
    // row's velocity is the frame core's own answer (the parent origin as seen from the
    // rotating child: q⁻¹(ω×o − v)) and the angular term is the child's spin reversed and
    // re-axed (−(q⁻¹·ω)) — exact numbers, no epsilon.
    let mut rig = Rig::new();
    rig.grant_realm();
    let mover = RealmId::Planet(45);
    let spin = RealmRegion {
        aoi: aoi_band(0),
        ..region(mover, Some(OWN_REALM), DVec3::ZERO, 100.0)
    };
    let placed = FramePlacement {
        origin_cell: vd_core::glam::I64Vec3::ZERO,
        origin: DVec3::new(7.0, 0.0, 0.0),
        velocity: DVec3::new(0.0, 1.0, 0.0),
        orientation: DQuat::IDENTITY,
        angular_velocity: DVec3::new(0.0, 0.0, 0.5),
    };
    let motions: BTreeMap<RealmId, MotionFn> =
        [(mover, MotionFn(std::sync::Arc::new(move |_| placed)))]
            .into_iter()
            .collect();
    *rig.world.resource_mut::<RealmRegions>() =
        RealmRegions::new(vec![root_region(), own_region(), spin]).with_moving_children(motions);
    insert_owned_dot(&mut rig, SESSION, player(7), DVec3::new(500.0, 0.0, 0.0));
    let open = GatewayToShard::WindowOpen {
        window: WindowId(3),
        scope: WindowScope::Child(mover),
        static_held: None,
    };
    let sent = rig.tick(vec![wire_msg(GATEWAY, MsgClass::Control, &open)]);
    let frames = window_frames(&sent);
    assert_eq!(frames.len(), 1);
    let hop = frames[0].3.as_ref().expect("hop row");
    // Verbatim from the book this realm authored: no inversion, no Coriolis fold, no sign flip.
    assert_eq!(fm(hop.placement.anchor()), DVec3::new(7.0, 0.0, 0.0));
    assert_eq!(hop.placement.velocity, DVec3::new(0.0, 1.0, 0.0));
    assert_eq!(hop.placement.angular_velocity, DVec3::new(0.0, 0.0, 0.5));
}

#[test]
fn assert_window_emission_feature_anywhere() {
    // HR4 G-IDENTICAL: the IDENTICAL window-emission feature — one frame per tick for everybody and
    // one with the hop for the lookers in the child, the look, the SL7 verdicts, the ends of the openings — on a
    // SYSTEM shard (child = Planet) AND a PLANET shard (child = Area), under their REAL
    // capability profiles. The emitter is kind-BLIND, so the two runs differ ONLY in the
    // realm ids they name: every VALUE (poses, hop numbers, bags, stamps) is byte-equal.
    let a = drive_window_emit(
        NodeKind::Shard(crate::capability::profiles::system().expect("system profile")),
        OWN_REALM,
        FrameRef::SystemSpace { system_seed: 7 },
        RealmRegion {
            aoi: aoi_band(3),
            ..region_framed(
                OTHER_REALM,
                Some(OWN_REALM),
                WINDOW_CHILD_CENTER,
                100.0,
                FrameRef::PlanetCentered { planet_seed: 42 },
            )
        },
    );
    let b = drive_window_emit(
        NodeKind::Shard(crate::capability::profiles::planet().expect("planet profile")),
        RealmId::Planet(42),
        FrameRef::PlanetCentered { planet_seed: 42 },
        RealmRegion {
            aoi: aoi_band(3),
            ..region_framed(
                RealmId::Area(99),
                Some(RealmId::Planet(42)),
                WINDOW_CHILD_CENTER,
                100.0,
                FrameRef::AreaLocal {
                    planet_seed: 42,
                    area_seed: 99,
                },
            )
        },
    );
    let (a_frames, a_bodies, a_members, a_static) = a;
    let (b_frames, b_bodies, b_members, b_static) = b;
    // Window 1 is for everybody, window 2 for the lookers in the child, window 3 for the players who stand here (who get no frame of their own).
    assert_eq!(
        a_frames.len(),
        2,
        "everybody's frame and the hop (System run)"
    );
    assert_eq!(
        b_frames.len(),
        2,
        "everybody's frame and the hop (Planet run)"
    );
    // ★ THE ROW COMPARISON, MOVED TO THE STATIC LANE (S10) so this gate keeps its teeth. One roster
    // for everybody on each run with its end, and an end on each of the two lookers' windows; the VALUES must be identical
    // across the two shard kinds and only the realm NAMES may differ — which is the whole of what G-IDENTICAL asserts.
    let windows = |statics: &[(NodeId, WindowId, Vec<RealmSnap>)]| {
        statics
            .iter()
            .map(|s| (s.1.0, s.2.len()))
            .collect::<Vec<_>>()
    };
    let expected = [(1, 1), (1, 0), (2, 0), (3, 0)];
    assert_eq!(windows(&a_static), expected, "System run");
    assert_eq!(windows(&b_static), expected, "Planet run");
    let (arows, brows) = (&a_static[0].2, &b_static[0].2);
    assert_eq!(arows[0].pose.pos, brows[0].pose.pos);
    assert_eq!(arows[0].pose.vel, brows[0].pose.vel);
    assert_eq!(arows[0].realm, OTHER_REALM);
    assert_eq!(brows[0].realm, RealmId::Area(99));
    for ((_, aw, aat, ahop, arows), (_, bw, bat, bhop, brows)) in
        a_frames.iter().zip(b_frames.iter())
    {
        assert_eq!(aw, bw, "same window order");
        assert_eq!(aat, bat, "same universe stamp");
        // ★ RE-BASED IN S10. The child in both runs is STATIC, so its row rides the reliable static
        // roster and NOT the per-tick frame — the frame carries movers, and there are none here.
        // Comparing two empty lists would make this gate vacuous, so the comparison MOVES to where the
        // rows actually are (below); what stays here is that the frame agrees across kinds on being
        // empty, which is itself the kind-blindness this gate is about.
        assert!(arows.is_empty());
        assert!(brows.is_empty());
        // Option equality on the INV alone (HR5: plain equality, no match with an
        // uncoverable divergence arm): both absent on the Occupants frame, both the SAME
        // pre-inverted numbers on the Child frame — the shape and the values in one compare.
        assert_eq!(
            ahop.as_ref().map(|h| h.placement),
            bhop.as_ref().map(|h| h.placement),
            "the hop placement is shape- and value-identical across kinds"
        );
        if let Some(h) = ahop {
            assert_eq!(h.child, OTHER_REALM);
        }
        if let Some(h) = bhop {
            assert_eq!(h.child, RealmId::Area(99));
        }
    }
    // The bodies, as WHOLE expected sets (HR5: plain equality, never matches!): the look BAG is
    // the same byte string in both runs — the same boot extent through the one codec — and only
    // the subject id differs per run. No marker: a parent draws no child (step 5, 2026-09-04).
    let look = vd_core::look::look_bag(&Boundary::Shell { r: 100_000.0 });
    let expected = |own: RealmId| {
        vec![(
            GATEWAY,
            WindowId(1),
            own,
            BodyStmt::SelfLook { bag: look.clone() },
        )]
    };
    assert_eq!(a_bodies, expected(OWN_REALM));
    assert_eq!(b_bodies, expected(RealmId::Planet(42)));
    // The verdicts, ONE PER WINDOW OF LOOKERS — and the one of the child's window is what the 2026-09-01 ruling changed. This
    // used to assert exactly ONE message per run, because the `Child` window's proxy verdict was gated
    // on a live occupancy bit and no bit is planted here. An OPEN WINDOW is now itself the demand
    // (V1/V5): the gateway does not open a `Child(c)` window unless somebody is looking from inside c,
    // so the fold builds c's stand-in observer from the window and answers by geometry.
    let expected =
        |child: RealmId| [2, 3].map(|window| (GATEWAY, WindowId(window), vec![child], vec![]));
    assert_eq!(a_members, expected(OTHER_REALM));
    assert_eq!(b_members, expected(RealmId::Area(99)));
}

#[test]
fn a_dead_gateways_windows_die_by_the_derived_ttl_with_zero_leaked_emissions() {
    // THE SLICE-A CHAOS GATE (window_lane.md §4 Slice A "TTL-expiry chaos"), in-proc form of
    // the process-tier gateway kill (`rlm_demand_login`'s `kill_and_reap`): a gateway opens
    // windows, then DIES — its keep-alives stop. The shard's windows must expire on the
    // DERIVED TTL (owner law 3(a)) and not one emission may leak past expiry.
    let mut rig = window_rig();
    let sent = rig.tick(vec![
        wire_msg(
            GATEWAY,
            MsgClass::Control,
            &GatewayToShard::WindowOpen {
                window: WindowId(1),
                scope: WindowScope::Occupants,
                static_held: None,
            },
        ),
        wire_msg(
            GATEWAY,
            MsgClass::Control,
            &GatewayToShard::WindowOpen {
                window: WindowId(2),
                scope: WindowScope::Child(OTHER_REALM),
                static_held: None,
            },
        ),
    ]);
    assert_eq!(window_frames(&sent).len(), 2, "both windows serve");
    // (★ RESTATED by F8-16b: one window of time more, so that a gateway that only hung finds its windows open.)
    let ttl = window_life_ticks(&config());
    let beats = RETAIN_TTL_CADENCE_BEATS * aoi_recheck_cadence(&config()) + 1;
    assert_eq!(
        ttl,
        u64::from(placement_window_ticks(&config())) + beats,
        "the TTL is one window of time and the derived 2-beats+1, never a literal"
    );
    // The LAST tick inside the window: a whole TTL of silence is still served (one lost
    // keep-alive never blinks a live subscriber).
    rig.set_local_tick(1 + ttl);
    let sent = rig.tick(vec![]);
    assert_eq!(window_frames(&sent).len(), 2, "alive at the TTL edge");
    assert_eq!(rig.world.resource::<StubStats>().windows_open, 2);
    // One past: BOTH windows die BEFORE anything ships — zero leaked emissions after expiry.
    rig.set_local_tick(2 + ttl);
    let sent = rig.tick(vec![]);
    assert_eq!(window_frames(&sent), vec![], "no frame leaks past the TTL");
    assert_eq!(window_bodies(&sent), vec![], "no body leaks past the TTL");
    assert_eq!(
        window_memberships(&sent),
        vec![],
        "no verdict leaks past the TTL"
    );
    assert_eq!(rig.world.resource::<OpenWindows>().len(), 0);
    let stats = rig.world.resource::<StubStats>();
    assert_eq!(stats.window_ttl_expired, 2, "each expiry counted");
    assert_eq!(stats.windows_open, 0, "the gauge reads the empty registry");
    // And a keep-alive RESETS the clock: a re-opened window re-asserted at the edge survives
    // the next whole TTL from THAT refresh.
    let open = GatewayToShard::WindowOpen {
        window: WindowId(9),
        scope: WindowScope::Occupants,
        static_held: None,
    };
    rig.set_local_tick(100);
    let _ = rig.tick(vec![wire_msg(GATEWAY, MsgClass::Control, &open)]);
    rig.set_local_tick(100 + ttl);
    let _ = rig.tick(vec![wire_msg(GATEWAY, MsgClass::Control, &open)]); // the re-assert
    rig.set_local_tick(100 + ttl + ttl);
    let sent = rig.tick(vec![]);
    assert_eq!(
        window_frames(&sent).len(),
        1,
        "the refreshed window outlives the original TTL horizon"
    );
}

#[test]
fn inv_body_at_origin_and_the_rotated_hop_inertness_are_pinned_on_the_world() {
    // TWO NAMED PINS ON THE WORLD (window_lane.md §2.12; SL5 — the one seed universe, at the
    // shipped posture the boot fences enforce):
    // 1. INV-BODY-AT-ORIGIN — a realm's own body sits at its own frame origin, so the origin
    //    of ITS frame, re-expressed through its parent's authored book, IS the parent's
    //    placement row, exactly.
    // 2. THE HOP IS THE AUTHORED PLACEMENT (owner ruling 2026-09-02 R1) — for every child of
    //    THE world, across every change of unit, the hop row states exactly the row the parent
    //    authored. It used to be an inversion with a measured reach limit; see (2) below.
    let cfg = vd_physics::worldgen::UniverseConfig::world(
        vd_physics::worldgen::VISUAL_OCCUPANT_V_MAX_MPS,
        vd_physics::worldgen::AOI_TICK_DT_S,
    );
    let forest = vd_physics::worldgen::realm_regions_for_config(0, &cfg);
    // One row per parent-child edge, taken while the forest is still in hand (it is moved into the
    // region table below). This is the non-vacuity count the pinned sum used to spell out.
    let edges = forest.iter().filter(|r| r.parent.is_some()).count();
    // The galaxy's own direct children — how many system rows the two-instant walk visits.
    let systems_in_scope = forest
        .iter()
        .filter(|r| {
            matches!(r.realm, RealmId::System(_)) && r.parent == Some(vd_core::worldgen::GALAXY)
        })
        .count();
    let anchors: BTreeSet<RealmId> = forest.iter().filter_map(|r| r.parent).collect();
    // ★ ONE BUILD, NOT ONE PER PARENT (2026-08-29). This walked every distinct parent in the
    // forest and asked for that parent's movers — and each ask rebuilt the WHOLE galaxy. On THE
    // world that is 233 221 rebuilds of 3 500 479 bodies. The pins below are unchanged; only the
    // way the same movers are gathered is.
    let movers: BTreeMap<RealmId, vd_physics::motion::Motion> =
        vd_physics::worldgen::all_movers_for_config(0, &cfg);
    let regions =
        RealmRegions::new(forest).with_moving_children(vd_physics::motion::motion_fns(movers));
    let tick_hz = 1.0 / vd_physics::worldgen::AOI_TICK_DT_S;
    let mut rows_pinned = 0usize;
    let mut moved_since_epoch = 0usize;
    let mut cross_rung_hops = 0usize;
    for &t in &[UniverseTick(0), UniverseTick(50_000)] {
        for &anchor in &anchors {
            let own = regions.own_frame(anchor);
            let book = regions.author_book(anchor, tick_hz, t);
            for (region, pose) in regions.child_rows(anchor, &book) {
                rows_pinned += 1;
                // (1a) The child's own body — the ORIGIN of its own frame — maps through the
                // parent's book onto EXACTLY the authored placement row.
                let body = transfer_frame(
                    &StampedPose::at_rest(region.frame, DVec3::ZERO, t),
                    own,
                    &book,
                )
                .expect("every direct child of THE world resolves through its parent's book");
                assert_eq!(
                    body.pos, pose.pos,
                    "{anchor} -> {}: body at origin",
                    region.realm
                );
                assert_eq!(body.vel, pose.vel);
                // (2) THE HOP IS THE AUTHORED PLACEMENT (owner ruling 2026-09-02 R1), and it
                // exists for EVERY child of THE world — including the ones the old inversion could
                // not count.
                //
                // ★ THIS PIN USED TO MEASURE A LIMIT. The hop was the PARENT's body stated in the
                // CHILD's frame, so it had to count the parent's origin in the child's unit: a star
                // system counts in millimetres, its galaxy's centre sits light years away, and a
                // millimetre lattice reaches a quarter of one. Every ring system's hop was refused
                // by reach, and the pin asserted the refusal by name. That refusal is why no chain
                // ever reached the galaxy and why the sky had to be re-anchored on the observer's
                // own star system. The hop is now the CHILD's placement in the PARENT's frame, at
                // the parent's step — a number a parent always holds, because it contains its
                // child — so there is nothing left to refuse and the pin flips to the opposite
                // claim: every hop in THE world is stated, and it IS the authored row, exactly.
                let placement = hop_placement(region.frame, &book)
                    .expect("a rostered child always has a row in the book its parent authored");
                assert_eq!(
                    LatticePos::at(placement.origin_cell, placement.origin),
                    pose.pos,
                    "{anchor} -> {}: the hop IS the authored placement",
                    region.realm
                );
                assert_eq!(placement.velocity, pose.vel);
                if own.tier() != region.frame.tier() {
                    cross_rung_hops += 1;
                }
                // ★ THE SIXTEENTH SITE, AND THE MOST INSTRUCTIVE (slice S9). Both sides of this
                // comparison were read at the CHILD's step, when both quantities are stated in the
                // ANCHOR's: the authored pose comes out of the anchor's own book, and the centre is
                // a position in the anchor's frame. Two wrongs of the same size cancel, so the
                // comparison gave the right answer for the wrong reason and nothing ever failed.
                //
                // Both now read `own`, the anchor's frame, which is the one unit they share.
                if t == UniverseTick(50_000)
                    && pose
                        .pos
                        .delta_m(vd_core::pose::LatticePos::ORIGIN, own.tier())
                        != region
                            .center
                            .in_parents_frame()
                            .delta_m(vd_core::pose::LatticePos::ORIGIN, own.tier())
                {
                    moved_since_epoch += 1;
                }
            }
        }
    }
    // NON-VACUITY, pinned: THE world's parent-authored rows — the galaxy under the universe,
    // three systems under the galaxy, five planets under each system — at BOTH instants.
    // ★ RE-PINNED IN S12 (2026-08-28), MOONS 6 → 4. The placement became a SHAPE and takes SIX
    // seed draws where the shell took two, so every draw after them shifted by four. Two planets
    // drew a lighter mass, and a lighter planet holds no moon, so two moons left THE world. The
    // other four terms are untouched: 1 galaxy + 3 systems + 27 planets + 3 stars.
    // DERIVED from the forest: one row per parent-child edge, at each of the two instants.
    // The old spelling wrote the edges out as a sum of censuses — 1 galaxy + 3 systems +
    // 27 planets + 3 stars + 4 moons — and every term of it is a retired number.
    assert_eq!(
        rows_pinned,
        2 * edges,
        "THE world's full child-row set (galaxy + systems + planets + the T2 stars + the \
         T3 census moons)"
    );
    // ...and the movers actually MOVED between the two instants (the pin measured a live
    // world, not a static fixture): every planet is off its zeroed region center at t=50000.
    // DERIVED: every ORBITAL child of the world authors a live placement, so the count is the
    // number of movers the world holds. The literal was "27 planets + 4 census moons" — a sum of
    // censuses from a galaxy that held three star systems.
    let movers = vd_physics::worldgen::all_movers_for_config(0, &cfg).len();
    assert_eq!(
        moved_since_epoch, movers,
        "every orbital child of THE world authors a live placement"
    );
    // ★ AND THE CROSS-RUNG HOPS ARE NOT VACUOUS — they are ALL of them. Every star system under the
    // galaxy and the galaxy under the universe changes unit at its hop, at both instants; each one
    // used to be a refusal (except the home system at the galactic origin, whose zero has a count in
    // every unit), and each one is now a stated placement. Pinned as an EQUALITY, so the day a
    // cross-rung hop is withheld again this count drops and the pin says so.
    assert_eq!(
        cross_rung_hops,
        2 * (systems_in_scope + 1),
        "every cross-rung hop in THE world — each star system under the galaxy, and the galaxy \
         under the universe — is stated at both instants"
    );
}

#[test]
fn the_live_siblings_interior_is_one_level_out_and_never_deeper_q1() {
    // THE Q1 FENCE PIN (owner ruling 2026-08-16, window_lane.md §5 RULINGS + §2.12): one
    // level into ANY live realm you are next to — generic, never a planet-specific case —
    // and NEVER deeper. Structurally: a parent's window statements name AT MOST its direct
    // children (its held interior outlines for a live child do NOT enter the window lane —
    // the parent's per-child message stays a placement and nothing else, SL3); the ONE level
    // of interior comes from the live realm's OWN window lane. Chained, an observer's
    // windows reach exactly two levels — inside the two-level visibility guarantee the boot
    // fence (`guard_visibility_climb_bounded`, look_horizon slice 2 — the MEASURED climb
    // against the look carrier's arity) proves on THE world.
    let near = DVec3::new(500.0, 0.0, 0.0);
    let mut rig = parent_with_two_planet_children(near);
    inject_bit(&mut rig, RealmId::Planet(42));
    // (Since Slice C2 there is no store a parent could hold a child's interior in AT ALL —
    // the up-shape lane and its holding died together, so the leak this pin guards against is
    // now unrepresentable as well as untaken. HALF 1 below still measures it.)
    insert_owned_dot(&mut rig, SESSION, player(7), DVec3::new(500.0, 0.0, 0.0));
    let sent = rig.tick(vec![
        wire_msg(
            GATEWAY,
            MsgClass::Control,
            &GatewayToShard::WindowOpen {
                window: WindowId(1),
                scope: WindowScope::Occupants,
                static_held: None,
            },
        ),
        wire_msg(
            GATEWAY,
            MsgClass::Control,
            &GatewayToShard::WindowOpen {
                window: WindowId(2),
                scope: WindowScope::Child(RealmId::Planet(42)),
                static_held: None,
            },
        ),
    ]);
    // HALF 1 — the PARENT's lane: every realm the window statements name is a DIRECT child
    // (or the parent itself, as a body subject). The held grandchild outline is NOWHERE.
    let direct: BTreeSet<RealmId> = [RealmId::Planet(42), RealmId::Planet(43)]
        .into_iter()
        .collect();
    let frames = window_frames(&sent);
    assert_eq!(frames.len(), 2, "both windows serve (non-vacuous)");
    // ★ RE-BASED IN S10, and by F8-17b's rule (n): the roster rides the reliable lane, once for everybody. The
    // non-vacuity this guarded is preserved — it just reads the lane the rows actually travel on.
    let (statics, ends) = still_and_ends(&sent, &[WindowId(1)]);
    assert_eq!(statics.len(), 1, "a roster for everybody (non-vacuous)");
    assert_eq!(ends, [(GATEWAY, WindowId(2))]);
    for (_, _, rows) in &statics {
        assert!(
            !rows.is_empty(),
            "the roster rides every window (non-vacuous)"
        );
        for row in rows {
            assert!(
                direct.contains(&row.realm),
                "a window frame row names a non-direct-child: {}",
                row.realm
            );
        }
    }
    for (_, _, subject, _) in &window_bodies(&sent) {
        // Bitwise `|` (both operands pure, HR5 — a short-circuit RHS is an uncoverable region).
        assert!(
            (*subject == OWN_REALM) | direct.contains(subject),
            "a body subject beyond one level: {subject}"
        );
    }
    for (_, _, added, removed) in &window_memberships(&sent) {
        for id in added.iter().chain(removed.iter()) {
            assert!(direct.contains(id), "a verdict id beyond one level: {id}");
        }
    }
    // HALF 2 — the LIVE realm's OWN lane states the one level of interior (Q1 = YES), on a
    // DIFFERENT realm kind (a Planet shard with an Area child — the G-IDENTICAL discipline):
    // its window frame names ITS direct children and nothing deeper exists to leak.
    let planet = RealmId::Planet(42);
    let cfg = StubConfig {
        realm: planet,
        held_realms: StubConfig::single_realm(planet),
        frame: frame_of(planet),
        own_coord: StubConfig::root_coord(planet),
        ..config()
    };
    let mut inner = Rig::with_config(cfg);
    grant_realm_for(&mut inner, planet);
    plant_aoi(
        &mut inner,
        vec![
            region_framed(planet, None, DVec3::ZERO, 100_000.0, frame_of(planet)),
            region_framed(
                RealmId::Area(99),
                Some(planet),
                DVec3::new(1.0, 2.0, 3.0),
                5.0,
                FrameRef::AreaLocal {
                    planet_seed: 42,
                    area_seed: 99,
                },
            ),
        ],
    );
    insert_owned_dot_framed(
        &mut inner,
        TRIG_SESSION,
        player(8),
        frame_of(planet),
        DVec3::new(50.0, 0.0, 0.0),
    );
    let sent = inner.tick(vec![wire_msg(
        GATEWAY,
        MsgClass::Control,
        &GatewayToShard::WindowOpen {
            window: WindowId(1),
            scope: WindowScope::Occupants,
            static_held: None,
        },
    )]);
    let frames = window_frames(&sent);
    assert_eq!(frames.len(), 1);
    // ★ RE-BASED IN S10: the area is STATIC, so the realm states it on the reliable roster rather than
    // on the per-tick frame. The Q1 fence this asserts — ONE level in, stated by that realm itself — is
    // unchanged; only which lane carries the statement moved.
    assert!(frames[0].4.is_empty(), "no mover at this level");
    let statics = still_and_ends(&sent, &[WindowId(1)]).0;
    assert_eq!(statics.len(), 1);
    assert_eq!(
        statics[0].2.iter().map(|r| r.realm).collect::<Vec<_>>(),
        vec![RealmId::Area(99)],
        "one level INTO the live realm — stated by that realm itself"
    );
}

#[test]
fn a_child_window_serves_a_ship_and_still_guards_a_stranger_and_a_rotated_hop() {
    // ★ THE SHIP IS NO LONGER A GUARD (2026-09-01) — it is now one of the SERVED windows, and that is
    // the point of the change. This test guarded THREE things; a ship was one of them, withheld
    // because it had no lineage coordinate to serve a window by. It has one, so its window is served
    // like any other child's. Without that a pilot could never see their own hull.
    //
    // The other two guards are untouched and still fire, for reasons of their own:
    // a stranger realm (`window_child_unrostered`), and a ROTATED placement BEYOND
    // THE EXACT ROTATION REACH (the frame core's own restated refusal — real-scale addendum
    // §A4.6: an in-reach rotated hop now FOLDS exactly, so the guard fires only past
    // 2⁴² m ≈ 29.4 AU — `window_hop_refused`, R2's P10 trigger). The Occupants window beside
    // them keeps serving: one bad hop never mutes the lane.
    let ship_realm = RealmId::Ship(EntityId::pack(EntityKind::Ship, 1, 7, 3));
    let rotated = RealmId::Planet(44);
    let mut rig = Rig::new();
    rig.grant_realm();
    let placed = FramePlacement {
        // 2⁵³ cells = 2× the FINE rotation reach: the one rotated shape the restated law
        // still refuses.
        origin_cell: vd_core::glam::I64Vec3::new(1_i64 << 53, 0, 0),
        origin: DVec3::new(5.0, 0.0, 0.0),
        velocity: DVec3::ZERO,
        orientation: DQuat::from_rotation_z(0.3),
        angular_velocity: DVec3::ZERO,
    };
    let motions: BTreeMap<RealmId, MotionFn> =
        [(rotated, MotionFn(std::sync::Arc::new(move |_| placed)))]
            .into_iter()
            .collect();
    *rig.world.resource_mut::<RealmRegions>() = RealmRegions::new(vec![
        root_region(),
        own_region(),
        region(rotated, Some(OWN_REALM), DVec3::ZERO, 100.0),
        region(
            ship_realm,
            Some(OWN_REALM),
            DVec3::new(50_000.0, 0.0, 0.0),
            10.0,
        ),
    ])
    .with_moving_children(motions);
    insert_owned_dot(&mut rig, SESSION, player(7), DVec3::new(5_000.0, 0.0, 0.0));
    let opens: Vec<Inbound> = [
        (WindowId(1), WindowScope::Occupants),
        (WindowId(2), WindowScope::Child(RealmId::Planet(555))), // rostered NOWHERE
        (WindowId(3), WindowScope::Child(ship_realm)),           // SERVED since 2026-09-01
        (WindowId(4), WindowScope::Child(rotated)),              // SERVED: nothing is inverted
    ]
    .into_iter()
    .map(|(window, scope)| {
        wire_msg(
            GATEWAY,
            MsgClass::Control,
            &GatewayToShard::WindowOpen {
                window,
                scope,
                static_held: None,
            },
        )
    })
    .collect();
    let sent = rig.tick(opens);
    let frames = window_frames(&sent);
    // ★ THE ROTATED CROSS-CELL CHILD IS SERVED TOO (owner ruling 2026-09-02 R1). Its window used
    // to be withheld because the hop was INVERTED into the child's frame, and a rotated inversion
    // across integer cells is a refusal in the frame core. The hop is the authored placement now —
    // a row read off the book, never folded — so there is nothing left to refuse. The ONE guard
    // that remains is the unrostered stranger.
    assert_eq!(
        frames.iter().map(|f| f.1).collect::<Vec<_>>(),
        vec![WindowId(1), WindowId(3), WindowId(4)],
        "every rostered child is served; only the stranger is withheld"
    );
    let stats = rig.world.resource::<StubStats>();
    assert_eq!(stats.window_child_unrostered, 1);
    assert_eq!(
        stats.windows_open, 4,
        "guarded windows stay open — only the stranger's frame is withheld"
    );
    // The hop is the book's own row — the rotated child's placement VERBATIM, spin and all — and
    // the unknown-frame arm the emitter can never reach (the roster resolves first) is `None`.
    let book = rig
        .world
        .resource::<Placements>()
        .0
        .head(OWN_REALM)
        .expect("authored")
        .clone();
    assert_eq!(hop_placement(frame_of(rotated), &book), Some(placed));
    assert_eq!(
        hop_placement(FrameRef::PlanetCentered { planet_seed: 777 }, &book),
        None
    );
}

#[test]
fn window_membership_rides_the_one_fold_and_stands_when_the_last_observer_leaves() {
    // §2.9 step 5: the verdict is THE existing aoi_decide fold — per-dot for the window of the players who
    // stand here (scoped to the OPENER's own dots: a second gateway's window has no looker here, so it is
    // told nothing), the occupied-child proxy set for the window round a child. ★ CORRECTED (F8-15e part (d)):
    // when the last looker of a window leaves, the window keeps its list; this gate stated that
    // the list was emptied then. ★ RESTATED by F8-17b, rule (n): the window for everybody is told no list.
    let near = DVec3::new(500.0, 0.0, 0.0);
    let mut rig = parent_with_two_planet_children(near);
    inject_bit(&mut rig, RealmId::Planet(42));
    insert_owned_dot(&mut rig, SESSION, player(7), DVec3::new(500.0, 0.0, 0.0));
    let here = WindowScope::Child(OWN_REALM);
    let sent = rig.tick(vec![
        opens(GATEWAY, 1, WindowScope::Occupants),
        opens(GATEWAY, 3, here),
        // A SECOND subscriber (another gateway) with no dots here: nobody is judged for it —
        // the fold is scoped per opener, never a global union.
        opens(ANCESTOR, 1, WindowScope::Occupants),
        opens(ANCESTOR, 3, here),
        wire_msg(
            GATEWAY,
            MsgClass::Control,
            &GatewayToShard::WindowClose {
                window: WindowId(7), // unknown — the counted no-op rides the same tick
            },
        ),
        opens(GATEWAY, 2, WindowScope::Child(RealmId::Planet(42))),
    ]);
    let members = window_memberships(&sent);
    // GATEWAY's dot stands in BOTH armed bands (42 at the origin, 43 at 500) ⇒ the list of the
    // players here is both; the occupied child 42 (reach = its own 1000 m extent) also reaches
    // both ⇒ the Child(42) verdict is both; ANCESTOR's window is told nothing (no looker).
    let both = vec![RealmId::Planet(42), RealmId::Planet(43)];
    assert_eq!(
        members,
        vec![
            (GATEWAY, WindowId(2), both.clone(), vec![]),
            (GATEWAY, WindowId(3), both.clone(), vec![]),
        ]
    );
    // The dot detaches and the child's bit expires. The window of the players here has no looker left, so it
    // keeps its list. The window round the child has one: it is still open, and an open window IS the
    // demand (ruling 2026-09-01 V1/V5) — a looker who is still looking still gets a picture. This
    // block once asserted that BOTH windows emptied, which was the bit deciding what could be seen.
    rig.world.resource_mut::<Dots>().0.clear();
    rig.world.resource_mut::<ChildLiveness>().0.clear();
    rig.set_local_tick(2);
    let sent = rig.tick(vec![]);
    assert_eq!(window_memberships(&sent), vec![]);
    // CLOSE the child window and the last observer is gone for real: nothing is said either.
    rig.set_local_tick(3);
    let sent = rig.tick(vec![wire_msg(
        GATEWAY,
        MsgClass::Control,
        &GatewayToShard::WindowClose {
            window: WindowId(2),
        },
    )]);
    assert_eq!(window_memberships(&sent), vec![]);
    assert_eq!(
        rig.world.resource::<StubStats>().window_close_unknown,
        1,
        "the unknown close counted"
    );
}

/// The rig of the gates of the list of the realms in range (F8-15e part (d)), on a star system's shard with a planet or
/// on a planet's shard with a city (HR4): the child stands at [`WINDOW_CHILD_CENTER`] and is let go three ticks after
/// the last looker left its range. With the child and a player's place in its range.
fn list_rig(is_planet: bool) -> (Rig, RealmId, FrameRef) {
    list_rig_on(is_planet, config())
}

/// [`list_rig`] with the rest of the shard's configuration from `base`.
fn list_rig_on(is_planet: bool, base: StubConfig) -> (Rig, RealmId, FrameRef) {
    let (kind, own, frame, child, child_frame) = if is_planet {
        let area = FrameRef::AreaLocal {
            planet_seed: 42,
            area_seed: 99,
        };
        (
            crate::capability::profiles::planet().expect("planet profile"),
            RealmId::Planet(42),
            FrameRef::PlanetCentered { planet_seed: 42 },
            RealmId::Area(99),
            area,
        )
    } else {
        (
            crate::capability::profiles::system().expect("system profile"),
            OWN_REALM,
            FrameRef::SystemSpace { system_seed: 7 },
            OTHER_REALM,
            FrameRef::PlanetCentered { planet_seed: 42 },
        )
    };
    let cfg = StubConfig {
        realm: own,
        held_realms: StubConfig::single_realm(own),
        frame,
        own_coord: StubConfig::root_coord(own),
        ..base
    };
    let mut rig = Rig::with_config_and_kind(cfg, NodeKind::Shard(kind));
    grant_realm_for(&mut rig, own);
    let near = RealmRegion {
        aoi: aoi_band(3),
        ..region_framed(child, Some(own), WINDOW_CHILD_CENTER, 100.0, child_frame)
    };
    let own = region_framed(own, Some(ROOT_REALM), DVec3::ZERO, 100_000.0, frame);
    plant_aoi(
        &mut rig,
        vec![region(ROOT_REALM, None, DVec3::ZERO, 1.0e9), own, near],
    );
    (rig, child, frame)
}

/// One word of the list of the realms in range: who came, and who left. (★ Stage S4t: where it names nobody, the whole list comes now.)
type RangeList = (Vec<RealmId>, Vec<RealmId>);

/// What the shard says of the realms in range, and how many words with still rows, in the next tick of `rig`, in which its
/// gateway opens its two windows here or keeps them alive where `opens` ([`opens_inside`]).
fn list_tick(rig: &mut Rig, tick: u64, opens: bool) -> (Vec<RangeList>, usize) {
    rig.set_local_tick(tick);
    let inbound = if opens { opens_both(rig) } else { vec![] };
    let sent = rig.tick(inbound);
    let lists = words_of_names(&sent).into_iter();
    let lists = lists.filter(|(_, window, _, _)| *window == WindowId(2));
    let lists = lists.map(|(_, _, came, left)| (came, left)).collect();
    (lists, still_and_ends(&sent, &[WindowId(1)]).0.len())
}

/// The rig's gateway opens its two windows on the realm of the rig, or keeps them alive.
fn opens_both(rig: &Rig) -> Vec<Inbound> {
    opens_inside(rig.world.resource::<StubConfig>().realm)
}

/// Which words of a window's opening and of a player's arrival the shard says in the next tick of `rig` after `inbound`,
/// in the order of the one lane that carries them.
fn opening_words(rig: &mut Rig, tick: u64, inbound: Vec<Inbound>) -> Vec<&'static str> {
    rig.set_local_tick(tick);
    let sent = rig.tick(inbound).into_iter();
    let words = sent.filter(|(to, class, _)| (*to == GATEWAY) & (*class == MsgClass::Control));
    // Each of them on the window of the players here, and on the one for everybody; with names or rows, and with none (stage S4t).
    let names = [
        ["who is in range", "the list begins"],
        ["who stands still no more", "the still list begins"],
    ];
    let still = [
        ["(rows for the players here)", "the opening ends"],
        ["who stands still", "the still list ends"],
    ];
    let is_everybodys = |window: WindowId| usize::from(window == WindowId(1));
    let words = words.filter_map(|(_, _, word)| match postcard::from_bytes(&word) {
        Ok(ShardToGateway::WindowMembership {
            window,
            added,
            removed,
        }) => {
            let is_a_beginning = added.is_empty() & removed.is_empty();
            Some(names[is_everybodys(window)][usize::from(is_a_beginning)])
        }
        Ok(ShardToGateway::WindowStaticRows { window, rows, .. }) => {
            Some(still[is_everybodys(window)][usize::from(rows.is_empty())])
        }
        Ok(ShardToGateway::SubscriptionReady { .. }) => Some("the player is here"),
        _ => None,
    });
    words.collect()
}

/// ★ G-ARRIVAL-ORDER (F8-15e part (h), a review's finding; ruling PH83; the step 1 plan's §3.123; RESTATED by F8-17b, rule (n), §3.128): the
/// gateway holds its windows on this realm open before a player of it arrives by the shipped hand-over. In the tick of the promote the realm judges
/// what is in the player's range, and it says that first, who stands still there next, then that the opening ends, and that the player is here LAST. On a
/// star system's shard and on a planet's (HR4). (At the open the realm says to everybody at once that nobody stands still, because it knows of no looker.
/// ★ RESTATED by its stage S4t: each list has a beginning and an end, and what changes in it later has none.)
///
/// Example: a pilot flies out of System 7. The gateway hears "System 7 is in range", "System 7 stands here", "that was all", "the pilot
/// is here", so the pilot's new picture has System 7 in it, also where the four words come in two ticks.
///
/// PREDICTED with the control "the word goes out at once": FAILS (the player is here, who is in range, who stands still, the end).
#[test]
fn g_arrival_order_the_word_of_a_player_comes_behind_what_is_in_range() {
    for is_planet in [false, true] {
        let (mut rig, _, frame) = list_rig(is_planet);
        let both = opens_both(&rig);
        let nobody = ["the still list begins", "the still list ends"];
        assert_eq!(opening_words(&mut rig, 1, both), nobody);
        let here = rig.world.resource::<StubConfig>().realm;
        let walker = crate::stub::walker::Walker::login(&config());
        let crossing = InterShardFlow::Transfer(TransferEnvelope {
            transfer_id: TransferId(7),
            universe_epoch: vd_core::EpochId(1),
            schema_version: vd_wire::intershard::TRANSFER_SCHEMA_VERSION,
            fence: Fence(2),
            step_id: STUB_CROSSING_STEP,
            class: DurabilityClass::Durable,
            payload: TransitionPayload::StubCrossing {
                entity: SUBJECT,
                from_realm: ROOT_REALM,
                to_realm: here,
                pose: StampedPose::at_rest(frame, DVec3::X * 500.0, UniverseTick(200)),
                state: walker.records().blob(SUBJECT),
            },
        });
        let arrives = [
            open_input_slot(SESSION, GATEWAY, 5),
            adopted_head(Fence(2)),
            wire_msg(ORCH, MsgClass::Saga, &crossing),
        ];
        for (tick, word) in (2..).zip(arrives) {
            let said = opening_words(&mut rig, tick, vec![word]);
            assert!(said.is_empty(), "tick {tick}: {said:?}");
        }
        assert_eq!(
            opening_words(&mut rig, 5, vec![promote_msg(Fence(2), NodeId(99))]),
            [
                "the list begins",
                "who is in range",
                "who stands still",
                "the opening ends",
                "the player is here"
            ],
            "a planet's shard: {is_planet}"
        );
        // The next tick says none of them again.
        assert!(opening_words(&mut rig, 6, vec![]).is_empty());
    }
}

/// ★ G-OPENING-LAST AT THE SHARD (F8-15e part (h), a review's finding; RESTATED by F8-17b, rule (n)): the end of the opening is the last
/// word of it. While the realm knows of no looker of a window, it says neither the list nor the end; then it says the list first, then who stands still
/// where that is another list than before, and the end last, all in one tick, also where nobody is in range.
///
/// Example: a pilot walks aboard a hull, and System 7 hears some ticks later that somebody is aboard. Until then it says no end to the window round the
/// hull, so the gateway does not take the opening for whole.
///
/// PREDICTED with the control "the end does not wait": FAILS at the first tick.
#[test]
fn g_opening_last_the_end_is_said_behind_the_first_list_and_who_stands_still() {
    for is_planet in [false, true] {
        for (at_m, said) in [
            (
                500.0,
                vec![
                    "the list begins",
                    "who is in range",
                    "who stands still",
                    "the opening ends",
                ],
            ),
            (30_000.0, vec!["the list begins", "the opening ends"]),
        ] {
            let (mut rig, _, frame) = list_rig(is_planet);
            // (The keep-alive holds no list. What the realm said a moment ago is on its way, so it says nothing again: stage S4t.)
            let nobody = vec!["the still list begins", "the still list ends"];
            for (tick, said) in [(1, nobody), (2, vec![])] {
                let both = opens_both(&rig);
                assert_eq!(opening_words(&mut rig, tick, both), said);
            }
            let place = DVec3::new(at_m, 0.0, 0.0);
            insert_owned_dot_framed(&mut rig, SESSION, player(7), frame, place);
            assert_eq!(
                opening_words(&mut rig, 3, vec![]),
                said,
                "a planet's shard: {is_planet}, the looker at {at_m} m"
            );
            assert!(opening_words(&mut rig, 4, vec![]).is_empty());
        }
    }
}

/// ★ G-VERDICT-NOBODY AT THE SHARD (F8-15e part (d), ruling PH83; the step 1 plan's §3.123): the first list that a window
/// is told is said also where it names nobody, once there is a looker to judge it for. ★ RESTATED by F8-17b, stage S4t: and again where the gateway still says
/// that it holds none a life of a window later.
/// PREDICTED on the text before: FAILS at the second tick (nothing was said, so the gateway did not know whether a list
/// was still on its way).
#[test]
fn g_verdict_nobody_a_window_is_told_that_nobody_is_in_range() {
    for is_planet in [false, true] {
        let (mut rig, _, frame) = list_rig(is_planet);
        // The window opens before its player is here: nobody knows yet who is in range.
        assert_eq!(list_tick(&mut rig, 1, true).0, []);
        let far = DVec3::new(30_000.0, 0.0, 0.0);
        insert_owned_dot_framed(&mut rig, SESSION, player(7), frame, far);
        assert_eq!(list_tick(&mut rig, 2, false).0, [(vec![], vec![])]);
        assert_eq!(list_tick(&mut rig, 3, false).0, []);
        assert_eq!(list_tick(&mut rig, 4, true).0, []);
        assert_eq!(list_tick(&mut rig, 5, false).0, []);
        let over = 2 + window_life_ticks(rig.world.resource::<StubConfig>());
        assert_eq!(list_tick(&mut rig, over, true).0, []);
        assert_eq!(list_tick(&mut rig, over + 1, true).0, [(vec![], vec![])]);
        assert_eq!(list_tick(&mut rig, over + 2, true).0, []);
    }
}

/// ★ G-VERDICT-LEAVES (F8-15e part (d)): a realm leaves the range in the very tick of a keep-alive. The window is told that
/// this one left. PREDICTED on the text before: FAILS (the shard had forgotten what it
/// had said, so nobody ever heard that the realm left). (★ RESTATED by F8-17b, stage S4t: the whole list was said again at each keep-alive.)
#[test]
fn g_verdict_leaves_a_realm_that_leaves_at_the_beat_is_said_to_leave() {
    for is_planet in [false, true] {
        let (mut rig, child, frame) = list_rig(is_planet);
        let near = DVec3::new(500.0, 0.0, 0.0);
        insert_owned_dot_framed(&mut rig, SESSION, player(7), frame, near);
        let whole = [(vec![], vec![]), (vec![child], vec![])];
        assert_eq!(list_tick(&mut rig, 1, true).0, whole);
        assert_eq!(list_tick(&mut rig, 2, true).0, []);
        move_dot(&mut rig, SESSION, DVec3::new(3_000.0, 0.0, 0.0));
        for tick in 3..=5 {
            assert_eq!(list_tick(&mut rig, tick, false).0, [], "tick {tick}");
        }
        assert_eq!(list_tick(&mut rig, 6, true).0, [(vec![], vec![child])]);
        assert_eq!(list_tick(&mut rig, 7, false).0, []);
        assert_eq!(list_tick(&mut rig, 8, true).0, []);
    }
}

/// ★ G-ROSTER-CROSSES (F8-16a; written after the wide sweep of G-TOLD, whose story had this hole and the shard has not): the
/// keep-alive of a window and a change of its still children cross on the way. The keep-alive states the number of the list
/// before, and in the tick in which it comes the still children are again the ones of that list. The shard says them once
/// more, because the gateway holds the newer list, where they are not.
///
/// ★ RESTATED by F8-17b, stage S4t: the shard knows each number that the list had in the last seconds, so an older number asks for no whole list; and a city that is
/// back is a change of the list. The same once more, a life of a window behind the last whole list.
/// PREDICTED: PASSES; with the control "the older numbers are forgotten" it FAILS the second time, by a whole list for each window.
///
/// **Example.** A pilot flies along the edge of the range of a city. The city leaves the range and is back a tenth of a
/// second later, and the gateway's beat falls between the two words.
#[test]
fn g_roster_crosses_a_keep_alive_that_left_before_the_newest_list_brings_it_again() {
    for is_planet in [false, true] {
        let (mut rig, child, frame) = list_rig(is_planet);
        let own = rig.world.resource::<StubConfig>().realm;
        let mut held = HeldLists::default();
        let mut tick = 0;
        let mut said = |held: &mut HeldLists, rig: &mut Rig, inbound: Vec<Inbound>| {
            tick += 1;
            let mut clock = rig.world.resource_mut::<ClockSample>();
            (clock.local_tick, clock.universe_tick) = (TickId(tick), UniverseTick(100 + tick));
            let sent = rig.tick(inbound);
            held.hear_all(&sent);
            let words = still_and_ends(&sent, &[WindowId(1)]).0.into_iter();
            let names = |rows: Vec<RealmSnap>| rows.iter().map(|row| row.realm).collect();
            words
                .map(|(_, _, rows)| names(rows))
                .collect::<Vec<Vec<RealmId>>>()
        };
        let near = DVec3::new(500.0, 0.0, 0.0);
        insert_owned_dot_framed(&mut rig, SESSION, player(7), frame, near);
        let opens = held.says_inside(own);
        assert_eq!(said(&mut held, &mut rig, opens), [[child]]);
        for quiet_beats in [0, 10] {
            for tick_of_beat in (0..quiet_beats).flat_map(|_| 1..=10) {
                let beat = (tick_of_beat == 10).then(|| held.says_inside(own));
                let words = said(&mut held, &mut rig, beat.unwrap_or_default());
                assert!(words.is_empty(), "{words:?}, a planet's shard: {is_planet}");
            }
            let before = held.says_inside(own);
            // The player goes away, and three ticks later the list names the child no more.
            move_dot(&mut rig, SESSION, DVec3::new(3_000.0, 0.0, 0.0));
            for _ in 0..4 {
                assert_eq!(held.list(GATEWAY, 1).names().len(), 1);
                assert_eq!(said(&mut held, &mut rig, vec![]).len(), 0);
            }
            assert_eq!(held.list(GATEWAY, 1).names().len(), 0);
            // The player is back, and the keep-alive comes that left before the last word was there.
            move_dot(&mut rig, SESSION, near);
            let again = said(&mut held, &mut rig, before);
            assert_eq!(again, [[child]], "a planet's shard: {is_planet}");
            // The gateway holds it now, and nothing is said twice.
            let beat = held.says_inside(own);
            assert_eq!(said(&mut held, &mut rig, beat).len(), 0);
        }
        let lists_again = rig.world.resource::<StubStats>().window_lists_again;
        assert_eq!(lists_again, 0, "a planet's shard: {is_planet}");
    }
}

/// ★ G-VERDICT-STAYS (F8-15e part (d)): the only player of a window is handed over to another computer. Where that one's
/// word is late, their gateway draws the realm from this window for some ticks more, so the window keeps its list and its
/// still rows: nobody judged them for another looker. The next player of that gateway brings a new list. The same where a
/// player of another gateway stays in the realm: the realm judges for that one, and still for nobody of this window.
/// PREDICTED on the text before: FAILS (the list was emptied in the next tick, and each thing that stands still left the
/// player's picture for some ticks).
#[test]
fn g_verdict_stays_a_window_keeps_its_list_when_its_last_player_leaves() {
    for (is_planet, has_other) in [(false, false), (false, true), (true, false), (true, true)] {
        let (mut rig, child, frame) = list_rig(is_planet);
        let near = DVec3::new(500.0, 0.0, 0.0);
        insert_owned_dot_framed(&mut rig, SESSION, player(7), frame, near);
        let (lists, rows) = list_tick(&mut rig, 1, true);
        let whole = vec![(vec![], vec![]), (vec![child], vec![])];
        assert_eq!((lists, rows), (whole, 1));
        if has_other {
            let other = SessionId(9);
            insert_owned_dot_framed(&mut rig, other, player(9), frame, near);
            let mut dots = rig.world.resource_mut::<Dots>();
            dots.0.get_mut(&other).expect("the other player").gateway = NodeId(55);
        }
        // The orchestrator orders the hand-over's source to let go of the player.
        rig.set_local_tick(2);
        let sent = rig.tick(vec![demote_msg(player(7), Fence(2))]);
        let holds = rig.world.resource::<Dots>().0[&SESSION].authority.holds();
        assert!(!holds, "the player is another computer's now");
        assert_eq!(window_memberships(&sent), vec![]);
        assert_eq!(window_static_rows(&sent).len(), 0);
        for tick in 3..=20 {
            assert_eq!(list_tick(&mut rig, tick, false), (vec![], 0), "tick {tick}");
        }
        assert_eq!(list_tick(&mut rig, 21, true).0, []);
        let far = DVec3::new(30_000.0, 0.0, 0.0);
        insert_owned_dot_framed(&mut rig, SessionId(8), player(8), frame, far);
        assert_eq!(list_tick(&mut rig, 22, false).0, [(vec![], vec![child])]);
    }
}

/// ★ G-RANGE-GOES-ON (F8-16a, ruling PH83; the step 1 plan's §3.124 item 3a, rule 3; found by M27): a copy that goes on
/// still looks. Two players of one gateway stand in the realm, the first one near the child and the second one far out of
/// the child's range. The first one is handed over, and its copy goes on: until the copy's end the window's list names the
/// child, and it says that the child left in the tick of the end.
///
/// **Example.** Two friends are in the galaxy, one at the edge of System 7 and one 60 km out. The first one flies in. Until
/// System 7's computer shows them, the client draws the galaxy's picture, and System 7 with its ships stands in it.
///
/// PREDICTED on the text before: FAILS in the tick of the demote (the far player alone was judged, and the child left the
/// list 28 ticks before the copy's end).
#[test]
fn g_range_goes_on_a_copy_that_goes_on_still_looks_beside_another_player() {
    for is_planet in [false, true] {
        let armed = StubConfig {
            handoff_hold_ttl_ticks: 60,
            ..config()
        };
        let (mut rig, child, frame) = list_rig_on(is_planet, armed);
        for (session, who, at_m) in [
            (SESSION, player(7), 500.0),
            (SessionId(8), player(8), 30_000.0),
        ] {
            let place = DVec3::new(at_m, 0.0, 0.0);
            insert_owned_dot_framed(&mut rig, session, who, frame, place);
        }
        let whole = [(vec![], vec![]), (vec![child], vec![])];
        assert_eq!(list_tick(&mut rig, 1, true).0, whole);
        rig.set_local_tick(2);
        let sent = rig.tick(vec![demote_msg(player(7), Fence(2))]);
        let holds = rig.world.resource::<Dots>().0[&SESSION].authority.holds();
        assert!(!holds, "the player is another computer's now");
        assert_eq!(window_memberships(&sent), vec![], "a planet: {is_planet}");
        for tick in 3..=20 {
            let lists = list_tick(&mut rig, tick, tick == 10).0;
            assert_eq!(lists, [], "tick {tick}, a planet: {is_planet}");
        }
        rig.set_local_tick(21);
        let sent = rig.tick(vec![ghost_lifecycle(GhostFlow::SpawnV2 {
            entity: player(7),
            source_fence: Fence(2),
        })]);
        assert_eq!(window_memberships(&sent), vec![]);
        for tick in 22..21 + COPY_TICKS {
            assert_eq!(list_tick(&mut rig, tick, false).0, [], "tick {tick}");
        }
        let end = list_tick(&mut rig, 21 + COPY_TICKS, false).0;
        assert_eq!(end, [(vec![], vec![child])], "a planet: {is_planet}");
    }
}

/// ★ THE KEEP-ALIVE COMPARES A COUNTER; IT DOES NOT RE-SHIP THE ROSTER (S11).
///
/// The owner ruled this on 2026-08-24: *"The keep-alive compares a counter instead of clearing the
/// send-on-change memory — otherwise the whole catalogue re-ships twice a second, forever, and the
/// optimisation cancels itself."* The wire field it needs was approved on 2026-08-27.
///
/// ★ WHY IT WAS INVISIBLE. Today's static roster is 189 bytes, so the twice-a-second re-send costs
/// almost nothing and no gate noticed. At the S12 census the roster is 14.2 MB, which is
/// **28.4 MB/s per window on the RELIABLE lane**. The defect only bites when the census rises, which
/// is exactly when it would be blamed on the census.
///
/// ★ AND WHY THE ROSTER, ALONE OF THE FOUR LANES, MUST NOT BE CLEARED. The other three expire at the
/// gateway, so re-serving them on the beat is what makes silence mean "the realm stopped speaking".
/// `static_rows` never expires — it is whole-set replacement with no TTL — so clearing it bought
/// nothing at all.
///
/// ★ RESTATED by F8-17b, stage S4t: the counter is the number of the list ([`vd_wire::held`]), and the list of who is in range has one too. A wrong number brings
/// the list back once in a window's life, because a word that is on its way is not lost.
#[test]
fn the_keep_alive_compares_a_counter_and_does_not_re_ship_the_static_roster() {
    let mut rig = window_rig();
    // The window for everybody states the list that it holds; beside it the window of the players here, who name whom the gateway hears of.
    let open = |static_held| {
        let open = GatewayToShard::WindowOpen {
            window: WindowId(1),
            scope: WindowScope::Occupants,
            static_held,
        };
        let players = opens(GATEWAY, 2, WindowScope::Child(OWN_REALM));
        vec![wire_msg(GATEWAY, MsgClass::Control, &open), players]
    };

    // THE FIRST OPEN holds nothing, so it is served the whole roster.
    let first = rig.tick(open(None));
    let rows = still_and_ends(&first, &[WindowId(1)]).0;
    assert!(!rows.is_empty(), "a fresh window is served the roster");
    let served = rig.world.resource::<StubStats>().window_static_rows_sent;
    assert_eq!(served, 1);

    // THE NUMBER OF THE LIST THAT THE SUBSCRIBER NOW HOLDS, folded the way the gateway folds it — the SAME function
    // the shard uses, because two spellings of one digest would make every keep-alive re-send.
    let held = rows[0].2.iter().map(ListEntry::row);
    let held = held.collect::<ListDigest>().number();

    // ★ TWENTY KEEP-ALIVES, AND NOT ONE ROSTER. This is the assertion that did not exist: the old
    // test drove the keep-alive but only ever read the BODY and MEMBERSHIP counters, so the roster
    // re-shipping twice a second passed every gate in the tree.
    for t in 2..=21 {
        rig.set_local_tick(t);
        let sent = rig.tick(open(Some(held)));
        assert!(
            window_static_rows(&sent).is_empty(),
            "tick {t}: a keep-alive must not re-ship an unchanged roster"
        );
    }
    assert_eq!(
        rig.world.resource::<StubStats>().window_static_rows_sent,
        served,
        "still one, across twenty keep-alives"
    );

    // ★ ANTI-VACUITY: the keep-alive really did run, and really did re-serve the lanes that SHOULD
    // repeat. Without this the silence above could simply mean nothing happened at all.
    assert_eq!(
        rig.world.resource::<StubStats>().window_reasserted,
        40,
        "the keep-alive beat twenty times for each of the two windows"
    );

    // A WRONG NUMBER BRINGS THE ROSTER BACK. This is the repair the keep-alive exists for, and it is
    // what makes the comparison safe rather than merely cheap. It comes a window's life behind the last whole list at the earliest.
    // ...and so does a gateway that holds NOTHING: a bare deletion of the clear would have left this case served nothing, for
    // ever, because it looks exactly like a keep-alive.
    let life = window_life_ticks(&config());
    let mut last = 1;
    for (states, lists_again) in [(Some(held ^ 1), 2), (None, 4)] {
        for (tick, is_said) in [
            (last + 21, false),
            (last + life, false),
            (last + life + 1, true),
        ] {
            rig.set_local_tick(tick);
            let said = rig.tick(open(states));
            let rows = still_and_ends(&said, &[WindowId(1)]).0;
            assert_eq!(!rows.is_empty(), is_said, "tick {tick}: {states:?}");
        }
        last += life + 1;
        // (The window of the players here says each time that it holds no list, so its list comes again too.)
        let stats = rig.world.resource::<StubStats>();
        assert_eq!(stats.window_lists_again, lists_again);
    }
}

/// ★ A GATEWAY THAT STILL ASKS FOR THE SKY IS COUNTED, AND ANSWERED WITH NOTHING (S11).
///
/// The shard states no sky since the galaxy moved to the gateway (owner ruling 2026-08-27). The
/// `SkyRequest` arm stays on the wire, because deleting a variant renumbers every later one and a
/// positional test guards that — so a gateway from before the move can still ask.
///
/// It is COUNTED rather than ignored. A mixed-version cluster that looks healthy while one half asks
/// a question the other half no longer answers is exactly the kind of silence this lane has already
/// been bitten by once.
#[test]
fn a_gateway_that_still_asks_for_the_sky_is_counted_and_gets_nothing() {
    let mut rig = window_rig();
    let sent = rig.tick(vec![wire_msg(
        GATEWAY,
        MsgClass::Control,
        &GatewayToShard::SkyRequest,
    )]);
    assert_eq!(
        rig.world.resource::<StubStats>().sky_requests_taken,
        1,
        "the stale ask is visible"
    );
    // ...and the shard says nothing about a sky, because it holds none. Checked on the DECODED egress
    // rather than by counting messages: the shard has no catalogue type left to send, so this asserts
    // the absence of the whole subject.
    assert!(
        !sent.iter().any(|(_, _, b)| {
            postcard::from_bytes::<ShardToGateway>(b).is_ok_and(|m| {
                format!("{m:?}").contains("StarCatalogue")
                    || format!("{m:?}").contains("StarSkyAlive")
            })
        }),
        "a shard must state no sky at all"
    );
}

/// ★ THE VOXEL WIRE PLANT ARRIVES AT A SHARD WITH NO CONSUMER, AND IS COUNTED (slice 4).
///
/// A session's world action (R-5) and bulk bytes (R-3) are on the wire so their indices are fixed;
/// the placement path that consumes the action is slice 10's, and a shard never receives bulk at all.
/// Each is COUNTED, never silently dropped, and the shard says nothing back: a refusal it could act
/// on needs the placement rule to name a reason.
#[test]
fn a_planted_world_action_and_stray_bulk_bytes_are_counted_and_answered_with_nothing() {
    use vd_wire::channels::{BulkKind, BulkMsg, WorldAction};
    let mut rig = window_rig();
    let sent = rig.tick(vec![
        wire_msg(
            GATEWAY,
            MsgClass::Control,
            &GatewayToShard::SessionAction {
                session: SessionId(1),
                fence: Fence(1),
                seq: 1,
                action: WorldAction::Fire,
            },
        ),
        wire_msg(
            GATEWAY,
            MsgClass::Bulk,
            &BulkMsg::Blob {
                kind: BulkKind::ChunkDelta,
                bytes: vec![1, 2, 3],
            },
        ),
    ]);
    let stats = rig.world.resource::<StubStats>();
    assert_eq!(stats.session_actions_unrouted, 1, "the action is visible");
    assert_eq!(stats.bulk_unrouted, 1, "the stray bulk is visible");
    assert_eq!(stats.undecodable, 0, "neither is a decode failure");
    assert!(
        !sent.iter().any(|(_, _, b)| {
            postcard::from_bytes::<ShardToGateway>(b)
                .is_ok_and(|m| format!("{m:?}").contains("BulkFor"))
        }),
        "no producer exists yet, so nothing bulk leaves the shard"
    );
}

/// ★ A SEED-SHAPED REALM STATES ITS SURFACE IN ITS OWN LOOK (the voxel foundation, slice 5; SL6 row
/// R-8; SL3: a realm authors how it looks). A planet's shard states its frame and the declared
/// generator tag beside its outline under `TAG_SURFACE`, so a client that holds the same recipe
/// derives the hills from the seed; a realm with no surface states its outline alone, and a client
/// draws no hill for a hull. Both arms, driven on one rig.
#[test]
fn a_seed_shaped_realm_states_its_surface_beside_its_look_and_a_hull_states_none() {
    let surface = vd_core::look::SurfaceStmt {
        frame: vd_core::pose::FrameRef::PlanetCentered { planet_seed: 2298 },
        generator: 0xcbf2_9ce4_8422_2325,
    };
    // ★ NO CHARTER RIDES WITH IT ANY MORE (ruling B140): the body's physical facts are its PARENT's statement; the
    // planet states its own solved SEA beside its surface instead.
    let open = GatewayToShard::WindowOpen {
        window: WindowId(1),
        scope: WindowScope::Occupants,
        static_held: None,
    };
    // A planet: the surface rides beside the outline.
    let mut rig = Rig::new();
    rig.grant_realm();
    rig.world.resource_mut::<StubConfig>().surface = Some(surface);
    rig.world.resource_mut::<StubConfig>().sea_mm = Some(3_591);
    plant_aoi(&mut rig, vec![root_region(), own_region()]);
    insert_owned_dot(&mut rig, TRIG_SESSION, player(7), DVec3::ZERO);
    let bodies = window_bodies(&rig.tick(vec![wire_msg(GATEWAY, MsgClass::Control, &open)]));
    assert_eq!(bodies.len(), 1, "exactly one body: this realm's own look");
    // Compared as a WHOLE constructed value (HR5: a `let…else { panic! }` leaves an uncoverable
    // false arm): the statement IS a self-look of the outline with the surface beside it.
    let planet_bag = vd_core::look::surface_look_bag_told(
        &own_region().shape,
        None,
        &surface,
        None,
        Some(3_591),
    );
    assert_eq!(
        bodies[0].3,
        BodyStmt::SelfLook {
            bag: planet_bag.clone()
        },
        "the planet states its outline and, beside it, its frame and the declared generator tag"
    );
    assert_eq!(vd_core::look::surface_of(&planet_bag), Ok(Some(surface)));
    assert_eq!(
        vd_core::look::charter_of_bag(&planet_bag),
        Ok(None),
        "the planet states NO physical facts about itself — its parent does (B140)"
    );
    assert_eq!(
        vd_core::look::sea_of_bag(&planet_bag),
        Ok(Some(3_591)),
        "it states its own solved sea beside its surface"
    );
    // A hull: no surface, the outline alone.
    let mut rig = Rig::new();
    rig.grant_realm();
    rig.world.resource_mut::<StubConfig>().surface = None;
    rig.world.resource_mut::<StubConfig>().sea_mm = None;
    plant_aoi(&mut rig, vec![root_region(), own_region()]);
    insert_owned_dot(&mut rig, TRIG_SESSION, player(7), DVec3::ZERO);
    let bodies = window_bodies(&rig.tick(vec![wire_msg(GATEWAY, MsgClass::Control, &open)]));
    assert_eq!(
        bodies[0].3,
        BodyStmt::SelfLook {
            bag: vd_core::look::look_bag(&own_region().shape)
        },
        "a hull states its outline alone"
    );
    assert_eq!(
        vd_core::look::charter_of_bag(&vd_core::look::look_bag(&own_region().shape)),
        Ok(None),
        "a hull has no body, so it states no charter"
    );
}

/// ★ THE GALAXY'S TICK, MEASURED (owner ruling 2026-09-02 R8 item 1; SL9). A rig hosting THE galaxy
/// with its real census of direct children and ONE occupant, timing a full tick and the three
/// walks that grow with the child count. Ignored: it builds the galaxy (seconds) and prints
/// numbers; it asserts nothing until the index lands and the bound is chosen from this print.
#[test]
#[ignore = "a measurement of the galaxy shard's tick, run by hand: --ignored --nocapture"]
// A hand-run measurement of WALL time, which is the thing it measures; the sim's own clock is what
// this lint protects, and no sim logic reads the wall here.
#[allow(clippy::disallowed_methods)]
fn measure_the_galaxy_shards_tick_against_its_census() {
    use std::time::Instant;
    let cfg_w = vd_physics::worldgen::UniverseConfig::world(
        vd_physics::worldgen::VISUAL_OCCUPANT_V_MAX_MPS,
        vd_physics::worldgen::AOI_TICK_DT_S,
    );
    let galaxy = vd_core::worldgen::GALAXY;
    let held = BTreeSet::from([galaxy]);
    let lineage = BTreeSet::from([RealmId::Universe, galaxy]);
    let built = Instant::now();
    let (forest, movers) =
        vd_physics::worldgen::shard_boot_world(0, &cfg_w, &held, galaxy, &lineage);
    let census = forest.iter().filter(|r| r.parent == Some(galaxy)).count();
    eprintln!(
        "galaxy boot: {census} direct children, {} movers, built in {:?}",
        movers.len(),
        built.elapsed()
    );

    let cfg = StubConfig {
        realm: galaxy,
        held_realms: StubConfig::single_realm(galaxy),
        frame: FrameRef::GalaxySpace { galaxy_seed: 1 },
        own_coord: StubConfig::root_coord(galaxy),
        tick_dt_s: vd_physics::worldgen::AOI_TICK_DT_S,
        ..config()
    };
    let mut rig = Rig::with_config(cfg);
    grant_realm_for(&mut rig, galaxy);
    let regions = RealmRegions::new(forest)
        .with_moving_children(vd_physics::motion::motion_fns(movers))
        .with_own_realm(galaxy);
    *rig.world.resource_mut::<RealmRegions>() = regions;
    // One occupant at the galaxy's centre, in the galaxy's own frame.
    rig.world.resource_mut::<Dots>().0.insert(
        SESSION,
        Dot {
            last_stick: None,
            walk_stick: None,
            stick_at: vd_core::TickId(0),
            stick_said: vd_core::UniverseTick(0),
            session_ask_at: vd_core::TickId(0),
            walker: Some(crate::stub::walker::Walker::login(&config())),
            entity: player(7),
            account: AccountId(1),
            session_fence: Fence(1),
            gateway: GATEWAY,
            granted: true,
            input_active: false,
            adopting: false,
            authority: Authority::Owned { fence: Fence(1) },
            departing: false,
            entity_fence: Fence(1),
            pose: StampedPose::at_rest(
                FrameRef::GalaxySpace { galaxy_seed: 1 },
                DVec3::ZERO,
                UniverseTick(100),
            ),
            yaw: 0.0,
            pitch: 0.0,
            up: vd_core::glam::DVec3::Y,
            last_applied_seq: None,
            look_extent_m: vd_core::look::OCCUPANT_FIGURE_EXTENT_M,
            prev_at: UniverseTick(0),
            prev_offset: LatticePos::default(),
            before_bytes: None,
            placed_by: None,
        },
    );
    let _ = rig.tick(opens_inside(galaxy));
    for t in 2..=4 {
        rig.set_local_tick(t);
        let started = Instant::now();
        let _ = rig.tick(vec![]);
        eprintln!(
            "tick {t}: {:?}, pairs judged {}",
            started.elapsed(),
            rig.world.resource::<StubStats>().aoi_pairs_judged
        );
    }
    // How wide the widest child and the widest band of the census are.
    {
        let regions = rig.world.resource::<RealmRegions>();
        let widest = regions
            .direct_children(galaxy)
            .fold((0.0_f64, 0.0_f64), |(e, b), r| {
                (
                    e.max(r.shape.circumscribed_extent()),
                    b.max(r.aoi.tear_down_r_m()),
                )
            });
        eprintln!(
            "widest extent {:e} m, widest tear-down {:e} m",
            widest.0, widest.1,
        );
    }
    // A tick with NO occupant and NO window: the schedule's own floor on this census.
    rig.world.resource_mut::<Dots>().0.clear();
    let closes = [1, 2].map(|window| {
        let window = WindowId(window);
        let close = GatewayToShard::WindowClose { window };
        wire_msg(GATEWAY, MsgClass::Control, &close)
    });
    let _ = rig.tick(closes.to_vec());
    for t in 6..=7 {
        rig.set_local_tick(t);
        let started = Instant::now();
        let _ = rig.tick(vec![]);
        eprintln!(
            "empty tick {t}: {:?}, pairs judged {}",
            started.elapsed(),
            rig.world.resource::<StubStats>().aoi_pairs_judged
        );
    }
    // The pieces, timed alone on the same state.
    let regions = rig.world.resource::<RealmRegions>();
    let tick_hz = 1.0 / vd_physics::worldgen::AOI_TICK_DT_S;
    let started = Instant::now();
    let book = regions.author_book(galaxy, tick_hz, UniverseTick(100));
    eprintln!("author_book over the census: {:?}", started.elapsed());
    let started = Instant::now();
    let snaps = regions.authored_realm_snaps(galaxy, &book);
    eprintln!(
        "authored_realm_snaps ({} rows): {:?}",
        snaps.len(),
        started.elapsed()
    );
    let started = Instant::now();
    let rows = regions.child_rows(galaxy, &book);
    eprintln!("child_rows ({} rows): {:?}", rows.len(), started.elapsed());
}

/// ★ HOW BIG IS A STAR SYSTEM'S WINDOW FRAME (2026-09-02)? A datagram has a size cap, and a frame
/// over it is dropped by the transport. Ignored: a print, run by hand.
#[test]
#[ignore = "a measurement of THE home system's window frame, run by hand: --ignored --nocapture"]
fn measure_the_home_systems_window_frame_size() {
    let cfg_w = vd_physics::worldgen::UniverseConfig::world(500.0, 0.02);
    let home = vd_core::worldgen::default_home_realm(
        vd_physics::worldgen::system_layer_view(vd_physics::worldgen::HOME_SEED, &cfg_w).regions(),
    )
    .expect("a home");
    let held = BTreeSet::from([home]);
    let lineage = BTreeSet::from([RealmId::Universe, vd_core::worldgen::GALAXY, home]);
    let (forest, movers) = vd_physics::worldgen::shard_boot_world(
        vd_physics::worldgen::HOME_SEED,
        &cfg_w,
        &held,
        home,
        &lineage,
    );
    let regions = RealmRegions::new(forest)
        .with_moving_children(vd_physics::motion::motion_fns(movers))
        .with_own_realm(home);
    let book = regions.author_book(home, 50.0, UniverseTick(100));
    let driven = crate::stub::authored::MovingChildren::default();
    let movers = regions.moving_children_of(home, &driven);
    let rows = regions.snaps_for(home, &book, movers.iter().copied());
    let hop = regions
        .direct_children(home)
        .next()
        .map(|r| vd_wire::session_flow::HopRow {
            child: r.realm,
            placement: book.of(r.frame).expect("row"),
        });
    let frame = ShardToGateway::WindowFramePart {
        realm_fence: Fence(1),
        window: WindowId(5),
        at: UniverseTick(100),
        part: 0,
        parts: 1,
        hop: hop.map(Box::new),
        rows: rows.clone(),
    };
    let bytes = postcard::to_allocvec(&frame).expect("encode");
    eprintln!(
        "home system window frame: {} mover rows, {} bytes with the hop (budget {})",
        rows.len(),
        bytes.len(),
        vd_wire::channels::CONSERVATIVE_DATAGRAM_BUDGET
    );
}
