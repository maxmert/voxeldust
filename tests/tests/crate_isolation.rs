//! The crate-graph isolation gate (`docs/design/sealed_shards.md` §1; audit SEAL-2).
//!
//! HR1 sealing held BY MANUAL AUDIT before this gate existed; now it is enforced.
//! The dependency graph is parsed from `cargo metadata` and asserted: Tier-A
//! simulation crates cannot reach the async/network world (quinn/tokio/rustls/redb)
//! or the production I/O crate, and the gateway-only ticket crypto is unreachable
//! from shard simulation code. A violation of these edges is the structural way the
//! old project leaked shard state — this test makes re-introducing one a build break.

use std::collections::{BTreeMap, BTreeSet};
use std::process::Command;

/// Parse the workspace dependency graph: package name -> set of direct dependency
/// package names (normal + build, NOT dev — dev edges are test-only and don't ship).
fn dependency_graph() -> BTreeMap<String, BTreeSet<String>> {
    let output = Command::new(env!("CARGO"))
        .args(["metadata", "--format-version", "1", "--no-deps"])
        .output()
        .expect("cargo metadata runs");
    assert!(output.status.success(), "cargo metadata failed: {output:?}");
    let meta: serde_json::Value = serde_json::from_slice(&output.stdout).expect("metadata is JSON");

    let mut graph = BTreeMap::new();
    for pkg in meta["packages"].as_array().expect("packages array") {
        let name = pkg["name"].as_str().expect("package name").to_owned();
        let mut deps = BTreeSet::new();
        for dep in pkg["dependencies"].as_array().expect("deps array") {
            let kind = dep["kind"].as_str(); // null = normal, "build", "dev"
            if matches!(kind, Some("dev")) {
                continue; // dev-deps are test-only and never ship
            }
            deps.insert(dep["name"].as_str().expect("dep name").to_owned());
        }
        graph.insert(name, deps);
    }
    graph
}

/// The async/network/persistence world — none of it may be a NORMAL dependency of a
/// Tier-A simulation crate.
const FORBIDDEN_IN_TIER_A: &[&str] = &[
    "quinn",
    "tokio",
    "rustls",
    "rcgen",
    "redb",
    "crossbeam-channel",
    "axum",
    "vd-io-prod",
];

/// The crates that must stay pure (reachable I/O only through the injected seam).
const TIER_A: &[&str] = &[
    "vd-recipe",
    "vd-seed",
    "vd-terrain",
    "vd-core",
    "vd-physics",
    "vd-weather-shard",
    "vd-wire",
    "vd-sim",
    "vd-node",
    "vd-connection-plane",
    "vd-harness",
];

/// SL4: physics and re-home are separate machinery, one-way. Exactly these crates may name a motion —
/// i.e. carry a NORMAL dependency edge to `vd-physics` — each for a stated reason. Everything else is
/// a placement CONSUMER: it reads authored rows (and runs opaque injected `MotionFn`s) and must not be
/// ABLE to ask how a thing moves — an orbit symbol on the crossing path is an unresolved-crate compile
/// error, not a review finding. (Dev-dependency edges are exempt BY THE GRAPH PARSER, deliberately:
/// fixtures may plant a moving child and keep every branch covered; dev deps never ship.)
const MAY_NAME_MOTION: &[(&str, &str)] = &[
    (
        "vd-bins",
        "the composition root: builds the motion roster, runs the boot fences, injects MotionFns",
    ),
    // vd-connection-plane WAS allowlisted here ("the gateway resolves logins against THE world").
    // DELETED (batch review, MAJOR): the gateway only ever QUERIED the world — regions, the
    // neighbourhood scope, realm membership — so it now RECEIVES the lowered
    // `vd_core::worldgen::WorldRealms` from the composition root and carries a vd-physics edge only
    // in [dev-dependencies] (fixtures build worlds; the shipped library cannot). The universal
    // assert below covers the routing plane again — an orbit symbol there is a build break, not a
    // review finding. OBSERVED FAILING for this crate too (2026-08-14): with
    // `vd-physics = { workspace = true }` restored to vd-connection-plane's `[dependencies]`, this
    // test failed naming the crate, and passed again once the edge was removed.
    (
        "vd-tests",
        "the scenario library builds THE world's fixtures; nothing ships it, and only vd-bins' own tests link it",
    ),
];

#[test]
fn tier_a_crates_never_depend_on_the_async_network_world() {
    let graph = dependency_graph();
    for crate_name in TIER_A {
        let deps = graph
            .get(*crate_name)
            .unwrap_or_else(|| panic!("{crate_name} present in the workspace"));
        for forbidden in FORBIDDEN_IN_TIER_A {
            assert!(
                !deps.contains(*forbidden),
                "HR1 VIOLATION: {crate_name} depends on {forbidden} — Tier-A code must \
                 reach I/O ONLY through the sim::io seam (io-prod is the sole impl)"
            );
        }
    }
}

#[test]
fn gateway_ticket_crypto_is_unreachable_from_shard_simulation() {
    // The ticket crypto (Ed25519/HMAC) lives in vd-connection-plane; vd-sim/vd-node
    // (shard simulation) must NOT depend on it, so a shard validating a client ticket
    // is structurally impossible (R7: the old triple-overloaded token cannot recur).
    let graph = dependency_graph();
    for shard_crate in ["vd-sim", "vd-node"] {
        let deps = &graph[shard_crate];
        assert!(
            !deps.contains("vd-connection-plane"),
            "R7 VIOLATION: {shard_crate} depends on vd-connection-plane — a shard could \
             reach the gateway-only ticket validator"
        );
        for crypto in ["ed25519-dalek", "hmac"] {
            assert!(
                !deps.contains(crypto),
                "R7 VIOLATION: {shard_crate} depends on {crypto} — credential crypto is \
                 gateway-only"
            );
        }
    }
}

#[test]
fn sl4_the_crossing_path_cannot_name_a_motion() {
    // THE STRUCTURAL HALF OF SL4 (audit finding 26; standing law: "Enforce structurally (a module/
    // crate dependency rule), not by care"). The crossing/containment path — core's frame/geometry
    // math, the wire, the sim that runs the detector and the flush, the node runtime, the client and
    // the harness — must not be able to NAME how anything moves: no normal edge to vd-physics, so
    // `use vd_physics::celestial::OrbitalElements` (the exact import the sim used to carry) is E0432.
    //
    // OBSERVED FAILING (the standing ground rule: a gate never observed failing is an argument, not a
    // measurement): with `vd-physics = { workspace = true }` added to vd-sim's `[dependencies]`, this
    // test failed with the message below (2026-08-14), and passed again once the edge was removed.
    let graph = dependency_graph();
    let allowed: BTreeSet<&str> = MAY_NAME_MOTION.iter().map(|(name, _)| *name).collect();
    for (name, deps) in &graph {
        if !name.starts_with("vd-") || allowed.contains(name.as_str()) || name == "vd-physics" {
            continue;
        }
        assert!(
            !deps.contains("vd-physics"),
            "SL4 VIOLATION: {name} carries a NORMAL dependency on vd-physics — the crossing path can \
             name a motion. Physics produces placements; consumers read the authored rows. If this \
             crate has a stated reason to hold motion, add it to MAY_NAME_MOTION with that reason."
        );
    }
    // The allowlist itself must not rot: every allowlisted crate exists in the workspace.
    for (name, reason) in MAY_NAME_MOTION {
        assert!(
            graph.contains_key(*name),
            "MAY_NAME_MOTION names {name} ({reason}) but the workspace has no such crate"
        );
    }
}

/// ★ SL1 CLAUSE 5 — THE DEPENDENCY FENCE (owner reversal 2026-08-24; built 2026-09-05, `D-SL1-2`
/// fence 2). The PLACEMENT, CONTAINMENT and CROSSING machinery may not NAME a realm's own
/// position. The datum a realm is told about itself does not exist yet; its vocabulary does
/// (`vd_core::pose::SL1_TOLD_PLACEMENT_VOCABULARY`), so the fence stands BEFORE the reading, as
/// the ledger demands ("do not build the reading before the fences"). Enforced as a source scan
/// of the machinery's modules, the same discipline as the wire vocabulary pin — and with an
/// OBSERVED-FAILING CONTROL built in: the scanner is run over a planted offending line and must
/// catch it, so a scanner that goes blind fails this test rather than passing it vacuously.
/// Example: the containment detector may read where a CHILD is (the parent authored that row);
/// it may never read where THIS realm is — a re-home decided from a self-position is the exact
/// defect of 2026-08-05.
const SL1_FENCED_MODULES: &[&str] = &[
    "crates/core/src/frame.rs",
    "crates/core/src/placement.rs",
    "crates/sim/src/stub/containment.rs",
    "crates/sim/src/stub/placement.rs",
    "crates/sim/src/stub/conversion.rs",
    "crates/sim/src/stub/crossing_receive.rs",
    "crates/sim/src/stub/exterior.rs",
    "crates/sim/src/stub/saga_arms.rs",
    "crates/sim/src/stub/transient.rs",
    // ★ ADDED with slice 2's part 2d (the step 1 plan's §3.67 item 4), before its run: the steps that wait for their
    // subject's head before they place a thing
    "crates/sim/src/stub/placing.rs",
    // ★ ADDED with slice 2's part 2d-2 (the step 1 plan's §3.68 item 2), before its run: the life of a hand-over's rows
    // and of the steps that wait
    "crates/sim/src/stub/lives.rs",
    // ★ ADDED with slice 2's part 2g (the step 1 plan's §3.75 item 3), before its run: the book of loose things, which
    // held its place in `transient.rs` before
    "crates/sim/src/stub/loose_book.rs",
    // ★ ADDED with F8-3 (ruling PH62; the step 1 plan's §3.92 item 8), before its run: the pause of a realm and the
    // answers to the heads of its paused things
    "crates/sim/src/stub/pause.rs",
    // ★ ADDED with F8-16a (ruling PH83; the step 1 plan's §3.124 part A), before its run: the time that a hand-over takes
    // from a thing, and where the thing stands past it
    "crates/sim/src/stub/handed.rs",
    // ★ ADDED with F8-16c (ruling PH83; the step 1 plan's §3.125, rule B-13), before its run: the children that move, found
    // where their realm wrote them
    "crates/sim/src/stub/movers.rs",
    // ★ ADDED with F8-17b (ruling PH83; the step 1 plan's §3.128, rule (l)), before its run: who has whom in range
    "crates/sim/src/stub/ranges.rs",
];

fn sl1_offending_lines(source: &str) -> Vec<(usize, String)> {
    source
        .lines()
        .enumerate()
        .filter(|(_, line)| {
            vd_core::pose::SL1_TOLD_PLACEMENT_VOCABULARY
                .iter()
                .any(|word| line.contains(word))
        })
        .map(|(i, line)| (i + 1, line.trim().to_owned()))
        .collect()
}

#[test]
fn sl1_the_placement_containment_and_crossing_machinery_cannot_name_a_realms_own_position() {
    // The control first: the scanner must catch a planted offence, or nothing below means anything.
    let planted = "fn decide(own: &ToldPlacement) {}\n";
    assert_eq!(
        sl1_offending_lines(planted),
        vec![(1, planted.trim().to_owned())],
        "the SL1 scanner is blind to its own vocabulary"
    );
    assert!(
        sl1_offending_lines("fn decide(child: &FramePlacement) {}\n").is_empty(),
        "a child's authored placement is lawful to read"
    );
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("the tests crate sits in the workspace root");
    for module in SL1_FENCED_MODULES {
        let source = std::fs::read_to_string(root.join(module))
            .unwrap_or_else(|e| panic!("SL1 fence names {module}, which is unreadable: {e}"));
        let offending = sl1_offending_lines(&source);
        assert_eq!(
            offending,
            Vec::new(),
            "SL1 VIOLATION in {module}: the placement/containment/crossing machinery names a \
             realm's OWN position. A realm is told where it is and holds it as an instrument; the \
             machinery that places, contains and hands over reads the rows the PARENT authored \
             about its children, never where this realm itself is."
        );
    }
}

/// ★ SL4 — THE LAW'S FENCE (the physics track, step 1, S1.4; the design's §6.2; the step 1 plan's §3.16, written
/// before its first run). The dependency gate above fences ONE edge, to `vd-physics`. It cannot fence the law: the
/// law sits in `vd-core` (the crate of the frame math) and the integrator sits in `vd-sim` (the crate of the crossing
/// code). So the crossing and containment modules are scanned as source, as the SL1 fence scans them: they may not
/// name the law's module, the integrator's state and step, or the writers of the authored book that only the physics
/// pass and the stand call. They read a moving child's authored motion through ONE narrow book
/// (`stub::authored::MovingChildren`) and nothing else.
///
/// **Example.** The home planet's shard asks if a hull leaves its bound at 30 127 km. The question reads the hull's
/// authored place and velocity. It cannot name the push the hull stated, its mass, or the step that moved it — so a
/// rock, a hull and a station cross by the same code.
const LAW_FENCED_MODULES: &[&str] = &[
    "crates/sim/src/stub/containment.rs",
    "crates/sim/src/stub/exterior.rs",
    "crates/sim/src/stub/aoi.rs",
    "crates/sim/src/stub/conversion.rs",
    "crates/sim/src/stub/crossing_receive.rs",
    "crates/sim/src/stub/handoff.rs",
    "crates/sim/src/stub/saga_arms.rs",
    "crates/sim/src/stub/realm_head.rs",
    "crates/sim/src/stub/lineage.rs",
    "crates/sim/src/stub/transient.rs",
    "crates/sim/src/stub/regions.rs",
    // ★ ADDED with S1.9 part 3 (the step 1 plan's §3.48 gate 11), before its run: the copy at the seam, whose edge reads
    // the thing's reach through its row of the table of kinds (`stub::kinds::stated_reach_m`), never the law
    "crates/sim/src/stub/ghost.rs",
    // ★ ADDED with slice 2's part 2d (the step 1 plan's §3.67 item 4), before its run: the steps that wait for their
    // subject's head before they place a thing
    "crates/sim/src/stub/placing.rs",
    // ★ ADDED with slice 2's part 2d-2 (the step 1 plan's §3.68 item 2), before its run: the life of a hand-over's rows
    // and of the steps that wait
    "crates/sim/src/stub/lives.rs",
    // ★ ADDED with slice 2's part 2g (the step 1 plan's §3.75 item 3), before its run: the book of loose things, which
    // held its place in `transient.rs` before
    "crates/sim/src/stub/loose_book.rs",
    // ★ ADDED with F8-3 (ruling PH62; the step 1 plan's §3.92 item 8), before its run: the pause of a realm and the
    // answers to the heads of its paused things
    "crates/sim/src/stub/pause.rs",
    // ★ ADDED with F8-16a (ruling PH83; the step 1 plan's §3.124 part A), before its run: the time that a hand-over takes
    // from a thing, and where the thing stands past it
    "crates/sim/src/stub/handed.rs",
    // ★ ADDED with F8-16c (ruling PH83; the step 1 plan's §3.125, rule B-13), before its run: the children that move, found
    // where their realm wrote them, whatever moves them
    "crates/sim/src/stub/movers.rs",
    // ★ ADDED with F8-17b (ruling PH83; the step 1 plan's §3.128, rule (l)), before its run: who has whom in range
    "crates/sim/src/stub/ranges.rs",
];

/// The names the fenced modules may not hold, each a whole identifier. The seam's trait joins the list at step 3.
const LAW_FENCED_NAMES: &[&str] = &[
    // the integrator's state and its step
    "DrivenChildren",
    "DrivenChild",
    "DrivenState",
    "advance_driven",
    "advance_driven_at",
    "advance_all_in",
    "BodyFacts",
    "Ambient",
    "RealmField",
    "MotionRecord",
    "LoneFacts",
    "split_step",
    "step_with_contact",
    // added with S1.4's parts 2 and 3, each before its run: the record's writer on the book, the step between two
    // instants and its driven form
    "motion_record",
    "split_step_between",
    "advance_driven_between",
    // the authored book's doors to the integrator's own book, and its writer for the stand
    "integrator_mut",
    "integrator_book",
    "stand_at",
    // added with S1.5 (rest by law), before its run: the narrow book's doors for the stand, the integrator's rest book
    // and its entry door, and the physics pass itself
    "enter_law",
    "carry_on_ground",
    "land_on_floor",
    "RestBook",
    "held_mut",
    "step_children",
    // added with S1.6 (the walker's body under the law), before its run: the walker's step and its pass
    "step_walkers",
    "walker_step",
    // added with the cure of S1.6's downhill defect (the step 1 plan's §3.25), before its run: the one floor, its read at a
    // place, the touch test, the floor's own normal, the step's floor and the legs' hold
    "ContactFloor",
    "FloorAt",
    "SphereFloor",
    "BodyFloor",
    "OnFloor",
    "touches_floor",
    "contact_at",
    "contact_with",
    "hold_first",
    "NORMAL_STEP_M",
    // added with S1.9 part 1 (the gap by the law; the step 1 plan's §3.29), before its run: the book's catch-up of an
    // arrival, the one step it shares with the pass, and the system that runs it
    "catch_up_arrivals",
    "step_driven_child",
    "live_arrivals",
    // added with S1.8 (loose things under the law; the step 1 plan's §3.45 gate 7), before its run: the law's pass over
    // the loose things, its small book, a point's floor and the one rest test
    "step_loose_things",
    "LooseLaw",
    "PointFloor",
    "rests_at_end",
    // added with F8-16b (one time; ruling PH83; the step 1 plan's §3.124 part A2), before its run: the time that a thing
    // did not live, and the bodies that it goes on beside
    "Beside",
    "RealmBodies",
    "BodiesFn",
    "hold_at",
    "wait_for_their_leases",
    "goes_on_beside",
    "arrivals_go_on_beside",
    // added with S1.9 part 3 (the copy at the seam; the step 1 plan's §3.48 gate 11), before its run: the law's bound on
    // a thing's travel in a window, what its push can do, and the walker's statement of it
    "window_travel_m",
    "Actuation",
];

/// Whether `word` stands in `line` as a whole identifier (no identifier character on either side).
fn holds_identifier(line: &str, word: &str) -> bool {
    let ident = |c: char| c.is_ascii_alphanumeric() || c == '_';
    line.match_indices(word).any(|(at, _)| {
        let before = line[..at].chars().next_back();
        let after = line[at + word.len()..].chars().next();
        !before.is_some_and(ident) && !after.is_some_and(ident)
    })
}

/// Whether `line` names a path through the law's module (`law::`, with no identifier character before it).
fn names_the_law(line: &str) -> bool {
    let ident = |c: char| c.is_ascii_alphanumeric() || c == '_';
    line.match_indices("law::")
        .any(|(at, _)| !line[..at].chars().next_back().is_some_and(ident))
}

fn law_offending_lines(source: &str) -> Vec<(usize, String)> {
    source
        .lines()
        .enumerate()
        .filter(|(_, line)| {
            names_the_law(line) || LAW_FENCED_NAMES.iter().any(|w| holds_identifier(line, w))
        })
        .map(|(i, line)| (i + 1, line.trim().to_owned()))
        .collect()
}

#[test]
fn sl4_the_crossing_and_containment_modules_cannot_name_the_law_or_the_integrator() {
    // The control first: the scanner must catch a planted name, or nothing below means anything.
    for planted in [
        "fn f(book: &DrivenChildren) {}\n",
        "use vd_core::law::split_step;\n",
        "    let k = law::drag_over(v, k, h);\n",
        "book.integrator_mut().advance_all_in(now, 5, &air, dt, &place);\n",
        "    let moved = walker_step(dot, stick, &realm);\n",
        "    let floor = BodyFloor { ground, shape, facing, clearance_m, friction };\n",
        "    let caught = book.catch_up_arrivals(5, &air, dt, 22, &place);\n",
        "    step_loose_things.run_if(has_synced),\n",
        "fn f(law: &LooseLaw) {}\n",
        "    let floor = PointFloor { ground };\n",
        "    let passes = rests_at_end(&next, None, false, &air, &place, t1);\n",
        "    let edge = from_anchor + walker.window_travel_m.unwrap_or(0.0);\n",
        "    let gone = book.wait_for_their_leases(now, (57, dt), &beside);\n",
        "    let beside = Beside::new(&config, &sky, &regions);\n",
        "fn reach(of: &Actuation) -> f64 {\n",
    ] {
        assert_eq!(
            law_offending_lines(planted),
            vec![(1, planted.trim().to_owned())],
            "the law's fence is blind to a planted name: {planted}"
        );
    }
    for lawful in [
        "fn f(book: &MovingChildren) {}\n",
        "fn f(book: &ReDrivenChildren) {}\n",
        "    driven.adopt_arrival(child, arrived, pose.universe_tick, tick);\n",
        "// a crossing re-driven on its ttl; the one law; a flaw::x\n",
    ] {
        assert!(
            law_offending_lines(lawful).is_empty(),
            "the law's fence refuses a lawful line: {lawful}"
        );
    }
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("the tests crate sits in the workspace root");
    let mut offending = Vec::new();
    for module in LAW_FENCED_MODULES {
        let source = std::fs::read_to_string(root.join(module))
            .unwrap_or_else(|e| panic!("the law's fence names {module}, which is unreadable: {e}"));
        offending.extend(
            law_offending_lines(&source)
                .into_iter()
                .map(|(n, line)| format!("{module}:{n}: {line}")),
        );
    }
    assert_eq!(
        offending,
        Vec::<String>::new(),
        "SL4 VIOLATION: a crossing or containment module names the law or the integrator. Physics produces \
         placements; the crossing reads a moving child's authored motion through `MovingChildren` alone."
    );
}

/// ★ HR2 — THE KINDS' FENCE (PH33, 2026-12-14; the step 1 plan's §3.33 item 4, gate G-KIND-FENCE, written before the
/// build and its first run). The owner: "the player should be just an any other object that we're passing between
/// realms, and those mechanisms should not really care what that it, as there are too many variations". So the modules
/// that receive, ship, re-home and slot a crossing thing are scanned as source, as the law's fence scans them: they may
/// not name a kind of thing (an `EntityKind` variant, a hull test), a kind's own state (`Records`, `Walker`,
/// `ExteriorState`, the hull's spin read) or an occupant's own state field (`.walker`). They ask the table of kinds
/// (`stub::kinds`), the one per-kind surface. The modules: the law's fence's list without `exterior.rs` (the hull's row),
/// with `session.rs` (the input slot and the login). The saga's subject key (`DirectoryKey::Ship`, `RealmId::Ship`) is the
/// transfer's core, registered and not in this step.
///
/// **Example.** A dropped block's row comes later: the table gains one row, and no line of these modules changes.
const KIND_FENCED_MODULES: &[&str] = &[
    "crates/sim/src/stub/containment.rs",
    "crates/sim/src/stub/aoi.rs",
    "crates/sim/src/stub/conversion.rs",
    "crates/sim/src/stub/crossing_receive.rs",
    "crates/sim/src/stub/handoff.rs",
    "crates/sim/src/stub/saga_arms.rs",
    "crates/sim/src/stub/realm_head.rs",
    "crates/sim/src/stub/lineage.rs",
    "crates/sim/src/stub/transient.rs",
    "crates/sim/src/stub/regions.rs",
    "crates/sim/src/stub/session.rs",
    // ★ ADDED with S1.9 part 3 (the step 1 plan's §3.48 gate 11), before its run: the copy at the seam asks the table of
    // kinds for a thing's reach (`stub::kinds::stated_reach_m`)
    "crates/sim/src/stub/ghost.rs",
    // ★ ADDED with slice 2's part 2d (the step 1 plan's §3.67 item 4), before its run: the steps that wait for their
    // subject's head keep a thing's bytes as they came and never read them
    "crates/sim/src/stub/placing.rs",
    // ★ ADDED with slice 2's part 2d-2 (the step 1 plan's §3.68 item 2), before its run: the life of a hand-over's rows
    // and of the steps that wait, by their keys only
    "crates/sim/src/stub/lives.rs",
    // ★ ADDED with slice 2's part 2g (the step 1 plan's §3.75 item 3), before its run: the book of loose things, by their
    // ids only
    "crates/sim/src/stub/loose_book.rs",
    // ★ ADDED with PH52's build (the step 1 plan's §3.84), before its run: the rows of the things at rest, each the
    // thing's record as it rested
    "crates/sim/src/stub/rest_rows.rs",
    // ★ ADDED with F8-3 (ruling PH62; the step 1 plan's §3.92 item 8), before its run: the pause of a realm and the
    // answers to the heads of its paused things
    "crates/sim/src/stub/pause.rs",
    // ★ ADDED with F8-16a (ruling PH83; the step 1 plan's §3.124 part A), before its run: the time that a hand-over takes
    // from a thing, and where the thing stands past it
    "crates/sim/src/stub/handed.rs",
    // ★ ADDED with F8-16c (ruling PH83; the step 1 plan's §3.125, rule B-13), before its run: the children that move, by their
    // names only
    "crates/sim/src/stub/movers.rs",
    // ★ ADDED with F8-17b (ruling PH83; the step 1 plan's §3.128, rule (l)), before its run: who has whom in range
    "crates/sim/src/stub/ranges.rs",
];

/// The names the kinds' fence refuses, each a whole identifier: a kind's own state and its readers, the hull test, the
/// stand-in, and each `EntityKind` variant by its path.
const KIND_FENCED_NAMES: &[&str] = &[
    "Records",
    "Walker",
    "ExteriorState",
    "is_ship",
    "placeholder",
    "shipped_spin",
    "EntityKind::Player",
    "EntityKind::Ship",
    "EntityKind::NamedConstruction",
    "EntityKind::Debris",
    "EntityKind::DroppedBlock",
    "EntityKind::Projectile",
    "EntityKind::Rocket",
];

/// Whether `line` names a kind or a thing's own state: a fenced name, a glob or a list of `EntityKind`'s variants, or the
/// occupant's own state field (`.walker` with no identifier character after it).
fn names_a_kind(line: &str) -> bool {
    let ident = |c: char| c.is_ascii_alphanumeric() || c == '_';
    let field = line
        .match_indices(".walker")
        .any(|(at, w)| !line[at + w.len()..].chars().next().is_some_and(ident));
    let variants = line.contains("EntityKind::{") | line.contains("EntityKind::*");
    field | variants | KIND_FENCED_NAMES.iter().any(|w| holds_identifier(line, w))
}

fn kind_offending_lines(source: &str) -> Vec<(usize, String)> {
    source
        .lines()
        .enumerate()
        .filter(|(_, line)| names_a_kind(line))
        .map(|(i, line)| (i + 1, line.trim().to_owned()))
        .collect()
}

#[test]
fn hr2_the_crossing_modules_cannot_name_a_kind_or_a_things_own_state() {
    // The control first: the scanner must catch each planted name, or nothing below means anything.
    for planted in [
        "use vd_core::occupant::Records;\n",
        "    let records = Records::from_blob(entity, &state)?;\n",
        "    walker: crate::stub::walker::Walker::born(ctx.config),\n",
        "    let blob = ExteriorState::decode(state);\n",
        "    let is_ship = kind == Some(k);\n",
        "    walker: stand_in.placeholder(),\n",
        "    let spin = shipped_spin(&state, true);\n",
        "    let k = vd_core::entity_kind::EntityKind::Ship;\n",
        "    if kind == EntityKind::Player {\n",
        "use vd_core::entity_kind::EntityKind::{Debris, Rocket};\n",
        "use vd_core::entity_kind::EntityKind::*;\n",
        "    dot.walker.hands_over = None;\n",
        "    let state = dot.walker;\n",
        "    let records = self.walker.map(|w| w.records());\n",
    ] {
        assert_eq!(
            kind_offending_lines(planted),
            vec![(1, planted.trim().to_owned())],
            "the kinds' fence is blind to a planted name: {planted}"
        );
    }
    for lawful in [
        "        walker: None,\n",
        "    let kind = EntityKind::from_tag(entity.kind_tag());\n",
        "    restored.land_on(dot);\n",
        "    super::kinds::land(arrival, side);\n",
        "    let Some(state) = super::kinds::hand_over(dot) else {\n",
        "// the walker's records cross; crate::stub::walker::step_walkers; a walkers' pass\n",
        "    let key = DirectoryKey::Ship(child);\n",
        "    let child = RealmId::Ship(entity);\n",
        "    let records_seen = dot.walkers_seen;\n",
    ] {
        assert!(
            kind_offending_lines(lawful).is_empty(),
            "the kinds' fence refuses a lawful line: {lawful}"
        );
    }
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("the tests crate sits in the workspace root");
    let mut offending = Vec::new();
    for module in KIND_FENCED_MODULES {
        let source = std::fs::read_to_string(root.join(module)).unwrap_or_else(|e| {
            panic!("the kinds' fence names {module}, which is unreadable: {e}")
        });
        offending.extend(
            kind_offending_lines(&source)
                .into_iter()
                .map(|(n, line)| format!("{module}:{n}: {line}")),
        );
    }
    assert_eq!(
        offending,
        Vec::<String>::new(),
        "HR2 VIOLATION (PH33): a crossing module names a kind or a thing's own state. The crossing does not know what it \
         carries; it asks the table of kinds (`stub::kinds`)."
    );
}

/// ★ THE NO-WALK FENCE (slice 2's part 2g: D8's rest and D-PHYS-1 (ppp); rulings PH46 to PH48; the step 1 plan's §3.75 item
/// 3; written before its first run). A shard keeps its loose things in one book (`stub::loose_book`), whose maps are
/// private. A pass over every copy has one name to read (`walk`) and one to change a motion (`walk_motions`). THESE ARE THE
/// ONLY MODULES THAT MAY MAKE SUCH A PASS, each with its reason, and no step of a hand-over is one of them: a step finds
/// its copies by the book's indexes, so its cost follows the things that cross, never the things that the shard holds. The
/// list must not rot: each named module makes a pass.
///
/// The harness and the tests read the book whole; they are instruments, so this fence does not read them.
///
/// **Example.** One shell of 10 000 leaves System 7. Its release reads the index and finds that one shell. A release
/// that asks each of the 10 000 "are you in this hand-over?" is the defect that this fence refuses.
const MAY_WALK_THE_BOOK: &[(&str, &str)] = &[
    (
        "crates/sim/src/stub/loose.rs",
        "the realm's one law moves each held thing one step; it reads no thing at rest",
    ),
    (
        "crates/sim/src/stub/containment.rs",
        "the scan tests the new place of each held moving thing; it reads no thing at rest (F5's Part A, the step 1 \
         plan's §3.81 item 3: D-PHYS-1 (pppp) cured)",
    ),
    (
        "crates/sim/src/stub/aoi.rs",
        "each held moving thing is an observer of the realms around it; ★ CORRECTED by PH52 (the step 1 plan's §3.83 \
         item 2): of the things at rest only the awake ones, by their own pass (`walk_awake`, fenced below)",
    ),
];

/// The book itself, which defines the passes and names them in its text.
const THE_BOOK: &str = "crates/sim/src/stub/loose_book.rs";

/// The sources that this fence reads: each crate that builds a shard's systems.
const WALK_FENCED_SOURCES: &[&str] = &["crates/sim/src", "crates/node/src", "crates/bins/src"];

/// The names of a pass over every copy of the book: the two passes, and the exactness check of its indexes (a full walk, for a
/// test and for the harness only). ★ ADDED by F5 (the step 1 plan's §3.81 item 6): the pass over the things at rest has
/// its own name, `walk_at_rest`, and its own fence below. ★ ADDED by PH52 (the step 1 plan's §3.83 item 10): the pass
/// over the awake things at rest, `walk_awake`, with its own fence below.
const WALK_NAMES: &[&str] = &[
    "walk",
    "walk_motions",
    "walk_at_rest",
    "walk_awake",
    "indexes_are_exact",
];

/// Whether `line` calls or names one of `names` as a whole identifier, after a dot or after a path's double colon.
fn names_a_pass(line: &str, names: &[&str]) -> bool {
    let ident = |c: char| c.is_ascii_alphanumeric() || c == '_';
    names.iter().any(|word| {
        line.match_indices(word).any(|(at, _)| {
            let after = line[at + word.len()..].chars().next();
            (line[..at].ends_with('.') | line[..at].ends_with("::")) & !after.is_some_and(ident)
        })
    })
}

fn passing_lines(source: &str, names: &[&str]) -> Vec<(usize, String)> {
    source
        .lines()
        .enumerate()
        .filter(|(_, line)| names_a_pass(line, names))
        .map(|(i, line)| (i + 1, line.trim().to_owned()))
        .collect()
}

/// The lines of `source` that call or name a pass over every copy: one of [`WALK_NAMES`].
fn walking_lines(source: &str) -> Vec<(usize, String)> {
    passing_lines(source, WALK_NAMES)
}

/// Each production module of [`WALK_FENCED_SOURCES`] (the book itself aside) that names one of `names`, with its lines.
fn modules_naming(names: &[&str]) -> BTreeMap<String, Vec<String>> {
    modules_where(names, names_a_pass, &[THE_BOOK])
}

/// Each production module of [`WALK_FENCED_SOURCES`], except the `skipped` ones, with its lines for which `test` holds
/// with `names`.
fn modules_where(
    names: &[&str],
    test: fn(&str, &[&str]) -> bool,
    skipped: &[&str],
) -> BTreeMap<String, Vec<String>> {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("the tests crate sits in the workspace root");
    let mut found: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for path in WALK_FENCED_SOURCES
        .iter()
        .flat_map(|dir| production_sources(&root.join(dir)))
    {
        let module = path
            .strip_prefix(root)
            .expect("a source of the workspace")
            .display()
            .to_string();
        let source = std::fs::read_to_string(&path)
            .unwrap_or_else(|e| panic!("the fence reads {module}, which is unreadable: {e}"));
        let lines: Vec<String> = source
            .lines()
            .enumerate()
            .filter(|(_, line)| test(line, names))
            .map(|(i, line)| format!("{}: {}", i + 1, line.trim()))
            .collect();
        if !lines.is_empty() && !skipped.contains(&module.as_str()) {
            found.insert(module, lines);
        }
    }
    found
}

/// Every production source file under `dir`: each `.rs` file that is neither `tests.rs` nor in a `tests` folder.
fn production_sources(dir: &std::path::Path) -> BTreeSet<std::path::PathBuf> {
    let mut found = BTreeSet::new();
    for entry in std::fs::read_dir(dir).unwrap_or_else(|e| {
        panic!(
            "the fence reads {}, which is unreadable: {e}",
            dir.display()
        )
    }) {
        let path = entry.expect("a readable folder entry").path();
        let name = path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or_default();
        if path.is_dir() && name != "tests" {
            found.extend(production_sources(&path));
        } else if name.ends_with(".rs") && name != "tests.rs" {
            found.insert(path);
        }
    }
    found
}

#[test]
fn hr2_no_step_of_a_hand_over_walks_the_book_of_loose_things() {
    // The control first: the scanner must catch each planted pass, or nothing below means anything.
    for planted in [
        "    for (entity, t) in owned.0.walk() {\n",
        "        .walk()\n",
        "    let left = owned.still().walk().filter(|(_, t)| t.stay == batch);\n",
        "    for (entity, t) in moving.walk_motions() {\n",
        "    let all = Some(&owned.0).into_iter().flat_map(MovingThings::walk);\n",
        "    if owned.indexes_are_exact() {\n",
    ] {
        assert_eq!(
            walking_lines(planted),
            vec![(1, planted.trim().to_owned())],
            "the no-walk fence is blind to a planted pass: {planted}"
        );
    }
    for lawful in [
        "    let left: Vec<EntityId> = owned.0.in_tier(HandOverTier::Outbound, batch).collect();\n",
        "        .every_in_tier(HandOverTier::Crossing)\n",
        "    for entity in owned.0.in_hand_overs() {\n",
        "use crate::stub::walker::step_walkers;\n",
        "    let pace = dot.walker_pace.walking();\n",
        "// one lookup by the thing's id; no walk over the things\n",
        "    pub fn walk(&self) -> impl Iterator<Item = (&EntityId, &Transient)> {\n",
    ] {
        assert!(
            walking_lines(lawful).is_empty(),
            "the no-walk fence refuses a lawful line: {lawful}"
        );
    }
    // Each production module that makes a pass, with its lines.
    let walking = modules_naming(WALK_NAMES);
    let allowed: BTreeSet<&str> = MAY_WALK_THE_BOOK.iter().map(|(m, _)| *m).collect();
    let refused: BTreeMap<&String, &Vec<String>> = walking
        .iter()
        .filter(|(module, _)| !allowed.contains(module.as_str()))
        .collect();
    assert_eq!(
        refused,
        BTreeMap::new(),
        "HR2 VIOLATION (PH48): a module outside MAY_WALK_THE_BOOK reads every loose thing of the shard. A step of a \
         hand-over finds its copies by the book's indexes. If this module has a stated reason for a pass over every \
         thing at each tick, add it to the list with that reason."
    );
    for (module, reason) in MAY_WALK_THE_BOOK {
        assert!(
            walking.contains_key(*module),
            "MAY_WALK_THE_BOOK names {module} ({reason}), but the module makes no pass"
        );
    }
}

/// ★ THE NO-WALK FENCES OF THE THINGS AT REST (F5; ruling PH51; the step 1 plan's §3.81 items 6 and 7; written before
/// its first run). A loose thing at rest is in the book's second part, and the one pass over every thing at rest has
/// its own name (`StillThings::walk_at_rest`). ★ CORRECTED by PH52 (form 2 on the owner's two conditions; the step 1
/// plan's §3.83 item 10; written before its first run): NO MODULE OF A TICK MAKES THAT PASS, so the list is empty, and
/// the one pass over the AWAKE things at rest (`StillThings::walk_awake`) is the fold's alone ([`MAY_WALK_AWAKE`]). An
/// awake thing is an observer until its dwell ends and its row is proven on the disk; a dormant thing costs nothing at
/// a tick. Each list must not rot: each named module makes its pass. The harness and the tests read the book whole;
/// they are instruments, so these fences do not read them.
///
/// **Example.** 10 000 crates rest on the home planet. The containment's scan reads none of them at any tick, and after
/// their dwell the fold reads none of them either.
const MAY_WALK_AT_REST: &[(&str, &str)] = &[];

/// The name of the one pass over every thing at rest.
const AT_REST_NAMES: &[&str] = &["walk_at_rest"];

/// ★ ADDED by PH52 (the step 1 plan's §3.83 item 10): the only module that may make the pass over the awake things at
/// rest, with its reason.
const MAY_WALK_AWAKE: &[(&str, &str)] = &[(
    "crates/sim/src/stub/aoi.rs",
    "each awake thing at rest is an observer of the realms around it until its dwell ends and its row is proven on the \
     disk (form 2 on the owner's two conditions, ruling PH52; the step 1 plan's §3.83 item 2)",
)];

/// The name of the one pass over the awake things at rest.
const AWAKE_NAMES: &[&str] = &["walk_awake"];

/// One fence over the production modules: the modules whose lines `test` finds with `names` are exactly the `allowed`
/// ones (the `skipped` modules aside), and each allowed module has such a line, so the list does not rot. `rule` says
/// what a refused module breaks.
fn assert_only_allowed(
    names: &[&str],
    test: fn(&str, &[&str]) -> bool,
    skipped: &[&str],
    allowed: &[(&str, &str)],
    rule: &str,
) {
    let naming = modules_where(names, test, skipped);
    let listed: BTreeSet<&str> = allowed.iter().map(|(m, _)| *m).collect();
    let refused: BTreeMap<&String, &Vec<String>> = naming
        .iter()
        .filter(|(module, _)| !listed.contains(module.as_str()))
        .collect();
    assert_eq!(refused, BTreeMap::new(), "{rule}");
    for (module, reason) in allowed {
        assert!(
            naming.contains_key(*module),
            "the fence of {names:?} lists {module} ({reason}), but the module does not name one of them"
        );
    }
}

#[test]
fn f5_no_module_of_a_tick_walks_the_things_at_rest_and_only_the_fold_walks_the_awake_ones() {
    // The control first: the scanner must catch each planted pass, or nothing below means anything.
    for (planted, names) in [
        (
            "        .chain(owned_transients.still().walk_at_rest().map(|(e, _)| *e))\n",
            AT_REST_NAMES,
        ),
        (
            "    let all = owned.still().walk_at_rest().count();\n",
            AT_REST_NAMES,
        ),
        (
            "    for (entity, t) in StillThings::walk_at_rest(&owned.1) {\n",
            AT_REST_NAMES,
        ),
        (
            "        .chain(owned.still().walk_awake().map(|(e, t)| AoiObserver {\n",
            AWAKE_NAMES,
        ),
        ("    let awake = still.walk_awake().count();\n", AWAKE_NAMES),
        (
            "    for (entity, t) in StillThings::walk_awake(&owned.1) {\n",
            AWAKE_NAMES,
        ),
    ] {
        assert_eq!(
            passing_lines(planted, names),
            vec![(1, planted.trim().to_owned())],
            "the fence of the things at rest is blind to a planted pass: {planted}"
        );
    }
    for lawful in [
        "    let occupied = observers_occupy | owned.still().any_awake();\n",
        "        .chain(owned_transients.0.walk().map(|(e, _)| *e))\n",
        "    pub fn walk_at_rest(&self) -> impl Iterator<Item = (&EntityId, &Transient)> {\n",
        "    pub fn walk_awake(&self) -> impl Iterator<Item = (&EntityId, &Transient)> {\n",
        "    let woken = still.wake_over(standing.changed_now());\n",
        "    stats.things_gone_dormant += u64::from(still.sleep(thing));\n",
    ] {
        assert_eq!(
            passing_lines(lawful, AT_REST_NAMES),
            Vec::new(),
            "the fence of the things at rest refuses a lawful line: {lawful}"
        );
        assert_eq!(
            passing_lines(lawful, AWAKE_NAMES),
            Vec::new(),
            "the fence of the awake things refuses a lawful line: {lawful}"
        );
    }
    assert_only_allowed(
        AT_REST_NAMES,
        names_a_pass,
        &[THE_BOOK],
        MAY_WALK_AT_REST,
        "F5 (PH51) and PH52: a module of a tick reads every thing at rest of the shard. A thing at rest costs nothing \
         at a tick: find it by the book's indexes (by stay, by patch), and let the fold read the awake ones \
         (`walk_awake`).",
    );
    assert_only_allowed(
        AWAKE_NAMES,
        names_a_pass,
        &[THE_BOOK],
        MAY_WALK_AWAKE,
        "PH52: a module other than the fold reads every awake thing at rest of the shard. Only the fold has a reason: \
         an awake thing is an observer until its dwell ends. If this module has a stated reason, add it to the list \
         with that reason.",
    );
}

/// ★ THE FENCE OF THE ROWS OF THE THINGS AT REST (ruling PH52; the step 1 plan's §3.83 item 10; written before its
/// first run). A thing at rest has one row in its realm's own store. ONLY THE MODULE THAT KEEPS THE ROWS
/// (`stub::rest_rows`) AND THE STORE'S OWN MODULE (`stub::built_store`, which defines the codec) NAME THE ROW'S CODEC,
/// so no other module writes, reads or deletes such a row, and the rows stay the book's things at rest
/// (G-DORMANT-COUNT). The list must not rot: each named module names the codec.
///
/// **Example.** The law wakes a crate when the ground under it changes. It does not delete the crate's row: the book
/// logs the wake, and `stub::rest_rows` deletes the row in the same tick.
const MAY_NAME_THE_ROW_CODEC: &[(&str, &str)] = &[
    (
        "crates/sim/src/stub/built_store.rs",
        "the store's own module defines the codec and tests it",
    ),
    (
        "crates/sim/src/stub/rest_rows.rs",
        "the module that keeps the rows writes, reads and deletes them",
    ),
];

/// The names of the row's codec.
const ROW_CODEC_NAMES: &[&str] = &[
    "StoredRest",
    "encode_rest",
    "decode_rest",
    "rest_key",
    "rest_prefix",
];

/// Whether `line` names one of `names` as a whole identifier, at any place in it.
fn names_an_ident(line: &str, names: &[&str]) -> bool {
    let ident = |c: char| c.is_ascii_alphanumeric() || c == '_';
    names.iter().any(|word| {
        line.match_indices(word).any(|(at, _)| {
            let before = line[..at].chars().next_back();
            let after = line[at + word.len()..].chars().next();
            !before.is_some_and(ident) & !after.is_some_and(ident)
        })
    })
}

#[test]
fn ph52_only_the_rows_module_and_the_store_name_the_row_codec() {
    // The control first: the scanner must catch each planted name, or nothing below means anything.
    for planted in [
        "use crate::stub::built_store::{StoredRest, decode_rest, encode_rest, rest_key, rest_prefix};\n",
        "        store.delete(&rest_key(thing));\n",
        "    for (_, bytes) in store.scan(&built_store::rest_prefix()) {\n",
        "        let Ok(row) = decode_rest(&bytes) else {\n",
        "    let row = StoredRest { thing, pose, stay, patches };\n",
    ] {
        assert!(
            names_an_ident(planted, ROW_CODEC_NAMES),
            "the fence of the rows is blind to a planted name: {planted}"
        );
    }
    for lawful in [
        "    let key = berth_key(realm);\n",
        "const REST: u8 = 22;\n",
        "    stats.rest_rows_put += 1;\n",
        "pub(crate) fn keep_rest_rows(\n",
        "    let seen = rest_keys_seen + interest_key;\n",
        "    let prefix = rest_prefixes();\n",
    ] {
        assert!(
            !names_an_ident(lawful, ROW_CODEC_NAMES),
            "the fence of the rows refuses a lawful line: {lawful}"
        );
    }
    assert_only_allowed(
        ROW_CODEC_NAMES,
        names_an_ident,
        &[],
        MAY_NAME_THE_ROW_CODEC,
        "PH52: a module outside MAY_NAME_THE_ROW_CODEC names the codec of the rows of the things at rest. A thing at \
         rest has one row, kept by `stub::rest_rows` from the book's log, so the rows stay the book's things at rest.",
    );
}

/// ★ GATE 9, G-THING-FENCE: THE THING OF A COPY NEVER CHANGES (F7-9b; ruling PH76; the step 1 plan's §3.106 item 3 (c);
/// written before its first run). The book of a shard's players keeps an index from each thing to its copies
/// (`stub::copy_book`). A change of a copy that wrote its thing would leave that index behind. So no production line of
/// the shard's crates writes a copy's thing: no assignment to `.entity`, and no mutable borrow of it. The harness and the
/// tests build their copies whole; they are instruments, so this fence does not read them. The gateway's own
/// `session.eye.entity` is another record, in a crate that this fence does not read.
///
/// **Example.** A step that moved a player's copy to another thing with `dot.entity = other` would make the demote of the
/// first thing find nothing in the index. This fence refuses that line.
fn writes_a_copys_thing(line: &str, _names: &[&str]) -> bool {
    let code = line.split("//").next().unwrap_or_default();
    let ident = |c: char| c.is_ascii_alphanumeric() || c == '_';
    let assigned = code.match_indices(".entity").any(|(at, word)| {
        let rest = &code[at + word.len()..];
        let then = rest.trim_start();
        !rest.chars().next().is_some_and(ident) & then.starts_with('=') & !then.starts_with("==")
    });
    let borrowed = code.match_indices("&mut ").any(|(at, word)| {
        let path: String = code[at + word.len()..]
            .chars()
            .take_while(|c| ident(*c) || *c == '.')
            .collect();
        path.ends_with(".entity")
    });
    assigned | borrowed
}

#[test]
fn f7_9b_no_production_line_writes_a_copys_thing() {
    // The control first: the scanner must catch each planted write, or nothing below means anything.
    for planted in [
        "    dot.entity = other;\n",
        "        d.entity=EntityId(4);\n",
        "    std::mem::swap(&mut a.entity, &mut b.entity);\n",
        "    let thing = &mut dot.entity;\n",
        "    let _ = std::mem::replace(&mut copy.entity, thing);\n",
    ] {
        assert!(
            writes_a_copys_thing(planted, &[]),
            "the fence of a copy's thing is blind to a planted write: {planted}"
        );
    }
    for lawful in [
        "    if dot.entity == entity {\n",
        "        entity: subject_entity,\n",
        "    let entity = dot.entity;\n",
        "    dot.entity_fence = fence; // the recorded authority fence\n",
        "        .find(|(_, d)| d.entity == entity)\n",
        "    // dot.entity = other; a comment\n",
        "    let mint = &mut self.entity_mint;\n",
        "    assert!(d.entity != other);\n",
    ] {
        assert!(
            !writes_a_copys_thing(lawful, &[]),
            "the fence of a copy's thing refuses a lawful line: {lawful}"
        );
    }
    assert_only_allowed(
        &[],
        writes_a_copys_thing,
        &[],
        &[],
        "F7-9b (PH76): a production line writes a copy's thing. The book of copies keeps an index by the thing at each \
         change of its keys (`stub::copy_book`); a copy gets its thing at its birth and keeps it. Make a new copy instead.",
    );
}

/// Each line of `source`'s types that holds bytes as a list of numbers: a field of `Vec<u8>` with no `vd_core::as_bytes` on the line
/// before it. The tests of the file, behind its first `#[cfg(test)]` at the left edge, are not read.
fn bytes_as_a_list(source: &str) -> Vec<(usize, String)> {
    let is_field = |line: &str| {
        let (name, of) = line.trim().split_once(": ").unwrap_or_default();
        let name = ["pub(crate) ", "pub "]
            .iter()
            .find_map(|public| name.strip_prefix(public))
            .unwrap_or(name);
        let ident = |c: char| c.is_ascii_alphanumeric() || c == '_';
        (of == "Vec<u8>,") & !name.is_empty() & name.chars().all(ident)
    };
    let lines: Vec<&str> = source
        .lines()
        .take_while(|line| *line != "#[cfg(test)]")
        .collect();
    let fields = lines.iter().enumerate().filter(|(_, line)| is_field(line));
    fields
        .filter(|(i, _)| {
            let before = i.checked_sub(1).map_or("", |i| lines[i]);
            before.trim() != "#[serde(with = \"vd_core::as_bytes\")]"
        })
        .map(|(i, line)| (i + 1, line.trim().to_owned()))
        .collect()
}

/// ★ G-BLOCK 5 (F8-17a, ruling PH83; the step 1 plan's §3.127): A MESSAGE HOLDS ITS BYTES AS A BLOCK. No message between two computers and
/// no frame of the mesh has a field of bytes that the codec writes and reads one by one.
///
/// **Example.** A new lane carries a block of a cave to a player. With a plain `bytes: Vec<u8>` each 32 KB cost the shard, the gateway and
/// the client 17 µs each time that they write or read it, and not half of one. This fence names the line.
#[test]
fn f8_17_each_message_holds_its_bytes_as_a_block() {
    // The control first: the scanner must catch each planted field, or nothing below means anything.
    for planted in [
        "    Part {\n        bytes: Vec<u8>,\n    },\n",
        "    pub bag: Vec<u8>,\n",
        "    pub(crate) own: Vec<u8>,\n    /// The next.\n",
        "    #[serde(default)]\n    rows: Vec<u8>,\n",
    ] {
        assert_eq!(bytes_as_a_list(planted).len(), 1, "blind to: {planted}");
    }
    for lawful in [
        "    #[serde(with = \"vd_core::as_bytes\")]\n    pub bag: Vec<u8>,\n",
        "    let rows: Vec<u8> = Vec::new();\n",
        "fn encoded_onto<T: Serialize>(value: &T, onto: Vec<u8>) -> Vec<u8> {\n",
        "    // bytes: Vec<u8>,\n",
        "#[cfg(test)]\nstruct Old {\n    bytes: Vec<u8>,\n}\n",
    ] {
        assert_eq!(bytes_as_a_list(lawful), [], "refuses: {lawful}");
    }
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    let root = root.parent().expect("the tests stand in the workspace");
    let mut sources = production_sources(&root.join("crates/wire/src"));
    sources.insert(root.join("crates/io-prod/src/lib.rs"));
    let mut blocks = 0;
    for path in sources {
        let source = std::fs::read_to_string(&path).expect("a source that reads");
        let lists = bytes_as_a_list(&source);
        assert_eq!(lists, [], "{}: bytes one by one", path.display());
        blocks += source
            .matches("#[serde(with = \"vd_core::as_bytes\")]")
            .count();
    }
    assert!(blocks > 30, "the fence read {blocks} blocks");
}

/// ★ G-BEAT 6 (F8-17b, rule (m); ruling PH83; the step 1 plan's §3.128): NO BEAT IS A NUMBER OF A COMPUTER'S TICKS. A shard and a gateway ask
/// `ClockSample::{beats, turns, beats_since}`, which count the periods that passed, and never the guard itself nor a multiple of their tick's number.
///
/// **Example.** A new lane says a word where `clock.local_tick.0.is_multiple_of(10)`. On a computer that takes one tick in ten periods it speaks once in five
/// seconds, and whoever waits for it takes the computer for silent. This fence names the file.
///
/// PREDICTED before its run: PASSES (on the text before the rule: FAILS in five files).
#[test]
fn f8_17b_a_beat_is_a_beat_of_a_computers_own_time() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    let crates = root.parent().expect("the workspace").join("crates");
    let mut read = 0;
    let mut found = Vec::new();
    for folder in ["sim/src/stub", "connection-plane/src"] {
        for path in production_sources(&crates.join(folder)) {
            let source = std::fs::read_to_string(&path).expect("a source that reads");
            let source = source.split("#[cfg(test)]\nmod tests").next();
            let lines = source.expect("a text").lines();
            let code = lines.map(str::trim).filter(|line| !line.starts_with("//"));
            let code: String = code.collect();
            let counts_ticks = [
                "due_within(",
                "local_tick.0.is_multiple_of(",
                "local_tick.0 %",
            ];
            read += 1;
            for wrong in counts_ticks.iter().filter(|wrong| code.contains(**wrong)) {
                found.push(format!("{}: {wrong}", path.display()));
            }
        }
    }
    assert!(read > 60, "the fence read {read} files");
    assert_eq!(found, Vec::<String>::new());
}

/// ★ G-WORLD-FACTS-ONCE (F8-17a, rule (h); ruling PH83; the step 1 plan's §3.127): WHAT A WORLD SAYS OF ITSELF IS WORKED OUT IN ONE PLACE. The digest
/// of a planet's world and the range of its ground are passes over every row of it, 0.1 s and 0.25 s on the home planet. The start of
/// the planet's computer works them out where the world comes in (`vd_bins::artifact_boot::WorldFacts`), and whoever needs them is told.
///
/// **Example.** A new lane of the ground wants the world's digest for its key and calls `artifact.digest()`. Then each start of a planet takes 0.1 s
/// more in one tick; with nine such places it was a second. This fence names the file.
///
/// PREDICTED before its run: PASSES.
#[test]
fn f8_17_a_worlds_facts_are_worked_out_in_one_place() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    let bins = root
        .parent()
        .expect("the workspace")
        .join("crates/bins/src");
    let mut found = std::collections::BTreeMap::new();
    let mut sources = production_sources(&bins.join("fine_source"));
    for name in [
        "artifact_boot.rs",
        "artifact_store.rs",
        "artifact_source.rs",
        "body_start.rs",
        "body_ground.rs",
        "fine_source.rs",
        "ground.rs",
        "bin/shard.rs",
    ] {
        assert!(sources.insert(bins.join(name)), "{name} once");
    }
    assert!(sources.len() > 10, "{sources:?}");
    for path in sources {
        let source = std::fs::read_to_string(&path).expect("a source that reads");
        let source = source
            .split("#[cfg(test)]\nmod tests")
            .next()
            .expect("a text");
        let passes =
            ["artifact.digest()", ".drawn_range_m("].map(|pass| source.matches(pass).count());
        if passes != [0, 0] {
            let name = path.file_name().expect("a file").to_string_lossy();
            found.insert(name.into_owned(), passes);
        }
    }
    let lawful = [
        // The facts of a solved world, and the range of a stored one.
        ("artifact_boot.rs", [1, 2]),
        // The head that is written, and the proof of the rows that are read.
        ("artifact_store.rs", [2, 0]),
        // The try with the sculpted mountains, behind its own switch (ruling B214).
        ("fine_source.rs", [1, 0]),
    ];
    let lawful = lawful.map(|(name, passes)| (name.to_owned(), passes));
    assert_eq!(found, std::collections::BTreeMap::from(lawful));
}

#[test]
fn the_window_composer_cannot_name_a_motion_or_generate_a_world() {
    // THE WINDOW LANE's structural guard 1 (docs/design/window_lane.md §2.6.1, the T1
    // resolution — build-level, not care): the gateway's composition engine
    // (`vd-connection-plane::window`) folds ATTESTED statements through the frame core and must
    // be STRUCTURALLY UNABLE to evaluate a placement or generate a world — so the crate that
    // carries it may hold NO normal edge to `vd-physics`. The universal SL4 sweep above already
    // covers every crate; this pin names the COMPOSER's crate specifically so the guard cannot
    // be silently dissolved by allowlisting vd-connection-plane into MAY_NAME_MOTION for some
    // other reason: the composer's crate must ALSO never appear there.
    //
    // (Dev-dependency edges are exempt by the graph parser, deliberately: the crate's fixtures
    // build worlds; the shipped library cannot — the same posture as the SL4 sweep.)
    let graph = dependency_graph();
    let deps = &graph["vd-connection-plane"];
    assert!(
        !deps.contains("vd-physics"),
        "WINDOW-LANE §2.6.1 VIOLATION: vd-connection-plane (the composer's crate) carries a \
         NORMAL vd-physics dependency — the gateway could evaluate motion/worldgen on the \
         composition path. The composer folds attested statements only; keep vd-physics in \
         [dev-dependencies]."
    );
    assert!(
        !MAY_NAME_MOTION
            .iter()
            .any(|(name, _)| *name == "vd-connection-plane"),
        "WINDOW-LANE §2.6.1 VIOLATION: vd-connection-plane was allowlisted into MAY_NAME_MOTION \
         — the composer's crate may never hold a stated reason to name a motion."
    );
}

#[test]
fn the_dependency_law_holds_bins_to_node_to_sim_to_wire_to_core() {
    // The layering rule: core depends on nothing internal; wire only on core; sim on
    // wire+core; node on sim+wire+core. Lower layers never depend up.
    let graph = dependency_graph();
    let internal = |deps: &BTreeSet<String>| -> BTreeSet<String> {
        deps.iter()
            .filter(|d| d.starts_with("vd-"))
            .cloned()
            .collect()
    };
    // ★ THE SEED-SHAPED PATH'S THREE LAYERS (the voxel foundation, slice 5, ruling V9 S5-1; ruling F7,
    // `owner_decisions_2026-09-12_frozen_patches.md`, which made the recipe integer-only and put its
    // kernels in their own crate). `vd-recipe` is THE ROOT now: the fenced integer word, the two-word
    // product, the root and the reciprocals, the bend, the noise and the octave sum — the crate that is
    // compiled for the server's CPU, the client's CPU AND (slice 8's GPU steps) the client's GPU, so it
    // may depend on nothing. `vd-seed` is the LEAF above it: the hash, the digest, the face bend and
    // the ladder. `vd-terrain` is THE ONE GENERATOR above both, and on nothing else, so a client on
    // another engine links the generator, the leaf, the kernels and serde's derives.
    assert!(
        internal(&graph["vd-recipe"]).is_empty(),
        "vd-recipe is the root: it depends on no workspace crate (ruling F7: one source, two targets)"
    );
    assert_eq!(
        internal(&graph["vd-seed"]),
        BTreeSet::from(["vd-recipe".to_owned()]),
        "vd-seed depends only on the recipe's kernels (ruling F7: ONE hash, ONE bend)"
    );
    assert_eq!(
        internal(&graph["vd-core"]),
        BTreeSet::from(["vd-seed".to_owned()]),
        "vd-core depends only on the leaf"
    );
    assert_eq!(
        internal(&graph["vd-terrain"]),
        BTreeSet::from(["vd-recipe".to_owned(), "vd-seed".to_owned()]),
        "vd-terrain depends only on the leaf and the kernels (SL10: one crate, two hosts, no engine \
         edge; ruling F7: the kernels are the integer recipe)"
    );
    // The seed-shaped path's WHOLE dependency set, workspace and external: the leaf links serde's
    // derives and nothing else; the generator links no external crate at all — no float library, no
    // I/O, no motion.
    let external = |name: &str| -> BTreeSet<String> {
        graph[name]
            .iter()
            .filter(|d| !d.starts_with("vd-"))
            .cloned()
            .collect()
    };
    assert_eq!(
        external("vd-seed"),
        BTreeSet::from(["serde".to_owned()]),
        "vd-seed links serde's derives and nothing else"
    );
    assert!(
        external("vd-terrain").is_empty(),
        "vd-terrain links no external crate: {:?}",
        external("vd-terrain")
    );
    assert!(
        external("vd-recipe").is_empty(),
        "vd-recipe links no external crate — a GPU compilation of it can reach nothing: {:?}",
        external("vd-recipe")
    );
    // ★ THE CLIENT LINKS THE RECIPE AND NO MOTION (slice 7, S7-1): `vd-terrain` and `vd-seed` are
    // normal dependencies of `vd-client`; `vd-physics` (the forest, the orbits — SL4) is not, and
    // never may be: the shipped client must not hold the code that moves the moon.
    assert!(
        graph["vd-client"].contains("vd-terrain"),
        "the client links the one generator"
    );
    assert!(
        graph["vd-client"].contains("vd-seed"),
        "the client links the leaf"
    );
    assert!(
        !graph["vd-client"].contains("vd-physics"),
        "the shipped client never links a motion crate (SL4; slice 7)"
    );
    for float_crate in ["glam", "libm", "noise", "nalgebra", "rapier3d"] {
        assert!(
            !graph["vd-terrain"].contains(float_crate)
                && !graph["vd-seed"].contains(float_crate)
                && !graph["vd-recipe"].contains(float_crate),
            "SL10 clause 4: the seed-shaped path must not link {float_crate} — its arithmetic is \
             outside the fence"
        );
    }
    assert_eq!(
        internal(&graph["vd-wire"]),
        BTreeSet::from(["vd-core".to_owned()]),
        "vd-wire depends only on core"
    );
    let sim = internal(&graph["vd-sim"]);
    assert!(sim.contains("vd-core") && sim.contains("vd-wire"));
    assert!(
        !sim.contains("vd-node") && !sim.contains("vd-connection-plane"),
        "vd-sim never depends UP the stack"
    );
    // The motion crate sits beside wire: on core, and on nothing else internal (SL4's producer half —
    // physics may not reach into the machinery it produces placements for).
    assert_eq!(
        internal(&graph["vd-physics"]),
        BTreeSet::from(["vd-core".to_owned()]),
        "vd-physics depends only on core"
    );
}
