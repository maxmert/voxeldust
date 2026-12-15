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
        "the scenario library builds THE world's fixtures; a test-only crate nothing ships or depends on",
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
        "    dot.walker.hands_over = true;\n",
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
