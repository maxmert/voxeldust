//! THE shard binary (HR3: one binary; shard types are `ShardProfile` configs —
//! P1 runs the stub profile). A thin shell: config → mesh → build_app → register
//! → tick loop. All logic lives in the tested libs.

use vd_io_prod::runtime::{EnvConfig, TickPacer};
use vd_io_prod::trust::ClusterTrust;
use vd_node::app::{NodeConfig, build_app};
use vd_node::follower::{FollowerState, register_clock_follower};
use vd_sim::capability::NodeKind;
use vd_sim::stub::{RealmAuthority, RealmConfirmedAt, StubConfig, register_stub_shard};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    vd_bins::init_tracing();
    let env = EnvConfig::from_process_env();
    // ★ F8-14b (the step 1 plan's §3.116 item 3 (c)): THE FIRST STEP OF A LAUNCHED SHARD. Its number stands in its own
    // file before anything slow, so an orchestrator that dies in this moment finds the shard again. A shard that nobody
    // launched has no such file.
    let launched = vd_bins::parse_bool_env(&env, vd_bins::launched::LAUNCHED_KEY)?;
    let own_file = vd_bins::launched::OwnFile::take(launched)?;
    let local = env.node_id("VD_NODE_ID")?;
    // Cloud-ready k3d Slice 2: the footgun preflight + resolved D-3, BEFORE `boot_mesh_and_replay` (the
    // preflight must veto a manual incarnation / ephemeral escape before that resolves the durable M3 boot-
    // counter). The shard holds no auth key ⇒ dev_pubkey = None.
    // Stringify so a cloud footgun/incoherence prints its actionable Display guidance in `kubectl logs`.
    let d3 = vd_bins::resolve_node_d3(&env, vd_io_prod::boot::NodeRole::Shard, None)
        .map_err(|e| e.to_string())?;
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()?;
    let trust = ClusterTrust::from_der_dir(std::path::Path::new(&env.string("VD_TRUST_DIR")?))?;
    // GW-1 §6.3: fail LOUD at boot if the snapshot budget exceeds the conservative datagram floor — a
    // misconfiguration must never become a silent runtime drop. Checked BEFORE the mesh/replay so the loud
    // guard is instantaneous (never after a bounded boot-replay fence).
    let snapshot_budget: usize = env.parse("VD_SNAPSHOT_BUDGET")?;
    assert!(
        snapshot_budget <= vd_wire::channels::CONSERVATIVE_DATAGRAM_BUDGET,
        "VD_SNAPSHOT_BUDGET {snapshot_budget} exceeds the conservative datagram floor {}",
        vd_wire::channels::CONSERVATIVE_DATAGRAM_BUDGET
    );
    // R-6d3b-2b: the ONE shared boot sequence — resolve incarnation once, open+wrap the durable outbox, spawn
    // the mesh WITH the sink (durable-before-send gate LIVE), replay retained rows BEFORE build_app. `control`
    // (Arc-wrapped below for the auto-resolver) + `runtime` stay bound for the whole tick loop (dropping either
    // tears down the endpoint / peer-writers).
    let (transport, control) =
        vd_bins::boot_mesh_and_replay(&env, runtime.handle(), &trust, d3.link_idle)?;
    // RLM Step 5a: the shard's OWN lineage coord + its DERIVED ShardProfile, resolved BEFORE build_app.
    // `VD_OWN_COORD` (the real spawner's UN-collapsed RealmPath, Step 5c) preserves a Galaxy/Universe level
    // that `RealmId` would collapse — so a Galaxy shard keeps `signal_relay` (uncorners P9 Signals). ABSENT
    // ⇒ the root coord from VD_REALM_KIND/SEED (byte-identical for every existing rig until 5c emits
    // VD_OWN_COORD). The profile is DERIVED from the coord (HR3: the ONE kind→profile match lives in
    // `profile_kind`, never a feature/reconciler branch). The `StubShard → Shard(profile)` swap is
    // CAPABILITY-INERT at P1–P3 (no system reads the profile caps yet) — proven byte-identical for every
    // `ProfileKind` by the vd-node 5a inertness gate.
    let declared_coord = match env.string("VD_OWN_COORD").ok().filter(|s| !s.is_empty()) {
        Some(s) => Some(
            vd_core::realm_coord::RealmCoord::from_path(
                vd_core::realm_path::RealmPath::from_env_string(&s).map_err(|e| e.to_string())?,
            )
            .ok_or("VD_OWN_COORD is an empty lineage — refusing to boot")?,
        ),
        None => None,
    };
    // ★ THE LINEAGE DECIDES WHICH REALM THIS IS, WHEN THERE IS ONE (2026-09-01).
    //
    // This used to read a KIND WORD and a 64-BIT SEED, and only afterwards look at the full lineage
    // travelling beside them. Two things were wrong with that order:
    //
    //   - the word list REFUSED "ship" by name, so a shard could never boot for one, and the refusal
    //     said so: "Ship realms key on an entity id and are never booted as a realm-shard";
    //   - a ship's name is 128 bits and that seed is 64, so a ship's identity could not have survived
    //     the trip even if the word had been allowed.
    //
    // The lineage carries the whole name losslessly and already arrives first. Reading it first REMOVES
    // a test of realm kind from the boot path rather than adding one (HR3), and it is why a built realm
    // needs no new boot code at all.
    //
    // The pair remains the FALLBACK, for a hand-launched shard that states no lineage. Every existing
    // rig sets exactly one of the two, so no cluster changes shape.
    let own_realm = match &declared_coord {
        Some(coord) => coord.lowered(),
        None => {
            let realm_seed: u64 = env.parse("VD_REALM_SEED")?;
            let realm_kind = env.string("VD_REALM_KIND").unwrap_or_default();
            vd_bins::realm_from_kind_seed(&realm_kind, realm_seed)?
        }
    };
    // ★ WHAT THIS REALM REMEMBERS (D-MOVE-2). Opened once the realm is KNOWN, because a realm names
    // its own file — and before the world is built, because what people built here is part of the world
    // this shard must hold.
    //
    // A file whose label names a different world refuses the boot here, before anything reads a row
    // from it: the rows carry no field names, so a wrong file decodes without complaint.
    //
    // ABSENT ⇒ no store, which is exactly what every shard has had until now.
    let realm_store = vd_bins::open_realm_store(&env, own_realm)?;
    let (stored_berths, stored_body) = match &realm_store {
        Some(store) => vd_bins::read_realm_store(store)?,
        None => (Vec::new(), None),
    };
    if realm_store.is_some() {
        tracing::info!(
            berths = stored_berths.len(),
            has_body = stored_body.is_some(),
            "this realm remembered what people built here",
        );
    }

    // The profile depends only on the LEAF level's kind, which is the same whether the lineage was declared
    // or is about to be derived below (both end at `own_realm`), so it can be settled here — before the
    // forest exists — without prejudging the chain above it.
    let profile = vd_sim::capability::profile_for(
        declared_coord
            .clone()
            .unwrap_or_else(|| vd_sim::stub::StubConfig::root_coord(own_realm))
            .profile_kind(),
    )
    .map_err(|e| e.to_string())?;
    let mut node = build_app(
        NodeConfig {
            node_id: local,
            kind: NodeKind::Shard(profile),
        },
        transport,
    );
    let (world, schedule) = node.parts_mut();
    let clock = vd_bins::clock_bounds(&env, env.parse("VD_TICK_HZ")?)?;
    register_clock_follower(world, schedule, env.node_id("VD_ORCH")?, clock);
    // D-3 Slice 5: the proactive self-fence cadence is a NODE-side knob the orchestrator never sees, so
    // its split-brain-safety (armed ⇒ a confirmation channel exists AND the grace spans >= 2 recheck
    // cycles, so a healthy holder never self-fences between on-time replies) is validated HERE at boot —
    // loud, never a silent mass-self-fence of healthy shards.
    // Cloud-ready k3d Slice 2: the node D-3 config comes from the shared resolver (footgun preflight +
    // derived-or-inert D-3, run at the top before `boot_mesh_and_replay`). `d3.node_recheck` /
    // `d3.node_self_fence_grace` REPLACE the old direct env reads + the inline `validate_self_fence_cadence`
    // (which now runs inside `resolve_d3`). In DevTest these are the inert 0/0 (byte-identical to before).
    let realm_recheck_interval: u64 = d3.node_recheck;
    let self_fence_grace_ticks: u64 = d3.node_self_fence_grace;
    // S4b (cloud manifest guard): VD_TICK_DT and VD_TICK_HZ are INDEPENDENT env vars; a cloud ConfigMap that
    // retunes one but not the other would silently integrate the avatar's motion at the wrong step (no crash).
    // The compile-time TICK-PAIR assert guards only the DEV const — cross-check the env-supplied pair here.
    let tick_hz: u32 = env.parse("VD_TICK_HZ")?;
    let tick_dt: f64 = env.parse("VD_TICK_DT")?;
    let move_speed: f64 = env.parse("VD_SPEED")?;
    // The realm's SUBJECTIVE time factor (D-45(a)): dilates OCCUPANT movement inside this realm (never the
    // celestial orbit). `VD_REALM_TIME_MULTIPLIER` override / `VD_TIME_MULTIPLIER` global / 1.0 default.
    let time_multiplier = vd_bins::resolve_time_multiplier(&env)?;
    vd_bins::validate_tick_pair(tick_hz, tick_dt)?;
    // NODE-PER-REALM (task #149): a realm-shard hosts EXACTLY ONE realm. `own_realm` (its `RealmId`),
    // `own_coord` (its un-collapsed lineage), and its derived `ShardProfile` were all resolved ABOVE (before
    // build_app) from `VD_OWN_COORD` or, absent it, `VD_REALM_KIND`/`VD_REALM_SEED` (ABSENT/empty ⇒
    // `System(seed)` — the pre-NODE-PER-REALM default, so every legacy shard boot stays byte-identical).
    // CO-HOSTING (`VD_HELD_REALMS`): a shard may host its own realm PLUS deeper CHILD realms it co-hosts.
    // NO launcher produces it since the co-hosting shapes retired into NODE-PER-REALM (D-WORLD-6 — the
    // parse keeps unit coverage so it cannot rot silently). ABSENT ⇒ single-realm ({own realm} — the
    // byte-identical default: each shard holds exactly its own realm). A malformed value fails LOUD at boot
    // (a co-hosting misconfig must never silently degrade to single-realm and re-open the orphan gap). The
    // own realm is always included.
    let held_realms =
        vd_bins::parse_held_realms(&env.string("VD_HELD_REALMS").unwrap_or_default(), own_realm)?;
    // `VD_UNIVERSE_SEED` (default 0) is the ONE seed every shard shares — read ONCE here (reused for the
    // frame lookup below AND the seed-neighbourhood plant further down).
    let universe_seed: u64 = env.parse_or("VD_UNIVERSE_SEED", vd_physics::worldgen::HOME_SEED)?;
    // The containment forest + the moving-child roster, from the ONE world (SL5). There is no scale to
    // resolve: this shard and its gateway build the same universe because there is only one, and the
    // interest band is measured against the speed this cluster actually flies at and the tick it
    // actually runs.
    // ★ THE LINEAGE THIS SHARD'S PARENT SENT IT (owner ruling 2026-08-30). A spawn demand carries a
    // `RealmCoord`, which names every ancestor by kind and seed, and the launcher hands it on as
    // `VD_OWN_COORD`. Without it a shard below a star system cannot build the world it is the centre
    // of: a planet's identifier is a one-way hash of its system's, and a player-built apartment is
    // not in the seed at all — the generator emits no station and no area.
    //
    // Empty when nothing was declared, which is the shape a galaxy or star-system shard boots with:
    // the layer already names those, so the lineage adds nothing and the rows are unchanged.
    let boot_lineage: std::collections::BTreeSet<vd_core::pose::RealmId> = declared_coord
        .as_ref()
        .map(|c| c.lineage_realms().into_iter().collect())
        .unwrap_or_default();
    // ★ ONE SUBTREE BUILD FOR ALL THREE ANSWERS (2026-08-30). The regions, the mover roster and the
    // marker draws all come from the same fold. This boot used to fold its subtree TWICE — once here
    // and once for the draws further down — and each fold builds the star-system layer, 233 222
    // bodies on THE world. A shard's boot is what a player waits through at login.
    // ★ THE WORLD, PLUS WHAT PEOPLE BUILT HERE (D-MOVE-2). The berths this realm authored are lowered
    // by the SAME code every generated body goes through, and appended last — so a realm with nothing
    // built gets a byte-identical world, which the physics crate's own gate asserts (SL5).
    //
    // Every berth in this realm's own file was authored BY this realm, so its parent is this realm.
    // That is what makes the parent the only writer (SL1): a berth is a parent's own past authorship,
    // kept between runs, and it can name no other parent because no other parent could have written it.
    let boot_berths: Vec<_> = stored_berths.iter().map(|b| (own_realm, *b)).collect();
    // ★ MY OWN ROW, WHEN THE SEED DID NOT MAKE ME (owner ruling 2026-09-01). A built realm's berth
    // lives in its PARENT's file, which a sealed shard may not read (HR1), so nothing plants a row for
    // it and the guard below refuses — MEASURED live: a ship shard read its own body, found no row for
    // itself, and stopped. Its own body row carries the two things the row needs (its bound and its
    // look); the NAMES of the realms round it come off the lineage the spawn already sent (★ all of them, the root first:
    // the seed made no carrier, so the row of a ship in a carrier stands in the star system round both; F8-16c, rule
    // B-14). The third field — where it
    // sits inside its parent — is deliberately not supplied and never learnt (SL1 clauses 3-5).
    //
    // `None` when this realm has no body of its own, which is every seed realm: the generator already
    // placed it, so this adds nothing and its world stays byte-identical.
    let declared_chain = declared_coord
        .as_ref()
        .map(vd_core::realm_coord::RealmCoord::lineage_realms)
        .unwrap_or_default();
    let own_row = stored_body
        .as_ref()
        .zip(declared_chain.split_last())
        .map(|(body, (_, round_it))| (round_it, body.bound, body.look));
    let (seed_regions, moving, boot_lit) = vd_bins::boot_world_built(
        universe_seed,
        &held_realms,
        own_realm,
        move_speed * time_multiplier,
        tick_dt,
        &boot_lineage,
        &boot_berths,
        own_row,
    );
    // ★ A REALM DERIVES NO CHARTER OF ITS OWN (ruling B140): what its body IS and how it moves is its PARENT's statement,
    // told to it (`PlacementTold`) and held in `ToldCharter`; its body, its surface and its first solve start the tick it
    // lands (below, in the loop).

    // ★ A SHARD MUST BE ABLE TO PLACE ITSELF, AND IT MUST SAY SO CLEARLY WHEN IT CANNOT
    // (owner ruling 2026-08-30). A realm the star-system LAYER names — the universe, the galaxy, a
    // star system — builds its own world from the seed alone. A realm BELOW one cannot: a planet's
    // identifier is a one-way hash of its system's, and a player-built station or area is not in the
    // seed at all, so no search will ever produce it. Its parent must name it, which a spawn demand
    // already does — it carries a full `RealmCoord`, handed on as `VD_OWN_COORD`.
    //
    // Without that, the next guard down refuses with "the forest has 0 ambient roots", which is true
    // and explains nothing. This says what is actually missing and how to supply it.
    if !seed_regions.iter().any(|r| r.realm == own_realm) {
        return Err(format!(
            "a shard hosting {own_realm:?} built no world containing it. A realm below a star \
             system cannot place itself — its parent must name it. Set VD_OWN_COORD to the \
             realm's full lineage (the spawn path does this automatically); a hand-launched \
             deep shard must supply it. Declared lineage: {}",
            if boot_lineage.is_empty() {
                "none".to_owned()
            } else {
                format!("{boot_lineage:?}")
            }
        )
        .into());
    }
    // The shard's LOCAL authority frame = its realm's canonical frame from the seed forest (NODE-PER-REALM:
    // a Planet shard is `PlanetCentered`, a Station `StationLocal`, an Area `AreaLocal{planet,area}` — an Area
    // REQUIRES its Planet parent, which the forest region carries). Looked up from `seed_regions` — the
    // SAME scale-built forest the containment detector uses — so the frame + parent are the SAME
    // deterministic worldgen fact the detector + the arrival placement (`place_arriving_pose`) use, never a per-kind inline (a
    // `System(seed)` shard resolves to `SystemSpace{seed}`, byte-identical to the old hardcoded frame, on
    // both scales). If the realm is absent from the forest (an unknown seed) fall back to its parentless
    // canonical frame (an Area then has no frame — rejected LOUD, never a silent wrong frame).
    let own_frame = seed_regions
        .iter()
        .find(|r| r.realm == own_realm)
        .map(|r| r.frame)
        .or_else(|| vd_core::pose::frame_for_realm(own_realm, None))
        .ok_or_else(|| {
            format!(
                "realm {own_realm} has no canonical frame (an Area realm needs a Planet parent, absent from \
                 the seed forest for this seed) — refusing to boot"
            )
        })?;
    let hosted_realm = own_realm;
    // C-6b — the SEED-DERIVED containment boot (task #135). The shard computes its realm-region
    // NEIGHBOURHOOD closed-form from the shared universe seed (`realm_neighbourhood_for`: own realm +
    // ancestor chain to the ambient root + owned children — NEVER siblings, HR1 replicated-by-construction,
    // no inter-shard bytes) and plants it, so the containment detector is LIVE from boot (no longer inert).
    // `universe_seed` was read once above; a per-shard forest that fails `guard_regions_nest` (two roots, a
    // dangling parent, a cycle, a child that escapes its parent) is a CODE bug in the generator — fail LOUD
    // at boot. There is NO count clause: a parent's child count is unbounded (SL9), so a galaxy naming a
    // hundred and fifty thousand star systems boots exactly like a planet naming one moon
    // (Display carries the actionable guidance for `kubectl logs`), never a silent detector no-op.
    // There is NO boundary-file override any more (SL5): the authored playground forest a shard could once
    // load in place of THE world let a cluster simulate geometry the world does not contain, and the gates
    // that leaned on it proved nothing about the game as shipped. THE world's own shells are the only
    // crossing boundaries a shard ever arms.
    let regions = seed_regions;
    // ★ THE FIRST SOLVE'S CORES (ruling B64): `VD_SOLVE_CORES` threads for the solve's steps, or — unset — HALF the
    // host's cores (the share the client's terrain workers take, ruling B20), at least one. The artifact is the same
    // bytes on any number.
    let solve_cores =
        vd_terrain::par::Cores(env.parse::<usize>("VD_SOLVE_CORES").unwrap_or_else(|_| {
            std::thread::available_parallelism().map_or(1, |n| (n.get() / 2).max(1))
        }));
    // ★ THE BODY, THE SURFACE AND THE FIRST SOLVE WAIT FOR THE TOLD CHARTER (ruling B140). A realm states a surface iff
    // THE RECIPE DEFINES ITS BODY (its frame carries a seed and the ladder accepts its look radius) AND ITS CHARTER IS IN
    // HAND — and the charter is now its parent's, told: so all three start in the loop, the tick it lands
    // (`start_body`), never at boot. A hull, a station and a star system are told none and start none.
    let mut own_body: Option<vd_terrain::BodyDefinition> = None;
    let mut own_charter: Option<vd_core::look::BodyCharter> = None;
    let mut artifact_boot: Option<vd_bins::artifact_boot::ArtifactBoot> = None;
    // This line used to print the SCALE this shard booted, and reading it across a live cluster is
    // how the two-worlds defect was caught: the orchestrator said one thing and its gateway another.
    // There is no scale to print now. The seed is, because one world generated from one seed is
    // exactly what has to be true, and it is the thing worth being able to compare across processes.
    tracing::info!(
        count = regions.len(),
        realm = %hosted_realm,
        seed = universe_seed,
        // ★ THE UNIT THIS PROCESS COUNTS POSITIONS IN, stated at boot (slice S3, Q1 condition 3).
        // A node refused for a unit mismatch is refused by the TRANSPORT, which reports a bare
        // "no application protocol" — no field, no value, no unit. This line and the admin view
        // are the only places an operator can read the two numbers and see which side is behind.
        coordinate_unit = %vd_wire::admin::coordinate_unit_tag(vd_bins::world_generation()),
        "planting the containment forest for THE world — the re-home detector is LIVE",
    );
    // THE SHARD'S LINEAGE, and where it comes from. `VD_OWN_COORD` when the launcher set one (the demand
    // spawner does); otherwise DERIVED from the very forest just planted, by walking the parent pointers of
    // this shard's own region up to the ambient root.
    //
    // It used to fall back to a ROOT-SHAPED coord — a one-level lineage claiming this realm has no parent —
    // and every shipped launcher takes that path, so every statically launched shard has been running with
    // a lineage that says it is the Universe. That is not a harmless label: leaving a realm now reads the
    // shard's own lineage to decide who to hand the occupant to, so a shard that believes it is a root
    // hands people to the ambient root instead of to the star system twenty metres away. (`outward_dest`
    // has been papering over exactly this by consulting the region row when the coord had nothing; with the
    // lineage derived from the same forest, the two sources agree by construction rather than by luck.)
    //
    // Deriving beats demanding an env var: the forest is the one source of truth about who contains whom,
    // and a lineage handed in separately can drift from it — which is precisely what the fence below
    // refuses. A realm absent from its own forest keeps the root shape, and the fence then has nothing to
    // object to (nothing claims it has a parent).
    let own_coord = match declared_coord {
        Some(declared) => declared,
        None => vd_core::worldgen::coord_of_realm(&regions, own_realm)
            .unwrap_or_else(|| vd_sim::stub::StubConfig::root_coord(own_realm)),
    };
    // THE LINEAGE FENCE — the owner's rule: we cannot boot a realm without its parents all the way to the
    // root. A shard whose world gives it a parent while its lineage claims none would MISROUTE every
    // occupant that leaves it, silently, with nothing crashing; refusing to start beats that. Reachable
    // only via an explicitly declared `VD_OWN_COORD` that disagrees with the forest, since a derived
    // lineage cannot disagree with the forest it was derived from.
    vd_core::geometry::guard_lineage_reaches_root(
        &regions,
        own_realm,
        own_coord.parent().map(|p| p.lowered()),
    )
    .map_err(|e| format!("{e} — refusing to boot"))?;
    // How long this shard keeps speaking for an occupant it has handed away — counting itself occupied,
    // so its one-bit ChildLive heartbeat keeps beating (no pose crosses; the per-occupant position
    // up-relay is DELETED, Step 5 slice D) — when the take-over never lands. Handed down by the
    // orchestrator that launched it, because only there are both budgets it depends on in scope: how long
    // a hand-off may take, and how fast a realm can be reclaimed. ABSENT ⇒ 0 ⇒ the shard lets go the
    // instant it is told to, exactly as before. Logged so a real run SHOWS which of the two it is running.
    let handoff_hold_ttl_ticks: u32 = env.parse_or("VD_HANDOFF_HOLD_TICKS", 0)?;
    tracing::info!(
        ticks = handoff_hold_ttl_ticks,
        armed = handoff_hold_ttl_ticks != 0,
        "hand-off hold budget resolved — how long this shard speaks for an occupant it has handed away",
    );
    // D-WORLD-2 cure — the crossing-request ttl + re-drive budget, handed down by the launcher
    // (`crossing_redrive_env`: derived from the deployment's SAGA deadlines, the only place both
    // budgets are in scope — a shard re-deriving from a default it happens to know would be guessing).
    // ABSENT ⇒ 0 ⇒ disarmed, exactly the pre-cure posture: an unresolved-dest crossing then strands
    // its entity's latch forever, which is why every shipped launcher sets the pair. Logged so a real
    // run SHOWS which posture it is flying.
    let request_ttl_ticks: u32 = env.parse_or("VD_CROSSING_TTL_TICKS", 0)?;
    let crossing_redrive_budget: u32 = env.parse_or("VD_CROSSING_REDRIVE_BUDGET", 0)?;
    // ★ Slice 2's part 2d — the rows' life W (`crossing_redrive_env`): how long this shard keeps a hand-over's rows, and
    // how long a placing step waits for its head and a crossing for its dot. ABSENT ⇒ 0 ⇒ disarmed: each of them then
    // stays for ever.
    let rows_life_ticks: u32 = env.parse_or("VD_ROWS_LIFE_TICKS", 0)?;
    // ★ PH52 — the dwell T of a thing at rest (the step 1 plan's §3.83 item 8): DERIVED from the rows' life and the
    // tick, never a literal; disarmed (0) where the rows' life is.
    let dormant_after_ticks =
        vd_sim::stub::rest_rows::derive_dormant_after_ticks(rows_life_ticks, tick_dt);
    tracing::info!(
        ttl = request_ttl_ticks,
        budget = crossing_redrive_budget,
        rows_life = rows_life_ticks,
        dormant_after = dormant_after_ticks,
        armed = request_ttl_ticks != 0,
        "crossing re-drive posture resolved — how a strand-latched crossing self-heals (D-WORLD-2)",
    );
    // Step 5 slice B — THE HOLD IS MANDATORY ON AN AoI-ARMED SHARD (the boot fence, like the lineage
    // fence above): armed interest bands mean live hand-offs, and a hand-off ledger with a zero
    // budget lets a source fall silent about a departing occupant while its parent still counts on
    // it — the exact gap the ledger closes. Every launcher of an armed world must state the budget
    // (the demand orchestrator derives it in `handoff_hold_anchor`); refusing to boot beats running
    // half a ledger. Walk/static worlds carry inert bands and boot exactly as before.
    if regions.iter().any(|r| r.aoi.spin_up_r_m() > 0.0) && handoff_hold_ttl_ticks == 0 {
        return Err(format!(
            "this world arms the interest bands (demand scale) on realm {own_realm} but \
             VD_HANDOFF_HOLD_TICKS is 0/unset — an AoI-armed shard must carry the hand-off hold \
             budget its launcher derives (see vd_bins::handoff_hold_anchor) — refusing to boot"
        )
        .into());
    }
    // ★ D10 (ruling PH48) and F8-4 (ruling PH63; the step 1 plan's §3.60 item 2.1 and §3.93): this life's draw, from
    // the operating system's own random source, before the shard adopts or mints anything; its adopt ids and its
    // players' ids never repeat an earlier life's. A boot that cannot draw refuses to boot (no default number).
    let life = vd_sim::io::LifeDraw(
        vd_sim::io::Entropy::draw_u64(&mut vd_io_prod::entropy::OsEntropy).ok_or(
            "the operating system's random source gave no draw for this life's ids — refusing to boot",
        )?,
    );
    register_stub_shard(
        world,
        schedule,
        StubConfig {
            realm: own_realm,
            // RLM Step 5a: the shard's REAL lineage coord (resolved above from `VD_OWN_COORD`, or the root
            // coord from VD_REALM_KIND/SEED when absent). Byte-identical to the old `root_coord(own_realm)`
            // for every existing rig (they set no `VD_OWN_COORD`); the spawner (5c) feeds the full lineage so
            // `evaluate_realm_aoi` can name this shard's TRUE children, not just root-level ones.
            own_coord: own_coord.clone(),
            // RLM 5f: the measured process-boot p99 (ticks) feeds `evaluate_realm_aoi`'s PREDICTIVE spin-up
            // horizon (a child is demanded `boot_ticks_p99*dt` before an occupant reaches it, so its shard is
            // warm on arrival). Default 0 ⇒ no look-ahead (byte-identical); 5f-4 bakes the measured value.
            boot_ticks_p99: env.parse_or("VD_BOOT_TICKS_P99", 0)?,
            held_realms: held_realms.clone(),
            frame: own_frame,
            move_speed_mps: move_speed,
            // ★ THE LOGIN SUIT (the physics track's S1.6, ruling B145): the EVA suit each new occupant wears here.
            login_suit: vd_core::occupant::EVA_SUIT,
            tick_dt_s: tick_dt,
            time_multiplier,
            orchestrator: env.node_id("VD_ORCH")?,
            mint_seed: env.parse("VD_MINT_SEED")?,
            // Bounded in production: the input-conservation log is a metrics ring,
            // not an unbounded audit trail (SCALE-3).
            input_log_capacity: env.parse("VD_INPUT_LOG_CAP")?,
            // How often to re-read the realm head to observe a lost lease (FENCE-1/5/8) — ALSO the
            // round-trip that re-arms RealmConfirmedAt for the proactive self-fence (D-3 Slice 5).
            realm_recheck_interval,
            // D-3 lease-renewal heartbeat cadence (the holder's local copy of the orchestrator's
            // lease_renew_interval_ticks). INERT (0 = no heartbeat) where D-3 is off.
            // ★ F8-16c (ruling PH83; the step 1 plan's §3.126, rule C-5): both times of a lease come from the one resolved set. Before,
            // this program read the key alone, so in the cloud profile, which states no key, no shard renewed a lease.
            lease_renew_interval_ticks: d3.directory.lease_renew_interval_ticks,
            lease_ttl_ticks: d3.directory.lease_ttl_ticks,
            // D-3 Slice 5 proactive self-fence grace (the holder's local copy of self_fence_grace_ticks).
            // Defaults INERT (0). The grace-vs-ttl ordering is validated orchestrator-side; the
            // grace-vs-recheck cadence (the no-mass-fence guard) is validated above at this node's boot.
            self_fence_grace_ticks,
            // ★ F7-6 (ruling PH71; the step 1 plan's §3.101 item 3 (a)): the holder's local copy of the reassign
            // deadline's term past a lease's expiry, from the same resolved D-3 set (0 where D-3 is inert).
            max_self_fence_grace_ticks: d3.directory.max_self_fence_grace_ticks,
            // Per-datagram snapshot budget — partitioned so none exceeds the MTU (GW-1).
            snapshot_datagram_budget: snapshot_budget,
            // Slice 3e — the geometric transfer-trigger tuning. INERT in production through P3 (the
            // trigger's `RealmBoundaries` registry is empty ⇒ `evaluate_realm_boundaries` early-returns,
            // behaviour-identical); the tuning is validated at `register_stub_shard` regardless.
            boundary: vd_core::geometry::BoundaryTuning::DEFAULT,
            // ★ THE SURFACE, THE SEA AND THE ARTIFACT WORD wait for the told charter (ruling B140): stated from the tick
            // the body starts (`start_body`), the sea and the artifact once the solve is in hand.
            surface: None,
            sea_mm: None,
            artifact: None,
            // D-WORLD-2 — the crossing-latch ttl + re-drive budget (resolved from the launcher-derived
            // env above): a delivered-but-unresolved crossing re-drives a bounded number of times, then
            // takes the LOCAL pre-CAS abort that clears the strand latch.
            request_ttl_ticks,
            crossing_redrive_budget,
            rows_life_ticks,
            dormant_after_ticks,
            handoff_hold_ttl_ticks,
            // THIS REALM'S OWN stored poses — realm-local, in this realm's frame. EMPTY at boot, and
            // deliberately so: the only pose store that exists today is a cluster-wide env var holding
            // UNIVERSE-ABSOLUTE positions, which is not something a realm can hold. The shard used to load
            // it anyway and "convert" by relabelling, planting a player stored above a planet next to that
            // planet's star. A login's position now arrives already converted, in `AttachSession`, from the
            // gateway — the only party that holds the whole forest and can therefore do the subtraction.
            // The P7 durable PER-REALM store fills this map, whose contents are realm-local by construction.
            spawn_poses: std::collections::BTreeMap::new(),
        },
        life,
    );

    // ★ WHAT THIS REALM IS (D-MOVE-2). A built hull states its own mass, its own area, its own drag and
    // its own engine rating — read from its own file, never from a constant in the source. A realm the
    // seed made holds nothing here and states nothing, which is right: a planet moves on rails its
    // parent already computes, and has nothing to declare.
    // ★ THE STORE STAYS OPEN (the ruler switch, slice 2). Until now the handle was dropped after the
    // boot read; an adopted hull's berth row is the first runtime write, and without it a restart
    // re-plants the hull under its OLD parent.
    if let Some(store) = realm_store {
        vd_bins::body_start::holds_its_store(world, store);
    }
    // ★ THE FINE WORK'S METER (send-ahead's first step): kept here after the work goes to the sim, read at each pace line.
    // The sources it measures are armed by `arm_sources` once the body has started and its solve is in hand.
    let mut fine_meter: Option<std::sync::Arc<vd_bins::fine_source::FineMeter>> = None;
    if let Some(body) = stored_body {
        *world.resource_mut::<vd_sim::stub::drive::OwnBody>() =
            vd_sim::stub::drive::OwnBody(Some(body));
        tracing::info!(
            mass_g = body.facts.mass_g,
            owner = %body.owner,
            "this realm is a built hull, and it knows what it is made of",
        );
    }
    // RLM 5f RG-2: a DEMAND-spawned shard (it carries the spawner's VD_INCARNATION_COOKIE) greets its booked
    // peers, so a gateway that no book told about this shard admits its words. A peer that has something to say
    // to it asks the orchestrator for its address. A STATIC shard carries no cookie ⇒ None ⇒ no greeting ⇒
    // byte-identical. Inserted via the still-live `world` borrow before the RealmRegions plant below.
    if let Some(presence) = vd_bins::resolve_presence(&env, tick_dt)? {
        world.insert_resource(presence);
    }
    // The BOOT FENCE (C-5): topology + WORST-INSTANT geometry validation BEFORE the infallible
    // `RealmRegions::new`, so a malformed forest fails LOUD here rather than degrading to the
    // detector's rootless no-op. The reach map is the boot's statement of how far each child's motion
    // can carry it — a mover judged at its APOAPSIS, a static child exactly at its authored offset
    // (the placement arc S4: the fence used to read a mover's zeroed centre and go size-only).
    // The reach roster derives from THE world for EVERY parent this neighbourhood names —
    // never from this shard's own `moving` subset, whose gaps judged a non-hosted mover at
    // its zeroed centre (the batch-review zero-reach hole; one forest, one verdict, on
    // every shard).
    let mut reaches = vd_bins::child_reaches(
        universe_seed,
        &held_realms,
        &boot_lineage,
        &regions,
        move_speed * time_multiplier,
        tick_dt,
    );
    // ★ A SHIP THAT FLEW IN NEVER CLOSES THE REALM THAT TOOK IT (F8-16c, rule B-14): this realm moves the children of its own
    // file by the pushes that they state, so nothing bounds where they are, and the fence judges the generator's bodies alone.
    reaches.extend(
        stored_berths
            .iter()
            .map(|berth| (berth.child, vd_core::geometry::ChildReach::Unbound)),
    );
    vd_core::geometry::guard_regions_nest(&regions, &reaches).map_err(|e| {
        format!("malformed realm-region forest for {hosted_realm}: {e} — refusing to boot")
    })?;
    // THE GENERATOR VISIBILITY CHECK (owner ruling 2026-08-15, items 5/10 + the re-solve addendum):
    // no body two or more levels deep may be visible from just outside its ancestor — the two-level
    // bound (SL3/SL7: a not-running realm is drawable ONLY as its parent's one-level placement
    // marker) turned into a boot refusal, the same fail-loud pattern as the nest fence above. THE
    // world satisfies it BY CONSTRUCTION (the shell solve `galaxy_shell_r_m`); a world whose numbers
    // stop satisfying it must never boot a shard that would owe unauthorable pixels.
    // THE LOOK HORIZON's boot fence (look_horizon.md §3.3.2/§3.3.4, slice 2 — replaces the
    // boolean two-level guard): MEASURE how many levels each body's picture must travel and
    // refuse a world whose climb exceeds what the look carrier can carry. A refusal is a
    // measurement; a wrong pixel is not (the owner's Q3 ruling: the arity stays 2 until the
    // near-real-scale re-solve measures otherwise).
    // ★ THE FENCES RUN OVER WHAT THIS SHARD PLANTS (foundation slice 5, 2026-09-06): the visibility
    // climb and the star bound over its own subtree — the ancestors, the held realms, their direct
    // children — never over the whole forest (3.5 million bodies, a 1.3 GB boot peak per shard, to
    // re-prove a property of the seed the world's own tests prove once).
    vd_physics::worldgen::guard_planted_subtree(
        universe_seed,
        &vd_bins::process_world_config(move_speed * time_multiplier, tick_dt),
        &held_realms,
        &boot_lineage,
        vd_wire::session_flow::LOOK_CARRIER_ARITY,
    )
    .map_err(|e| format!("THE world's planted subtree refused a fence: {e} — refusing to boot"))?;
    // THE STORAGE FENCE (real-scale addendum §A2.1 F1 / R3): the root must fit the FINE lattice's
    // sanitized domain with its headroom octave — the refusal is THE NAMED P10 TRIGGER (the day
    // the world outgrows the millimetre tier, the galaxy cell lattice is the cure). Prints the
    // measured occupancy/headroom so every boot log carries the budget.
    let budget = vd_physics::worldgen::guard_root_representable(&vd_bins::process_world_config(
        move_speed * time_multiplier,
        tick_dt,
    ))
    .map_err(|e| format!("{e} — refusing to boot"))?;
    tracing::info!(
        occupancy_pct = 100.0 * budget.occupancy,
        headroom = budget.headroom,
        "root storage budget: the FINE lattice holds THE world",
    );
    // THE 3-D SEPARATION FENCE (owner ruling Q-B — the ring's closed-form fence re-derived for
    // the seeded point set): every pair of seeded systems disjoint, judged at boot.
    vd_physics::worldgen::guard_seeded_systems_disjoint(
        universe_seed,
        &vd_bins::process_world_config(move_speed * time_multiplier, tick_dt),
    )
    .map_err(|e| format!("two seeded systems overlap: {e:?} — refusing to boot"))?;
    // THE WINDOW LANE's marker roster (Slice A, docs/design/window_lane.md §2.2/§2.8): per DIRECT
    // child this shard parents, the pre-encoded TAG_LUMA bag drawn from the child's own generation
    // stream — plumbed at BOOT the way the region forest and the motion roster are (the boot/config
    // path; the sim crate receives two plain scalars and keeps no vd-physics edge). Computed
    // BEFORE the forest is moved into the resource below. Empty wherever no direct child carries
    // a draw — such a child still states an extent-only point of light (look_horizon.md slice 1,
    // the presence floor), built by the sim through the one marker-bag codec.
    let child_luma = vd_bins::child_luma_from_draws(&regions, &held_realms, &boot_lit);
    // ★ THE CHARTERS THIS REALM STATES ABOUT ITS BODIED CHILDREN (ruling B140): what each child IS and how it moves, by
    // the one generator's laws — the parent's work — stated on the window lane and TOLD to each child. Computed from the
    // same subtree before the boot caches go; empty on a realm with no bodied child.
    let child_charters: std::collections::BTreeMap<vd_core::pose::RealmId, Vec<u8>> =
        vd_physics::worldgen::charters_of_children(
            universe_seed,
            &vd_bins::process_world_config(move_speed * time_multiplier, tick_dt),
            &held_realms,
            &boot_lineage,
            own_realm,
        )
        .into_iter()
        .map(|(child, charter)| (child, vd_core::look::charter_bag(&charter)))
        .collect();
    // ★ THIS REALM'S GRAVITY FIELD (rulings B143, PH16): its children only — each child body (a star system's star, its
    // planets, its moons) at the place this realm authors for it; never a mass of its own as a region of space. A body
    // adds its own pull when its charter is told (`body_start`). From the same subtree, before the boot caches go.
    // ★ AND THE BODIES THAT HOLD THE THINGS IN IT (F8-16b), from the same masses.
    let masses = vd_physics::worldgen::field_masses_of(
        universe_seed,
        &vd_bins::process_world_config(move_speed * time_multiplier, tick_dt),
        &held_realms,
        &boot_lineage,
        own_realm,
    );
    let own_field = vd_bins::field_of_parent(&masses, &moving);
    let own_bodies = vd_bins::bodies_of_parent(&masses, &moving);
    // This realm's own outline radius — the body it defines once its charter is told.
    let own_look_r = regions
        .iter()
        .find(|r| r.realm == own_realm)
        .and_then(|r| match r.look {
            Some(vd_core::geometry::Boundary::Shell { r }) => Some(r),
            _ => None,
        });
    // The world is planted; the boot caches have done their one job (slice 5).
    vd_physics::worldgen::release_boot_caches();
    let child_light = child_luma.clone();
    *node.world_mut().resource_mut::<vd_sim::stub::ChildLuma>() =
        vd_sim::stub::ChildLuma(child_luma);
    tracing::info!(
        children = child_charters.len(),
        "the charters this realm states about its bodied children"
    );
    *node
        .world_mut()
        .resource_mut::<vd_sim::stub::ChildCharters>() =
        vd_sim::stub::ChildCharters(child_charters);
    *node
        .world_mut()
        .resource_mut::<vd_sim::stub::drive::RealmField>() =
        vd_sim::stub::drive::RealmField(own_field);
    *node
        .world_mut()
        .resource_mut::<vd_sim::stub::drive::RealmBodies>() =
        vd_sim::stub::drive::RealmBodies(own_bodies);
    // The world every told statement names (a statement of another world is refused).
    *node
        .world_mut()
        .resource_mut::<vd_sim::stub::told::WorldTag>() =
        vd_sim::stub::told::WorldTag(vd_terrain::declared_world_tag(universe_seed));
    // THE SHARD FOLDS NO SKY (S11, owner ruling 2026-08-27 — "we're passing the Galaxy just once over
    // reliable lane"). This boot used to fold a catalogue from THIS shard's own forest and hand it to
    // the simulation. That made the sky a property of which shard you were subscribed to: a home star
    // system states ONE star, its own, and a player never draws their own star because they are inside
    // it. MEASURED on a dual cluster — the galaxy shard held 3, the client held 1, and drew 0.
    //
    // The GATEWAY folds it now, over the WHOLE world, and states it once. See the gateway boot.
    *node
        .world_mut()
        .resource_mut::<vd_sim::stub::RealmRegions>() = vd_sim::stub::RealmRegions::new(regions)
        // ★ THE ATTITUDES THIS REALM PARKED ITS BUILT CHILDREN IN (2026-09-27): each stored berth's
        // facing, so a parked hull's row and its first driven state start as it was parked.
        .with_berthed_facings(stored_berths.iter().map(|b| (b.child, b.facing)).collect())
        .with_moving_children(vd_physics::motion::motion_fns(moving))
        // THE CHILD INDEX (SL9). Naming the hosted realm is what lets the forest be split into "my own
        // direct children" (which a lookup can answer for) and "everything else" (always evaluated), so
        // the containment fold stops walking every child for every occupant on every tick. Without this
        // line the index is empty and the fold is the full scan — correct, and O(occupants × children),
        // which a galaxy naming a hundred and fifty thousand star systems cannot pay.
        // ★ THE REACH (2026-09-04): the children's light widens their bands and folds into this
        // realm's own reach — unless this realm draws that light itself: the galaxy, whose star
        // field the gateway ships once, lights every star system it holds. Stated BEFORE the own
        // realm is named, so the reach refreshes once (naming the realm is the refresh).
        .with_child_light(&child_light)
        .with_lights_children(own_realm == vd_core::worldgen::GALAXY)
        .with_own_realm(own_realm);
    // ★THROWAWAY (test instrument, owner-ordered 2026-08-20): `VD_TEST_OVERDRIVE` multiplies the
    // CRUISE ceiling only, so a tester crosses the world quickly. It touches neither the world, the
    // geometry solve, nor the approach governor that keeps boundary crossings safe — see
    // `RealmRegions::set_cruise_overdrive`. Default 1.0 IS the law, so an unset variable is inert.
    let overdrive = node
        .world_mut()
        .resource_mut::<vd_sim::stub::RealmRegions>()
        .set_cruise_overdrive(env.parse_or("VD_TEST_OVERDRIVE", 1.0_f64)?);
    tracing::info!(overdrive, "cruise overdrive (1 = the law)");
    let mut pacer = TickPacer::new(tick_hz);
    // Cloud-ready k3d Slice 3: the k8s probe surface. A lock-free health cell the tick loop publishes (its
    // heartbeat + THIS shard's readiness) and the /healthz+/readyz HTTP task reads. Slice 1: the SIGTERM flag
    // — now the with-health variant, so the shutdown EDGE de-routes (NotReady) instantly + marks `draining`
    // (keeps /healthz LIVE through the drain, never a SIGKILL mid-fsync). The probe server binds iff
    // VD_PROBE_ADDR is set (the in-process rigs stay byte-identical until they opt in).
    let health = vd_io_prod::probe::new_health_cell();
    let shutdown_linger = vd_bins::resolve_shutdown_linger(&env)?;
    // ★ F8-14b: a launched shard also writes "closing" into its own file at that edge, so the launcher leaves it the time
    // to close its store.
    let shutdown =
        vd_bins::install_shutdown_flag_and_say(runtime.handle(), health.clone(), move || {
            own_file.say_closing();
        });
    if let Some((probe_addr, probe_tuning)) = vd_bins::resolve_probe(&env)? {
        vd_bins::spawn_probe_server(
            runtime.handle(),
            probe_addr,
            std::sync::Arc::new(vd_io_prod::probe::PublishedHealth::new(
                health.clone(),
                probe_tuning.stall_deadline(tick_hz),
            )),
            // RLM 5c: the realm spawner sets VD_INCARNATION_COOKIE (a real forked shard); ABSENT for the
            // in-process rigs (no /whoami mounted). Echoed verbatim on /whoami for the Step-5e pid-reuse
            // guard — we re-emit the exact string the parent minted (no decode/re-encode round-trip).
            env.string("VD_INCARNATION_COOKIE")
                .ok()
                .filter(|s| !s.is_empty()),
        );
    }
    // Cloud reschedule re-plumb: the peer-addr auto-resolver (the production caller of update_peer_addr) —
    // spawned iff VD_PEER_HOSTS is set (cloud deploy), a no-op in-process. Shares the tick loop's shutdown flag,
    // so it drains cleanly on SIGTERM. `control` stays bound (Arc) so the endpoint lives for the whole run.
    let control = std::sync::Arc::new(control);
    vd_bins::spawn_peer_resolver_if_configured(
        &env,
        runtime.handle(),
        std::sync::Arc::clone(&control),
        std::sync::Arc::clone(&shutdown),
    )?;
    // ★ THE TICK PACE, SAID ALOUD (2026-09-02). A shard that takes longer than its tick stamps its
    // statements sparsely, and a gateway ring that never sees a tick in common with its neighbours
    // folds nothing — with every refusal counter at zero. The galaxy shard walks 233,220 children
    // per tick today, and nothing reported how long that took. One line per pace window, the
    // slowest tick in it; a pace under one tick says nothing.
    let pace_window_ticks: u64 = (1.0 / tick_dt).round().max(1.0) as u64 * 5;
    let tick_budget = std::time::Duration::from_secs_f64(tick_dt);
    let mut slowest = std::time::Duration::ZERO;
    let mut pace_total = std::time::Duration::ZERO;
    let mut pace_ticks: u64 = 0;
    let pace_window_wall = tick_budget * u32::try_from(pace_window_ticks).unwrap_or(u32::MAX);
    let mut pace_started = std::time::Instant::now();
    let mut fine_tiles_sent_before = 0u64;
    // ★ THE GROUND THAT COMES (the track's decision after PH22): a realm that draws itself in a body's frame holds its
    // ground as coming from its boot, until its told charter says whether its body has a solid surface.
    let coming = vd_bins::body_start::ground_comes_at_boot(own_frame, own_look_r);
    node.world_mut()
        .resource_mut::<vd_sim::stub::stand::GroundComing>()
        .0 = coming;
    tracing::info!(
        coming,
        "the realm's ground at its boot (the ground that comes, the track's decision after PH22)"
    );
    {
        let (world, schedule) = node.parts_mut();
        vd_bins::order_record::write_if_asked("shard", world, schedule);
    }
    while !shutdown.load(std::sync::atomic::Ordering::Relaxed) {
        let started = std::time::Instant::now();
        // ★ THE BODY STARTS THE TICK ITS CHARTER IS TOLD (ruling B140): its definition, its surface, its first solve.
        if own_charter.is_none()
            && let Some(told) = node
                .world_mut()
                .resource::<vd_sim::stub::told::ToldCharter>()
                .0
                .as_ref()
                .map(|h| h.charter)
        {
            own_charter = Some(told);
            let started_body = vd_bins::body_start::start_body(
                node.world_mut(),
                own_realm,
                own_frame,
                own_look_r,
                universe_seed,
                &told,
                solve_cores,
                &mut fine_meter,
            )?;
            own_body = started_body.body;
            artifact_boot = started_body.boot;
        }
        // ★ WORK IN HAND (ruling B91, SL7 amended): while this realm's first solve has not landed it does not report
        // itself empty, so it stays up until the solve lands (or ends with nothing) — a player who saw it for a minute
        // never leaves it half solved, and the next start reads the rows instead of solving again.
        let in_hand = artifact_boot
            .as_ref()
            .is_some_and(vd_bins::artifact_boot::ArtifactBoot::solving);
        {
            let mut work = node.world_mut().resource_mut::<vd_sim::stub::WorkInHand>();
            if work.0 != in_hand {
                work.0 = in_hand;
            }
        }
        let _ = node.step_tick();
        // ★ THE ARTIFACT LANDS (slice 8c stage C4): once, when the worker answers — the rows go to
        // this realm's store on this tick, and the digest and the wall time are logged (the number
        // the wake-ahead lead is measured against).
        if let Some(boot) = artifact_boot.as_mut().filter(|b| b.solving()) {
            let owed = boot.solving;
            let landed = {
                let world = node.world_mut();
                let mut store = world.resource_mut::<vd_sim::stub::exterior::RealmStore>();
                let store: Option<&mut dyn vd_sim::io::Store> = store
                    .0
                    .as_deref_mut()
                    .map(|s| s as &mut dyn vd_sim::io::Store);
                boot.poll(store)
            };
            // ★ A JOB THAT ENDED WITH NOTHING (a step of it panicked) is said aloud, and what waited for it goes on.
            if landed.is_none() && !boot.solving() {
                tracing::error!(
                    ?owed,
                    "a job over this realm's world ended with nothing: the realm goes on without it and reports itself \
                     empty again, and its next start does the job again"
                );
                if let Some((body, owed)) = own_body.as_ref().zip(owed) {
                    vd_bins::body_start::arm_without(
                        node.world_mut(),
                        own_realm,
                        universe_seed,
                        body,
                        boot,
                        owed,
                    );
                }
            }
            // ★ THE CLIMATE ALONE LANDED (ruling B109) over the world the store already held — or THE FAR SHARES alone
            // (ruling B247 item 3): everything that reads them is armed now.
            if let Some(landed) = landed.filter(|l| !l.new_artifact) {
                tracing::info!(
                    millis = landed.millis,
                    climate = landed.climate,
                    held = boot.wind().is_some(),
                    far_bytes = boot.far().map_or(0, |f| f.len()),
                    "the climate or the far shares landed and were written to this realm's store"
                );
                if let Some(body) = own_body.as_ref() {
                    vd_bins::body_start::arm_late(
                        node.world_mut(),
                        own_realm,
                        universe_seed,
                        body,
                        boot,
                        landed,
                    );
                }
            }
            if let Some(millis) = landed.filter(|l| l.new_artifact).map(|l| l.millis) {
                tracing::info!(
                    millis,
                    digest = ?boot.facts().map(|facts| facts.digest),
                    "the artifact landed and was written to this realm's store"
                );
                // ★ THE SHIP IS ARMED the tick the artifact lands (slice 8c stage C4c), and the
                // realm's body takes the solved sea (C5), which it states beside its surface from this
                // tick on (ruling B140: its own solved fact; the charter is its parent's).
                if let Some(artifact) = boot.artifact() {
                    let sea = artifact.sea();
                    own_body = own_body.map(|b| b.with_sea_m(sea));
                    let mut config = node.world_mut().resource_mut::<vd_sim::stub::StubConfig>();
                    config.sea_mm = own_charter
                        .as_ref()
                        .and_then(|charter| vd_bins::body_start::told_sea_mm(charter, sea));
                    config.artifact = boot.facts().map(|facts| facts.digest);
                    let told_sea = config.sea_mm;
                    // ★ THE LEVEL (PH-Q2) moves onto the solved sea the tick it lands.
                    let solid = own_charter
                        .as_ref()
                        .is_some_and(vd_bins::body_start::solid_surface);
                    vd_bins::body_start::state_level(
                        node.world_mut(),
                        own_body.as_ref(),
                        own_look_r,
                        solid,
                        told_sea,
                    );
                }
                // ★ THE SOURCES THE WORLD FEEDS are armed the same tick (the artifact ship, the fine tiles, the ground).
                if let Some(body) = own_body.as_ref() {
                    vd_bins::body_start::arm_sources(
                        node.world_mut(),
                        own_realm,
                        universe_seed,
                        body,
                        boot,
                        solve_cores,
                        &mut fine_meter,
                    );
                }
            }
        }
        let took = started.elapsed();
        slowest = slowest.max(took);
        pace_total += took;
        pace_ticks += 1;
        // Report on the tick count OR on wall time: a shard so slow it never reaches the count
        // is exactly the shard this line exists for (the galaxy, 2026-09-02: silent for a minute).
        if pace_ticks >= pace_window_ticks || pace_started.elapsed() >= pace_window_wall {
            {
                let world = node.world_mut();
                let clock = world.resource::<vd_sim::runtime::ClockSample>();
                let st = world.resource::<vd_sim::stub::StubStats>();
                tracing::info!(
                    local_tick = clock.local_tick.0,
                    universe_tick = clock.universe_tick.0,
                    synced = clock.synced,
                    slowest_ms = slowest.as_secs_f64() * 1e3,
                    mean_ms = pace_total.as_secs_f64() * 1e3 / pace_ticks.max(1) as f64,
                    ticks = pace_ticks,
                    // THE FOLD'S OWN NUMBERS, so a slow tick names its walk instead of being argued.
                    aoi_candidates = st.aoi_candidates_visited,
                    aoi_membership = st.aoi_membership_rows,
                    aoi_liveness = st.aoi_liveness_rows,
                    aoi_latch = st.aoi_latch_rows,
                    windows = st.aoi_windows_open,
                    observers = st.aoi_observers,
                    queries_run = st.aoi_queries_run,
                    queries_reused = st.aoi_queries_reused,
                    window_frames = st.window_frames_sent,
                    "tick pace"
                );
                // ★ THE CROSSINGS' COUNTERS (2026-11-22, the boarding's diagnosis): requested, suppressed, re-driven,
                // the scan's misses and refusals, and the ships asked and holding.
                tracing::info!(
                    requested = st.crossings_requested,
                    suppressed_in_flight = st.crossings_suppressed_in_flight,
                    redriven = st.crossings_redriven,
                    exhausted = st.crossings_exhausted,
                    taken_back = st.crossings_taken_back,
                    no_session = st.crossing_durable_no_session,
                    applied = st.crossings_applied,
                    book_miss = st.placement_book_miss,
                    cross_tier = st.cross_tier_refused,
                    prior_unhosted = st.containment_prior_unhosted,
                    verdict_refused = st.containment_verdict_refused,
                    ship_asked = st.containment_ship_asked,
                    ship_member = st.containment_ship_member,
                    "the crossings' counters"
                );
                // ★ THE TOLD ROWS AND THE FRAME'S TURN (rulings B137 Q1, Q3): a line only where rows travel, so a lapse
                // or a refusal names itself.
                let turn = world.resource::<vd_sim::stub::drive::FrameTurn>().0;
                let sun = world.resource::<vd_sim::stub::almanac::Almanac>().0;
                if (st.told_rows_sent | st.told_row_applied | st.told_row_lapsed) != 0 {
                    tracing::info!(
                        rows_sent = st.told_rows_sent,
                        rows_held = st.told_row_applied,
                        rows_refused = st.told_row_stale,
                        lapses = st.told_row_lapsed,
                        turn_radps = ?turn.map(|w| w.to_array()),
                        // ★ B147 — the almanac: the star's direction in the body's own axes, its season and its hour.
                        sun_dir = ?sun.map(|(s, _)| s.dir.to_array()),
                        sun_declination_deg = ?sun.map(|(s, _)| s.declination.to_degrees()),
                        subsolar_longitude_deg = ?sun.map(|(s, _)| s.subsolar_longitude.to_degrees()),
                        sun_at_tick = ?sun.map(|(_, at)| at.0),
                        "the told rows"
                    );
                }
                // ★ B147 — THE LIVE WEATHER: its steps, its waits and the storms alive at its last step (counts and the
                // deepest low only; the epoch is never logged). A line only where the weather is armed.
                if (st.weather_steps | st.weather_waits) != 0 {
                    let list = world.resource::<vd_sim::stub::weather::WeatherList>();
                    let lows = list.rows.iter().filter(|r| r.low).count();
                    tracing::info!(
                        steps = st.weather_steps,
                        waits = st.weather_waits,
                        storms = list.rows.len(),
                        lows,
                        highs = list.rows.len() - lows,
                        season_deg = list.season_angle.to_degrees(),
                        deepest_hpa = list.rows.iter().map(|r| r.dp_pa).fold(0.0, f64::min) / 100.0,
                        at_tick = ?list.at.map(|t| t.0),
                        "the weather"
                    );
                }
                // ★ THE FINE WORK OVER THE SAME WINDOW (send-ahead's first step): what waits for a solve and what was
                // shipped. A line only when the work did something or holds a backlog; ★ or when somebody waits for ground that does not come: then nothing else may happen at all.
                if let Some(meter) = &fine_meter {
                    use std::sync::atomic::Ordering::Relaxed;
                    let solved = meter.raw_solved.swap(0, Relaxed);
                    let solve_ms = meter.raw_solve_nanos.swap(0, Relaxed) as f64 / 1e6;
                    let made = meter.finished_made.swap(0, Relaxed);
                    let finish_ms = meter.finish_nanos.swap(0, Relaxed) as f64 / 1e6;
                    let raw_loaded = meter.raw_loaded.swap(0, Relaxed);
                    let finished_loaded = meter.finished_loaded.swap(0, Relaxed);
                    let backlog = meter.backlog.load(Relaxed);
                    let tiles_sent = st.fine_tiles_sent - fine_tiles_sent_before;
                    fine_tiles_sent_before = st.fine_tiles_sent;
                    let longest_wait_ticks = st.fine_longest_wait;
                    let did = solved + made + raw_loaded + finished_loaded + tiles_sent;
                    if (did + backlog + longest_wait_ticks) > 0 {
                        tracing::info!(
                            reasons = meter.reasons.load(Relaxed),
                            backlog,
                            in_flight = meter.in_flight.load(Relaxed),
                            untaken = meter.untaken.load(Relaxed),
                            longest_wait_ticks,
                            raw_solved = solved,
                            raw_solve_mean_ms = solve_ms / solved.max(1) as f64,
                            finished_made = made,
                            finish_mean_ms = finish_ms / made.max(1) as f64,
                            raw_loaded,
                            finished_loaded,
                            tiles_sent,
                            "fine work"
                        );
                    }
                }
            }
            if slowest > tick_budget {
                tracing::warn!(
                    slowest_ms = slowest.as_secs_f64() * 1e3,
                    mean_ms = pace_total.as_secs_f64() * 1e3 / pace_ticks as f64,
                    budget_ms = tick_budget.as_secs_f64() * 1e3,
                    "tick pace OVER BUDGET — this realm's statements are stamped sparsely"
                );
            }
            slowest = std::time::Duration::ZERO;
            pace_total = std::time::Duration::ZERO;
            pace_ticks = 0;
            pace_started = std::time::Instant::now();
        }
        // Readiness = clock-synced AND realm-authority-ready (confirmed-fresh under active D-3 so a
        // partitioned shard self-de-routes via the frozen `RealmConfirmedAt`; authority-held when inert).
        // Read on the sim thread; the probe HTTP task reads the published cell lock-free (HR1: own World only).
        let local_tick = node.tick().0;
        let ready = {
            let world = node.world_mut();
            let clock_synced = world.resource::<FollowerState>().clock.is_some();
            let held = world.resource::<RealmAuthority>().0.is_some();
            let confirmed = world.resource::<RealmConfirmedAt>().0.0;
            // ★ F8-16b, rule 8: a lease ages by the time that passed, as the self-fence reads it.
            let own_time = world.resource::<vd_sim::runtime::ClockSample>().own_time();
            vd_node::health::shard_ready(
                clock_synced,
                vd_node::health::shard_authority_ready(
                    held,
                    own_time.0,
                    confirmed,
                    self_fence_grace_ticks,
                ),
            )
        };
        vd_io_prod::probe::publish_tick(&health, local_tick, ready);
        node.periods_passed(pacer.wait());
    }
    // S3 drain LINGER (default 0): the shutdown edge already set /readyz=503; linger in Terminating so k8s
    // de-routes before exit (/healthz stays LIVE meanwhile).
    std::thread::sleep(shutdown_linger);
    // GRACEFUL DRAIN: the shard holds no un-fsynced durable state — its R-6d outbox is fsync-BEFORE-send and
    // any in-flight mesh send is recovery-covered by the outbox replay on restart. So a clean return
    // suffices: `node`, `runtime`, and `control` (+ the resolver task's Arc clone) drop, tearing down the
    // endpoint + peer writers in order (the resolver task exits on the shared shutdown flag first).
    tracing::info!("shard drained on shutdown signal — exiting cleanly");
    Ok(())
}
