> **A review agent's report on Revision 2 of the physics design (2026-12-11), kept as evidence.**
> Lens: the fit to today's code. The report is the agent's own text. Nobody corrected it; where it is wrong, the design's
> Appendix A says so. The answers to each finding are in `../physics_design.md` (Revision 3, Appendix A).
> Paths are shortened: `<repo>` is the worktree's root, `<scratch>` was the session's temporary folder
> (it does not exist any more), `<cargo registry>` is the local crate cache.

# Review: the physics design against today's code

Note on delivery: the harness refused the report file ("subagents return findings as text"). I did not write it by another tool. This message is the full report. Save it at `<scratch>/review_code/report.md` if you need the file.

Lens: does the design say true things about today's code, and can the design be built on that code.

Reviewed: `docs/investigation/2026-12-11/physics_design.md` (Revision 2), `docs/design/owner_decisions_2026-12-11_physics.md`, `docs/design/spikes/physics-rapier/`, the crates, the root `CLAUDE.md`.

Method: file reads, grep, `git status`, `git diff --stat`, the registry sources of the pinned engine, the spike's lock file and build fingerprints. I ran no build, no test and no suite. I changed no file in the worktree.

Count: 1 BLOCKER, 13 MAJOR, 14 MINOR. Paths are relative to the worktree root. Registry paths are relative to `~/.cargo/registry/src/index.crates.io-1949cf8c6b5b557f/`.

---

## 1. Findings, most severe first

### B1 — BLOCKER — §6.1, §6.2, §15 (K1), Q8 — the engine's `enhanced-determinism` feature changes the one `glam` that every crate shares

Why a blocker: Q8 asks the owner for a go on a configuration that the spike measured outside the workspace. Inside the workspace the same feature changes a crate that every crate links. The cure is a decision and a second measurement, not a new design.

The design says: K1 PASS. The engine builds beside the tree. "Its `glam` is the workspace's own 0.33.12."

The code says:
- `rapier3d-f64-0.36.1/Cargo.toml:74-77`: `enhanced-determinism = ["simba/libm_force", "parry3d-f64/enhanced-determinism"]`.
- `parry3d-f64-0.31.1/Cargo.toml:65-70`: `enhanced-determinism = ["simba/libm_force", "indexmap", "glamx/libm", "glamx/scalar-math"]`.
- `glamx-0.3.1/Cargo.toml:88-89, :104`: `libm = ["glam/libm", …]`, `scalar-math = ["glam/scalar-math"]`. Its glam is 0.33.12 (spike `Cargo.lock:118`).
- The workspace pins one glam: `Cargo.toml:57` (`glam = "=0.33.12"`), `Cargo.toml:2` (`resolver = "2"`), `Cargo.lock:3442`. Cargo builds one glam 0.33.12 with the union of the features.
- The state before, by the manifests: no crate turns on `glam/libm` or `glam/scalar-math` today. I scanned the 656 manifests of the lock's 780 packages that the registry cache holds, and the workspace's own and vendored manifests. Only `bevy_math-0.20.1/Cargo.toml:59` and `hexasphere-19.0.0/Cargo.toml:49` can name `glam/libm`, and no default feature reaches them. `bevy_internal-0.20.1/Cargo.toml:672-678` turns on `nostd-libm` only, which does nothing while `std` is on.
- `glam-0.33.12/src/f64/math.rs:1`: with `libm`, glam takes sin, cos, acos and atan2 from the `libm` crate, also when `std` is on. `:128`: the std path exists only without `libm`.
- `glam-0.33.12/src/lib.rs:257`: `scalar-math` "disables SIMD support and uses native alignment for all types". It selects the scalar form of the f32 types (`src/f32.rs:14-24`). On the f64 side it removes one conversion only (`src/f64/dvec4.rs:2324`).
- The spike's own build shows both features on its glam (`target/release/.fingerprint/glam-0c9fd4063ad89b6b`: `libm`, `scalar-math`).
- `crates/bins/Cargo.toml:17-19, :41-43`: ONE package, `vd-bins`, holds the `vd-shard` binary and the `client` binary. The design injects the engine from `vd-bins`.
- The spike is a standalone workspace (`docs/design/spikes/physics-rapier/Cargo.toml`: "Standalone (NOT a workspace member), so it cannot change the workspace's … resolution"). So K1 did not measure the workspace.

The result, when the wrapper crate joins the workspace:
1. `scalar-math` is the client's cost. The renderer (Bevy 0.20.1) gets f32 vectors, quaternions and matrices with no SIMD and with other alignment. The spike did not build Bevy. Nobody measured the frame.
2. `libm` changes the last bits of each trigonometry call through glam, f32 and f64. Production callers: `crates/physics/src/celestial.rs:254-256` (each orbit's turn), `crates/physics/src/spin.rs:46, :59-62, :71-73` (each body's pole and spin), `crates/sim/src/stub/drive.rs:306` (a driven hull's attitude), `crates/core/src/kinematics.rs:34`, `crates/client/src/chunks.rs:3554, :3610`, `crates/client-render/src/clouds.rs:2146, :2294, :2903`, `crates/client-render/src/sky.rs:196-197`. A pin that passes through one of them can move. I did not run it.
3. If only the shard's build links the wrapper, the shard, the client and the suite's build run crates that they share (`vd_core`) on different glam math paths. The seed-shaped path links no glam (`tests/tests/crate_isolation.rs:343`), so no SL10 byte gate is at risk. The risk is a silent difference in the last bits.
4. `bevy_math-0.20.1/Cargo.toml:57-59` has its own `libm` feature. It stays off. Then glam uses libm and `bevy_math::ops` uses std.

Correction: decide before Q8, and measure inside the workspace. The options:
- (a) Drop `enhanced-determinism`. By reading, one binary stays repeatable without it: the engine's maps use a fixed hasher (`parry3d-f64-0.31.1/src/utils/hashmap.rs:59-62`, `foldhash::fast::FixedState`); the step drains two sets in that map order (`rapier3d-f64-0.36.1/src/pipeline/physics_pipeline/substep.rs:331-336, :400-405`); `src/utils/mod.rs:94-98` only makes a signed zero equal across platforms. I did not read three more switch sites (`soft_contacts_driver.rs:41-45`, parry's `mesh_intersection.rs:722`, `voxels_edition.rs:160`). `docs/design/test_harness.md:341-344, :395` already declines bit equality across platforms. The design's own model needs none: no host steps another host's body. Then run K2 to K8 again: each number of §15 belongs to the feature's build.
- (b) Keep the feature for the whole tree. Then build Bevy with `scalar-math`, measure the client's frame, and record the pins that move.
- (c) Keep the feature and build the shard in a package that the client never shares. That splits `vd-bins`, and the suite's build still differs from the client's.

Example: the star system authors the home planet's placement from its orbit (`celestial.rs:254-256`). With the feature on, the sine and the cosine of the orbit's angles come from the `libm` crate and not from the system's library. A pinned placement can move in its last bits. A player's client loses SIMD in each matrix that the window draws with.

### M1 — MAJOR — §6.6 — "the same chunk with the same call" leaves out the client's chain; the conditions of the SL10 promise are not stated

The design says: "The client draws `vd_terrain::extract::extract` over the generator's chunk. The shard builds the same chunk with the same call … So the boot stands on the triangle that the player sees (SL10 clause 5)."

The code says. The client's chain is longer (`crates/client/src/chunks.rs`):
1. `field_of(body, artifact, key)` (:1868, called at :2055). It picks the solved field: whole, rough, coarse, or none yet (`build_view`, :1853-1862).
2. `sample_box_in(body, read, key, &column)` (:2060) with that field. The spike calls `sample_box(body, None, key)` (spike `src/main.rs:1295` on). `None` means no solved ground (`crates/terrain/src/artifact.rs:621-624`). The design states this itself (§15, §16 item 10).
3. `sealed_hollows(body, samples)` (:1948, called at :2135). It is CLIENT code. Its doc (:1925-1946): the drawn mesh takes each covered hollow as rock; "the cells the server holds and collides against are the recipe's"; "a height field with hollows in a band under it, no overhang"; MEASURED 41 % of the ground's triangles are covered.
4. `crate::top::top_of(body, artifact, ground)` (:2139) and `extract_top` (:2197) where water stands; `extract(samples)` (:2198) elsewhere.
5. The thin pass moves flat ground within 1/16 cell (`crates/client/src/thin.rs:24`; 6.25 cm at rung 0; ruling B127).
6. The near-eye relief draws the materials' own height over the mesh, "Look only" (`crates/client/src/relief.rs:1-4`; its example: 0.101 m).
7. The client's body has the artifact head's band (`chunks.rs:4384-4387`, `with_fine_band_m`). The shard's ground body has the sea only (`crates/bins/src/body_start.rs:106, :210-215`; `crates/bins/src/bin/shard.rs:781`).

Today the shard holds no chunk. It reads one height along a direction (`crates/bins/src/ground.rs:95-110`, `height_field_m` at rung 0). It already builds the solved field for that read (`FineField`, `ground.rs:99-103`).

What must be true for "the boot stands on the triangle that the player sees":
- (a) Both hosts hold the same body words, the head's band included. Without the band the shard's chunk has no summit over the default band's top.
- (b) Both hosts hold the same artifact digest and the same fine tiles (128 m and 16 m) over the chunk's whole box. While a tile is in flight the client draws a rough or coarse view.
- (c) The shard calls `sample_box_in` with the solved field, never with `None`.
- (d) One seal rule on both hosts, or a stated rule that the collider keeps the hollows. At rung 0 the hollows stand 8 m or more under the surface (`chunks.rs:1928-1929`), so the seal moves no surface triangle. It changes the collider's size (the 41 %) and the truth under the ground.
- (e) A stated rule for water: the client draws the water's top and a floor; the collider takes the floor.
- (f) A stated tolerance for the thin pass (6.25 cm) and the near-eye relief (centimetres; ruling B178 Q12 bounds it at 0.5 m).
- (g) The viewer draws rung 0 only within about 435 m of the eye (`crates/client/src/ladder_view.rs:229`, `crates/client/src/detail.rs:44`, `crates/core/src/geometry.rs:1171`; my arithmetic). A walker that another player sees from farther stands on a coarser drawn rung. State this as a registered limit.
- (h) A byte gate. SL10 says that no drift is a measurement: compare the shard's collider mesh with the client's built geometry before the thin pass, on each target.

Also correct §15's "(overhangs and caves)". Today's ground has no overhang. The triangles that face the centre are roofs of hollows, and the client seals them.

Size: the field pick (`field_of`, `build_view`) and the seal are in the client crate. They must move into a crate that both hosts link (a server copy is a port, and SL10 forbids a port). This adds work to step 3.

Example: a player lands on a ridge of the home planet before the ridge's 16 m tile reaches the client. The client draws the coarser ground. The planet's shard holds the tile and builds the collider from it. The boots stand off the drawn ridge until the tile lands. The tree met this class once: "a hull stood 82 m over the ground every client drew" (`crates/sim/src/stub/stand.rs:20`).

### M2 — MAJOR — §3.3, §2, G-RESTORE, Q5 — the store forbids a stored position today; the design and PH2's amend list do not name the rule

- `crates/core/src/built.rs:118-141` (`pub const WHY_NO_POSITION`): "Nothing ever writes a placement back from the physics. The berth is written when a hull is built, when it is stored, and when its home changes — never by a tick." "A player who logs out while losing does not save the fight." "A crash saves nothing either." "That asymmetry is the whole anti-cheat property." "Absent for the same reason: velocity, the LIVE facing…". Its source: D-MOVE-2 and the owner rulings of 2026-09-01. A test holds it (`no_field_anywhere_can_hold_a_position_or_a_speed`, same file).
- PH2's example says the opposite ("The shard's store keeps the hull's pose and velocity as our integers", `owner_decisions_2026-12-11_physics.md:107-108`). Its amend list (:110-117) names PLAN.md and D-19 only.
- The newest ruling wins, so this is no blocker. But the owner did not see that PH2 retires the anti-cheat rule.

Missing pieces that change step 1's size:
- Which bodies get a row (hulls, walkers, loose things), and in whose store.
- When a row is written and committed. `Store::commit` is a group commit with an off-tick writer (`crates/sim/src/io/mod.rs:490-527`). A crash loses the staged batch. A put for each moving body at each tick meets SL9.
- How a restored shard covers the ticks between the last commit and the crash. `docs/design/identity_persistence.md:273` binds a closed-form ballistic advance. The pushes that `ChildDrive` stated in the gap are lost. So "bit for bit" (G-RESTORE) holds for a clean stop only.
- The format. Today's carrier is `StampedPose` (`crates/core/src/pose.rs:939`): f64 velocity, f64 quaternion, no spin. The driven book is memory only (`crates/sim/src/stub/drive.rs:351`). The integer record is a new format on a frozen wire.

Correction: name `WHY_NO_POSITION` in the amend list with its consequence, and bring the logout and crash rule to the owner. State the row's cadence, its tick stamp and the restore rule.

Example: a pilot loses a fight over the home planet and logs out. Today the hull returns to its berth. Under §3.3 the store holds the hull's last pose, so the rule for that hull changes.

### M3 — MAJOR — §11, G-SEAM — the crossing's gap has no law, and the record has no carrier

- `crates/core/src/entity_kind.rs:136-150`: two continuity models are in use. `Frozen` (players, ships) and `BallisticReadvance`.
- `crates/core/src/kinematics.rs:136-145`: "the ONLY way transient/frozen motion crosses hosts: a closed form, NEVER a physics re-step".
- The acceleration in that closed form is zero today: `crates/sim/src/stub/transient.rs:216, :245`; `crates/sim/src/stub/exterior.rs:226-228` (`pose.advanced_ballistic(DVec3::ZERO, gap_s, tick)`).
- On the source's side a frozen child still falls in the field (`crates/sim/src/stub/drive.rs:557-573`: the drive is withheld, the pull is not).
- `docs/design/generic_transfer.md:120, :219` and `docs/design/sealed_shards.md:128, :278` bind the closed-form advance.
- So the two sides disagree over the gap by `g × gap`. With drag and the Coriolis term no closed form exists. SL4 forbids the crossing code to name the law. §11 says nothing about the gap. G-SEAM fails as written.
- The carrier: `crates/core/src/entity_kind.rs:10-18` says that the `TransferableKind` trait is owed (DEFERRED D-31) and "a Player's pose crosses as a typed field, not through the trait". So the body record and the suit record (B145) cannot cross today. B145's figures exist only in `crates/core/src/law.rs` tests (:299-308). `legs_push`, `push_toward` and `Actuator` have no caller outside `law.rs`.

Correction: state how the destination advances a body over the gap (an injected step function that the crossing code cannot see into, as a `MotionFn` is injected). Put D-31's trait into step 1's list.

Example: a hull leaves the home planet's realm at its bound. The planet's shard froze its drive four ticks ago and still pulled it at 0.439 m/s². The star system advances the flushed pose with no pull. The hull's speed steps by 0.035 m/s at the seam.

### M4 — MAJOR — §6.3 — the "child index and occupant index" lookup does not exist for bodies that move

- No occupant index exists (grep for `OccupantIndex`, `occupant_index`, `SpatialIndex` over `crates/`: nothing). Loose things are in no index.
- The child index holds child REALMS for the containment question (`crates/core/src/child_index.rs:1-12`). A child with a motion function is never indexed (`child_index.rs:120-124`; `crates/sim/src/stub/regions.rs:805-806, :1023`).
- A hull's entry sits at the centre of its last adoption. Entries change at `adopt_child` (`regions.rs:819`), at `release_child` (:908) and through `fold_lift` (:451-467). I found no update while a driven hull flies.
- Readers today: `crates/sim/src/stub/containment.rs:796-802`, `aoi.rs:738`, `dot.rs:465`.

So the lookup "against other bodies" is a new piece. The design's SL9 answer names two indexes; one does not exist, and the other does not follow a hull in flight.

Correction: design a broad phase for the realm's movers (hulls, walkers, loose things) and state its cost on 600 moving hulls, or state a narrower near rule. This changes step 3's size.

Example: two hulls fly toward each other over a spaceport. No index of the planet's shard holds either hull at its true place, so "is a body within my reach" has no lookup to ask.

### M5 — MAJOR — §6.2 — "The crate isolation gate enforces this (SL4)" is not true for the law

- `tests/tests/crate_isolation.rs:134-160`: the SL4 test fences one thing, a normal dependency edge to the crate `vd-physics` (`MAY_NAME_MOTION`, :73).
- The law is `vd_core::law`, in the crate that holds `frame.rs` and `geometry.rs`. The integrator is `vd_sim::stub::drive`, in the crate that holds the crossing code. No crate edge can separate them.
- The crossing and containment code names the integrator's state today: `crates/sim/src/stub/exterior.rs:26, :237-238`, `containment.rs:209, :275, :473`, `aoi.rs:284, :387`.

Correction: add a source scan of the listed modules with a planted control (the SL1 clause 5 pattern, `crate_isolation.rs:177-203`), or move the law and the integrator into their own crate.

Where the pieces sit (Part 2):
- The seam trait fits `vd-sim` beside the injected traits: `Ground` (`crates/sim/src/stub/stand.rs:54`), `TileSource` (`artifact_ship.rs:53`), `FineTiles` (`fine_ship.rs:61`), `WeatherProvider` (`weather.rs:48`). The injection site exists (`crates/bins/src/body_start.rs:210-215`). The dependency law (bins → node → sim → wire → core) holds with a new crate that only `vd-bins` links.
- The name `vd-physics` is taken (`crates/physics`: celestial motion and world generation).
- New gate lines are owed: only `vd-bins` may link the wrapper (with an observed failure); `crate_isolation.rs:343` lists `"rapier3d"`, and the crate's name is `rapier3d-f64`; `:340` keeps the client off `vd-physics` and needs the same line for the wrapper.
- The wrapper's tier is not stated. Tier A means 100 % region and branch coverage (`justfile:12`, `crate_isolation.rs:53`).
- `clippy.toml` is per crate. `crates/sim/clippy.toml` bans `Instant::now`, `HashMap`, `thread::sleep` and sockets in the sim's own source. A separate wrapper crate does not collide. The engine reads wall time only behind its `profiler` feature (`rapier3d-f64-0.36.1/Cargo.toml:85`, `src/counters/timer.rs:7`), and that feature is off.
- `CLAUDE.md` ("Workspace") says that the collider slice adds a terrain edge to `sim` and `physics`. The design keeps the injection from `vd-bins`. State which one holds.

Example: the code that hands a hull from the planet to the star system (`exterior.rs`) can call `vd_core::law::turning_terms` today, and no gate turns red.

### M6 — MAJOR — §4.1, Q7 — "at the drawn sea level 9.908" is wrong, and Q7's recommended change opens a step at the bound

- 9.908 m/s² holds at the ladder's radius (6 341 670 m). The drawn sea stands 3 660 m over it (`crates/terrain/src/home.rs:49`, the generator-28 pin). At the sea the pull is 9.897 m/s² (+0.80 %).
- The code defines the charter's gravity at the taxonomy radius on purpose: `crates/physics/src/worldgen/charter.rs:285, :621` (`relief_words(taxon.mass_kg, taxon.radius_m)`), `crates/physics/src/taxonomy.rs:719`. The look radius is that radius (`crates/physics/src/worldgen/generate.rs:1235`). The ladder's snap is documented (`crates/seed/src/ladder.rs:10-19`).
- The star system's field uses the true mass: `charter.rs:169` (`G × t.mass_kg`). The planet's own field uses `g × R²` (`crates/bins/src/lib.rs:1203-1208`).
- Q7's recommendation ("the ground's datum") makes the planet's `G·M` 0.92 % smaller than the star system's. At the home realm's bound that is a step of 4.0 × 10⁻³ m/s², about 1 700 times the registered tide. It breaks §4.2's own cure and G-SEAM.

Correction: correct the number and the words in §4.1 and Q7. Put the step at the bound into Q7 as its price.

Example: a hull climbs out of the home planet's realm. Under Q7's recommendation the planet's shard pulls it with 0.435 m/s² at the bound and the star system pulls it with 0.439 m/s².

### M7 — MAJOR — §4.2, §11, G-SEAM — the two fields already disagree at the bound by 12 to 19 times the registered tide (ESTIMATE)

- The gravity word is floored to whole mm/s² (`crates/physics/src/worldgen/charter.rs:56-57`). The planet's field reads the word. The star system's field reads the mass.
- From the pinned words (`crates/bins/tests/home_body_pin.rs:311, :314`: 9 818 and escape speed 11 185) the true surface gravity lies in 9.81865 to 9.819. So the two `G·M` differ by 6.6 × 10⁻⁵ to 1.0 × 10⁻⁴. At the bound (0.439 m/s²) the step is 2.9 × 10⁻⁵ to 4.5 × 10⁻⁵ m/s².

Correction: G-SEAM "within the registered tide" cannot pass on today's words. Either the planet's field reads the mass that its parent states, or the gate's tolerance names this step. I did not run it.

Example: the same hull at the bound today. The planet's shard and the star system differ by about 4 × 10⁻⁵ m/s² in the pull, with no physics change at all.

### M8 — MAJOR — §9, §12 A6 — the `ChildFelt` arm's contract is not the design's

- `crates/wire/src/intershard.rs:613-635`: ON CHANGE, quantised, "never per tick"; `FireAndForget` (:1158) and `ProducerLessReliable` (:1310), carried `Retained`; the content is "the push plus the parent's own gravity and drag".
- The design: each tick while not zero, WITHOUT the pull and the frame terms.
- The producer sits behind the capability `felt_down`, default off (`crates/sim/src/capability.rs:100, :127, :210`).

Correction: say that the arm's classification, its durability pin (`crates/wire/tests/intershard_closed.rs`) and its doc change, or keep "on change" and say why. "The arm exists" hides this work. R-20's trial was ruled on the old contract.

Example: a hull burns its engine for ten seconds over the home planet. By the wire's doc the planet states one vector when the burn starts and one when it ends. By the design it states 500 vectors.

### M9 — MAJOR — §6.8 — the shard cannot evaluate the trees today

- `vd_terrain::forest::trees_in` (`crates/terrain/src/forest.rs:920`) takes closures. The client builds them in `crates/client-render/src/try_trees.rs:1184-1308` from `vd_client::ecotone::Field` (the canopy law, default since B297; `crates/client/src/ecotone.rs`, 3 191 lines, client crate, f64, `ArtifactCache`).
- The client then drops the trees in a river (`vd_client::ecotone::in_river`, `dry_at`) and stands each tree on `vd_client::chunks::drawn_between_m` (`try_trees.rs:1359-1372`).
- The switches `VD_CANOPY`, `VD_TREE_CLUMP` and `VD_BENCH_ECOTONE` change the result on the client only.
- The rectangles are the trees' level (`forest::TREE_RUNG`), not chunks.
- The rocks' law is `crates/client/src/rocks.rs` (652 lines, f64 `ln` and `exp`), as the design says.

Correction: the whole ecotone field must move into a crate that both hosts link before a trunk can collide. In the generator crate it meets the float fence (`crates/terrain/clippy.toml`) and HR5. This is larger than "the shard evaluates it for a chunk".

Example: a player runs into a fir at a forest's edge. The client placed that fir with the canopy law's water balance. The planet's shard holds no code for that law, so it has no trunk there.

### M10 — MAJOR — §2, §6.4, Q4 — "a parked child is not integrated" is true only for a child with no driven entry; the stand's book is not named

- `crates/sim/src/stub/drive.rs:544-574`: `advance_all_in` steps EACH entry of the driven book under the field, with no rest test.
- An entry appears at the first `ChildDrive` (:417) or `ChildFacts` (:483). Each running, self-driven hull states its facts once per connection (:772-821). The planet's profile integrates its children (`crates/sim/src/capability.rs:274`). So a running hull with no push already falls and rests on a contact floor (`crates/sim/src/stub/placement.rs:104-125`).
- Only a child with no entry stays where its berth says (`crates/sim/src/stub/stand.rs:11-13, :199-200`).
- The contact floor is the stand's floor: the belly 1 m over the HIGHEST ground under a 5 × 3 footprint (`stand.rs:42, :197`; `placement.rs:113-114`). With the engine's true contact each standing hull drops 1 m or more at the switch.
- The design omits the standing book (`stand.rs:106`), the ramp (`STAND_RAMP_S`, :46) and `Ground::patches`, `changed` and `keep` (:54 on). §6.4's "names the ground patches … when a patch changes … the body wakes" is this machinery.
- The step can run 0, 1 or 2 times in one local tick (`drive.rs:344-349, :553`). The tick's budget must count that.

Correction: correct §2. Say for each part of the stand whether it stays, changes or retires. State how a hull that stands today meets the collider at step 3 with no drop.

Example: hull 15 stands on a plain with its belly 1 m over the highest point under it. At step 3 the planet's shard puts it into the engine, finds no contact, and the hull falls 1 m onto the ground.

### M11 — MAJOR — §7, §14 step 1 — step 1 is larger than the design states

- The walker is `crates/sim/src/stub/dot.rs` (`walk`, :495) with a configured speed (`StubConfig::move_speed_mps`, `crates/sim/src/stub/config.rs:115`). 35 test and harness files name `move_speed`; 7 name `walk_stick`; 4 name `walk_to`.
- The tools' eye: `VD_SPAWN_POSES` (`crates/bins/src/lib.rs:3082-3101`), `walk_to` (`crates/client-harness/src/nav.rs:69`). No autopilot exists.
- Tests that fly a driven hull: `crates/sim/src/stub/tests/{stand,movement,window_lane,regions_roster,placement,containment}.rs`, `tests/tests/hull_crossing_e2e.rs`, `crates/bins/tests/{acceptance_flight,one_law_field}.rs`.
- A realm has a subjective time factor (`crates/sim/src/stub/config.rs:118-125`; `crates/bins/src/lib.rs:2899-2912`). The integrator's step is `tick × factor` (`crates/sim/src/stub/placement.rs:73`). The transients use the bare tick (`transient.rs:212, :241`). The design names no factor. The engine's step, G-STEP and the hand-over's half substep all read the step's length.

Correction: list these in step 1. State the law's step in a realm whose factor is not 1.

Example: a station's realm runs with a factor of 0.5. A hull in its bay steps 0.01 s a tick, and a loose crate beside it steps 0.02 s.

### M12 — MAJOR — §4.3, §4.4 — three references to the air's code are wrong

- The tropopause. The running weather uses the SKIN law (`crates/bins/src/weather_source.rs:73`, `tropopause_skin_m`). The 0.1 bar function exists (`crates/weather-shard/src/season.rs:156`), and only an example calls it (`crates/bins/examples/storm_belts.rs:107`). For the home planet the skin law gives about 14.1 km and 199 K. The 0.1 bar function gives about 16.6 km. The design's "16.3 km and 185 K" is neither. So "one column shared with the weather" fails in its own example.
- `SeasonRows` (`crates/terrain/src/sea_wind.rs:338`) holds zonal rows, not "the place". The temperature for each cell and season is `SeaWind::season_t_k` (`sea_wind.rs:97`), in whole kelvin at sea level.
- Raupach's profile is client render code (`crates/client-render/src/try_trees.rs:1783`). The shard has none.

Correction: name the law that the weather runs, or bring the change of the weather's tropopause to the owner. Move the wind profile into a shared crate at step 2.

Example: a hull falls through 15 km over the home planet. The weather's storms end at a 14.1 km tropopause, and the hull's air column still cools up to 16.3 km.

### M13 — MAJOR — §3.3, §6.5, §11 — binding texts that the new rule amends and that neither file names

- `docs/design/identity_persistence.md:258` ("Category C state is ALWAYS carried by checkpoint/snapshot"), `:273` (the restore).
- `docs/design/generic_transfer.md:120, :219`; `docs/design/sealed_shards.md:128, :278` (the ballistic advance).
- `docs/design/sealed_shards.md:43, :219` and `docs/design/PLAN.md:190` (`SphericalSpace` with `reanchor()` and `AnchorGen`). §6.5 and K5 retire the anchor.
- `docs/design/PLAN.md:175` (P5: "KCC", "ghost kinematic colliders"). §7 retires the kinematic controller. No section says what a ghost is in the engine.
- `docs/design/connection_plane.md:200` (frozen ghost slots); `docs/design/transfer_protocol.md:376`; `docs/design/test_harness.md:280, :341-344, :395`.
- `docs/design/roadmap.json:7` (SPIKE-6a's second half: the cross-binary check of `transfer_frame` on two builds; the spike ran on one machine), `:8`, `:68-73`.
- `CLAUDE.md`, "Non-negotiable conventions", the Determinism line: "rapier state is checkpoint-carried".
- `crates/core/src/built.rs:118-141` (M2).

Correction: add them to the amend list, each with its new text.

Example: a walker stands at a realm's edge with a ghost beside it. P5's text makes that ghost a kinematic collider. The design has no word for it.

### MINOR findings

- m1 — §15 K1. "11 names are new" holds for this Mac only. The spike's lock adds 13 names to the workspace's lock: the 11, and `safe_arch` and `spade`. `safe_arch` compiles on x86_64 (through `wide`), so a Linux shard builds it. The lock also gains glam 0.30.10, 0.31.1 and 0.32.1 (optional edges of nalgebra, not compiled). 26 shared names resolve to other versions in the spike's own lock. "47 crates": the spike's `target/release/deps` holds 50 third-party names; 47 without serde's three. The counting rule is not stated.
- m2 — §6.1. Only `rapier3d-f64` has an exact pin. `parry3d-f64 0.31.1` owns the contact code and `FIX_INTERNAL_EDGES`. `nalgebra 0.35.0`, `simba 0.10.2`, `glamx 0.3.1` and `wide 1.7.1` float too. §16 risk 9 names the pin of 0.36.1 only.
- m3 — §15. The workspace's dev profile optimises only `bevy_*` (`Cargo.toml:112-125`; :115 names the old lesson "for noise/rapier"). The suite runs in dev. The spike measured release only. The engine needs its own `[profile.dev.package]` lines.
- m4 — §2. `transient.rs:211` is the avatar dots' re-stamp, not a loose thing. The loose things' line is :239. Both are comments; the zero is passed at :216 and :245.
- m5 — §13. G-CORIOLIS is the test at `crates/sim/src/stub/drive.rs:1083` (3 % at :1113-1116). It runs at a 1 ms step with Earth's turn rate and its own radius 6.4 × 10⁶ m (:1019, :1084, :1097). It does not run at the game's tick. No code holds the name "G-CORIOLIS".
- m6 — §6.9. "A stated number in the shard's profile": `ShardProfile` holds capability switches only (`crates/sim/src/capability.rs:116`). Numbers stand in tuning structs. The tick's budget is in `crates/bins/src/bin/shard.rs:672`.
- m7 — §6.9, §6.6. The worker pattern exists (`crates/bins/src/artifact_worker.rs:142`; `InlineWorker` :165, `ThreadedWorker` :241). With threads the tick at which a tile lands follows wall time. So K2's "same bytes" does not hold in a running shard for a body near the ground. State the rule (a tile is due at a stated tick) and use the inline worker in the suite.
- m8 — §6.3. `ColumnField` has `lowest` and `highest` (`crates/terrain/src/chunk.rs:127`). `column_field()` computes it on demand. The shard holds no column today.
- m9 — §8. "The stated bound" is `Berth.bound` (`crates/core/src/built.rs:111`). `crates/core/src/built.rs:73-76` says that it is "the slot it was sold, not the size of its hull". A hull that lands on that box can stand over the ground that the player sees. `look` (:112) is the drawn size. The stand reads the bound today (`crates/sim/src/stub/regions.rs:492`).
- m10 — §15. The spike's `R_HOME` is 6 371 200 m (`src/main.rs:64`). The code's look radius is 6 370 747.3 m. The spike's `G·M` is 0.014 % high. No verdict moves.
- m11 — §6.4. `DrivenChildren` is memory only (`crates/sim/src/stub/drive.rs:351`). The two bits IN ENGINE and AT REST need the row of M2 before they exist.
- m12 — §4.4. "The planet's shard holds both" is true for the season wind (`crates/terrain/src/sea_wind.rs:82-83`) and the storm list (`crates/bins/src/weather_source.rs`). The wind's rows are per climate cell, in cm/s, at one height.
- m13 — §10. The galaxy, system, planet, ship and station profiles integrate their children (`crates/sim/src/capability.rs:248, :258, :274, :290, :319`). The asteroid profile does not (:295-301), and the table has no row for it. A drive that a hull sends to an asteroid is counted and dropped (`crates/sim/src/stub/drive.rs:414-416`).
- m14 — §6.6. The collider must also say what a body far from each viewer collides with. The shard solves fine tiles on a viewer's want or for a kept patch (`crates/sim/src/stub/stand.rs:17-23`). §16 risk 2 names the speed side only.

---

## 2. Claims verified TRUE

| Claim (section) | Evidence |
|---|---|
| The told row, each tick, with integer grids (§2) | `crates/wire/src/intershard.rs:692`, grids `:705-710` |
| `FieldFn`, `point_mass_pull`, `turning_terms`, Byerlee 0.85, `step_with_contact`, `push_toward`, `legs_push` (§2) | `crates/core/src/law.rs:26, :45, :63, :73, :102, :165, :180` |
| The fold in `turning_terms` is unconditional (§4.2) | `crates/core/src/law.rs:63` |
| `advance_driven_at`, semi-implicit Euler, the field at the true place, a radial floor (§2) | `crates/sim/src/stub/drive.rs:213-262` |
| Scalar drag `½ρv²·C_d·A/m` (§2) | `crates/sim/src/stub/drive.rs:293` |
| The stated turn is added with no inertia (§2) | `crates/sim/src/stub/drive.rs:266` |
| `ChildDrive`, `ChildFacts` (§2) | `crates/wire/src/intershard.rs:1562, :1589` |
| `Ground::radius_m`, served by the shard from the finest ground held (§2) | `crates/sim/src/stub/stand.rs:54-57`; `crates/bins/src/ground.rs:95-110` |
| The air's density is zero (§2) | `crates/sim/src/stub/placement.rs:94` |
| The walker is a kinematic dot (§2) | `crates/sim/src/stub/dot.rs:495` |
| Loose things move with zero acceleration (§2) | `crates/sim/src/stub/transient.rs:245` |
| A hull parked high with no driven entry stays in the air (§2) | `crates/sim/src/stub/stand.rs:199-200` |
| No store row holds a hull's velocity (§2) | `crates/core/src/built.rs:91-141`; `crates/sim/src/stub/exterior.rs:47, :256-273` |
| `ChildFelt` exists; no code sends it (§2) | `crates/wire/src/intershard.rs:635, :764`; no production sender (grep) |
| No rapier, parry or nalgebra in the tree (§2) | `Cargo.lock` (grep); one glam, 0.33.12, at `:3442` |
| Today no manifest turns on glam's `libm` or `scalar-math` (K1's base) | manifest scan; `bevy_internal-0.20.1/Cargo.toml:672-678` |
| The pinned charter's numbers (§4) | `crates/bins/tests/home_body_pin.rs:311-334` |
| `G·M = g·R²` in `with_own_body` (§4) | `crates/bins/src/lib.rs:1203-1208` |
| The stated radius 6 370 747 m; the ladder's radius 6 341 670 m; 29 077 m apart (§4.1) | `crates/terrain/src/home.rs:63`; `crates/bins/src/body_start.rs:109-115`; `crates/seed/src/ladder.rs:154` |
| 9.908 m/s² at the LADDER's radius (§4.1) | arithmetic on the two radii |
| `G·M` 3.985 × 10¹⁴; `Ω` 2.420 × 10⁻⁵; 0.439 m/s² at 30 127 km; `½Ω²r` 8.8 × 10⁻³ (§4, §4.2) | arithmetic on the pinned words |
| The bound 30 127 km (§4.2) | `docs/design/DEFERRED.md:13954` |
| "the plane's precession under Q5's fold" is reported (§4.2) | `docs/investigation/2026-10-27/star_system_physics_design.md:546` |
| The lapse rate's law; the moist share 0.666; 6.29 K/km (§4.3) | `crates/terrain/src/climate.rs:306, :93` |
| `SeasonRows` is server-private (§4.3) | `crates/terrain/src/sea_wind.rs:330-338` |
| The shard holds the season wind per cell and the storm list (§4.4) | `crates/terrain/src/sea_wind.rs:82-83`; `crates/bins/src/weather_source.rs` |
| The river list holds a current (§4.4) | `crates/terrain/src/fine/river_list.rs:60` |
| The record's proposed grids are the told row's (§3.3) | `crates/wire/src/intershard.rs:705-710` |
| One drive unit is 10⁻⁶ m/s² (§3.3) | `crates/wire/src/intershard.rs:1547` |
| One fine cell of the wire is 0.98 mm (§6.4) | `crates/core/src/pose.rs:255` |
| `ColumnField` has the lowest and highest radius (§6.3) | `crates/terrain/src/chunk.rs:127` |
| "SL10 clause 5" exists and says what §6.6 cites | `docs/design/owner_decisions_2026-09-07_voxels.md:43-45` |
| Grass and decoration never collide (§6.8) | `docs/design/owner_decisions_2026-09-07_voxels.md:134` |
| `trees_in` is in the generator crate; the rocks' law is in the client crate (§6.8) | `crates/terrain/src/forest.rs:920`; `crates/client/src/rocks.rs` |
| The parent holds the hull's bound today (§8) | `crates/core/src/built.rs:111`; `crates/core/src/geometry.rs:338` |
| The told row carries the hull's spin (§9) | `crates/wire/src/intershard.rs:692-710` |
| `transfer_motion` keeps the speed and the spin (§11) | `crates/core/src/frame.rs:212` |
| G-CORIOLIS exists as a test, 3 % (§13) | `crates/sim/src/stub/drive.rs:1083, :1113-1116` |
| The injection pattern for the field and the ground (§6.2) | `crates/bins/src/body_start.rs:109-115, :210-215` |
| The engine reads no wall clock without `profiler` (Part 2) | `rapier3d-f64-0.36.1/Cargo.toml:85`; `src/counters/timer.rs:7` |
| The spike changed no workspace file (§15) | `git status --short`, `git diff --stat`: only `CLAUDE.md`, `DEFERRED.md` and new docs |
| The spike's `target/` is ignored (§15) | `.gitignore:5` |
| The spike's record grids are §3.3's (§15) | spike `src/main.rs:70-73` (10⁻⁶ m, 10⁻⁹ m/s, 2⁻³⁰, 10⁻¹² rad/s) |
| The spike's chunk key: rung 0, face +X, the surface slab and one slab each side (§15) | spike `src/main.rs:1295` on (`surface_chunk_z`, `z-1..=z+1`) |
| The spike calls `sample_box(body, None, key)`, `extract` and `vertex_position_m` (§15) | spike `src/main.rs:1295` on |
| The winding: a surface triangle's normal points away from the centre; the solid side by ray parity (§15) | spike `src/main.rs:1355, :1448, :1544`; `results_clustering_off.txt:184` (69.27 % face away) |
| The edge fix merges duplicate vertices itself, so the spike's unwelded slabs are no defect by the flag (§15) | `parry3d-f64-0.31.1/src/shape/trimesh.rs:501` |
| The spike's glam is the workspace's version (§15 K1) | spike `Cargo.lock:102-104, :118` |
| The 11 named crates are new to the workspace's lock (§15 K1) | lock diff (my script); see m1 for the two more |
| 37 % of the triangles face the centre; relief 37 to 131 m; 14 156 and 26 332 triangles (§15, §6.6) | `results_clustering_off.txt:179, :184, :195` |
| The tile costs and the whole-chunk costs of §6.6 | `results_clustering_off.txt:187-191, :198-202` |
| K4 on a mesh uses a made flat mesh, not the recipe's ground (§15) | spike `src/main.rs:498-563` |

---

## 3. What I could not check, and why

- The effect of `libm` and `scalar-math` on the pins, on Bevy's build and on the client's frame. It needs a build. I was told to run none.
- The feature list of the workspace's own glam build. The worktree and the main checkout hold no build folder. The "before" state in B1 comes from the manifests.
- Whether the engine without `enhanced-determinism` repeats its bytes. I read the fixed hasher and two of the switch sites. K2 must run again.
- The engine's speed in the dev profile. It needs a build.
- Each number of the spike itself. I read the results files against the design. I did not run the program.
- How the workspace's lock resolves the 26 shared names. It needs a resolve inside the workspace, and that changes `Cargo.lock`.
- The "47 crates" rule. The design does not state how it counts.
- The home planet's exact mass. M7's range comes from the pinned integers.
- The sea level of generator 30. The code holds the generator-28 pin (3 660 m) only.
- The length of the gap at a hull's adoption, in ticks. It needs a run. M3's example assumes four ticks.
- How the containment fold finds a driven hull that is far from the centre of its last adoption. I did not read that path to its end. M4 states only what I read.
- Whether the three slabs of a column share bit-equal vertices at their joints. The edge fix merges them only if they do.
- K2 on Linux, and the cross-binary half of SPIKE-6a. One machine only.
- The collider's cost on the solved ground. The design registers this itself (§16 item 10).
- Where the schedule runs the dot's walk against the placement writer. My grep for the schedule file failed and I did not retry.