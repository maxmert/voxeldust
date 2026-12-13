//! The `DevState` diagnosis substrate (HR6): the client's DECODED DELIVERED world
//! view + lifecycle + honesty counters, as a pure serde type SHARED by the client
//! (which builds it) and `vdctl` (which decodes it). The composited render rows are
//! exactly what pixels would show; the counters distinguish never-welcomed /
//! starved / live without exposing interpolation internals (P2 reshapes those).

use serde::{Deserialize, Serialize};

/// The client lifecycle phase (mirrors the client's `ClientPhase`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DevPhase {
    Connecting,
    AwaitingWelcome,
    AwaitingSubscription,
    Active,
    Closed,
    /// The gateway refused this build's world identity (slice 7): terminal.
    WorldRefused,
}

/// One rendered entity: its id (canonical `Display`) and composited world pose.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DevEntityRow {
    pub entity: String,
    pub pos: [f64; 3],
    /// Composited world orientation (`x,y,z,w` — glam `DQuat` component order). Always
    /// finite (sanitized like `pos`); EVERY row carries it (no per-row `is_own` flag), so
    /// the look-at closed loop reads the OWN row's orient as the current facing. Through
    /// P3 this is a full world-space rotation (`orient * -Z` = world-forward), so the
    /// closed-loop nav needs no separate "up".
    pub orient: [f64; 4],
    /// INERT since the pure-renderer collapse (S6): a node-AGNOSTIC client no longer has a
    /// per-entity authoritative sub (it renders every entity latest-wins by `EntityId`, never
    /// learning which node owns it). Retained as a stable diagnostic field (always the inert
    /// `vd_client::view::RENDERED_SUB` = 0) so `vdctl`/process-parity decode the row unchanged.
    pub authoritative_sub: u32,
    /// ★ THE RAW LATTICE CELL of the render pose and its stated frame (2026-09-22, the on-foot
    /// ground): the coarse half the flattened `pos` folds in, and the frame the pose came in.
    pub cell: [i64; 3],
    pub frame: String,
}

/// One DRAWN realm box (VU diagnosis): its realm id (canonical `Debug`) and the center it would
/// render at (its `RealmBox` centre flattened to metres through the one `draw_center` chokepoint —
/// there is nothing to reduce it against, because the shard chain already measured it from the realm
/// this session stands in, the same space [`DevEntityRow::pos`] is in, so a test may compare the two
/// directly). This is
/// the render-plane twin of [`DevEntityRow`]: it exposes WHICH realms the client is
/// drawing and WHERE, so a headless test can prove the streamed scene is present AND
/// moving (a planet whose center changes across ticks is orbiting; a static container
/// shell never moves). Always finite (sanitized).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DevRealmBox {
    pub realm: String,
    /// The row's HIERARCHY PARENT as delivered on the composed scene row (`SceneRow.parent`,
    /// identity only — same `{realm:?}` rendering as `realm`; `None` at the root). The
    /// G-PARENT-TRUE process gate (look_horizon.md slice 0) reads THIS: every planet row's
    /// parent must be its star system, never the galaxy — the composed row now carries the
    /// parent explicitly from the fold that knows it.
    pub parent: Option<String>,
    pub center: [f64; 3],
    /// The row centre's raw lattice cell (2026-09-22).
    pub cell: [i64; 3],
    /// The row's facing (x, y, z, w) as the composer delivered it — the rotation between the
    /// realm's own frame and the picture's. A gate that reads a point in the realm's frame (the
    /// picture gate's eye over the recipe, slice 8p) rotates by THIS; it used to assume the identity,
    /// which a spinning planet breaks silently (the refuter's finding 5).
    pub facing: [f64; 4],
    /// The drawn EXTENT in metres (a sphere's radius; a box's half-diagonal length; 0 for a
    /// MARKER point) — read STREAMED, straight off the composed row's look bag (window_lane.md
    /// §2.11: camera reconstruction and harness verdicts read streamed extents; the regions.json
    /// join is dead with the boot file).
    pub extent_m: f64,
    /// WHICH LAWFUL AUTHOR drew this box (THE DRAW LAW, owner decision 10): `"look"` — the
    /// realm's own self-authored outline; `"marker"` — its parent's photometric point-of-light
    /// datum. The pixel gates' body-kind assert (§2.11) reads this.
    pub body_kind: String,
    /// THE PHOTOMETRIC DATUM `(class_code, luma_lsun)`. On a MARKER body: the parent's stated
    /// point-of-light datum. On a LOOK body: usually `None` — but a RUNNING star's OWN look bag
    /// lawfully carries `TAG_LUMA` beside `TAG_LOOK` (THE STAR-LOOK EXTENSION SEAM, owner ruling
    /// 2026-08-19: future star params are future tags, skip-unknown free), so a look row may
    /// state its own light.
    /// The pixel gates size a point sprite's projected rectangle from exactly this, through the
    /// SAME Tier-A `marker_look` + `marker_world_radius` pair the renderer scales the sprite by
    /// (window lane Slice D), so the drawn footprint and the asserted rectangle cannot disagree.
    pub luma: Option<(u8, f64)>,
    /// ★ WHETHER THE ROW CARRIES A SURFACE STATEMENT (2026-09-22, the on-foot ground): the terrain
    /// lane descends a realm only when its row states a surface; a row without one draws no ground
    /// whoever stands in it.
    pub surface: bool,
    /// The row's tier, as the row states it (the unit its centre is counted in).
    pub tier: String,
    /// SHAKE DIAGNOSIS — the newest universe tick this realm's pose feed has delivered; `None` for a
    /// box the feed never streamed (it is sitting at its boot placement). Read against
    /// [`DevState::entity_feed_newest_tick`], this is what distinguishes the two candidate causes of a
    /// wobbling horizon: a box whose tick TRACKS the entity feed is being drawn from the same moment
    /// as the player, so any residual wobble is a render-path fault; a box whose tick drifts against
    /// it is being authored by a shard whose sense of universe time is running independently. It also
    /// separates a FROZEN box (tick stops advancing) from a live one, so a smoothness gate cannot be
    /// satisfied by a box that simply stopped updating.
    pub newest_tick: Option<u64>,
    /// ★ THE CHARTER THIS REALM STATED (the landform arc, slice 8b stage 2): five of the twenty
    /// whole numbers a seed-shaped body states about itself, as the client decoded them off the
    /// realm's own look bag. `None` for a realm that states none — a hull, a station, a star system.
    ///
    /// **It is a DIAGNOSIS PROJECTION, never a second record.** The whole twenty words live in
    /// `vd_core::look::BodyCharter` and are pinned by `charter_pin`; these five are what a process
    /// gate reads to say "the client received the home planet's charter, and it is the right one".
    pub charter: Option<DevBodyCharter>,
}

/// Five words of a realm's stated [`DevRealmBox::charter`] — see that field for why it is five and
/// not twenty.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DevBodyCharter {
    /// Surface gravity, whole mm/s² (the home planet reads 9 818).
    pub gravity_mm_s2: u32,
    /// Bulk density, whole kg/m³.
    pub bulk_density_kgm3: u32,
    /// Insolation relative to Earth's, in 1/4096 S⊕.
    pub insolation_q12: u32,
    /// Equilibrium temperature, whole millikelvin.
    pub t_eq_mk: u32,
    /// The flag word: the air, the ground, and the illuminating star's class.
    pub flags: u32,
}

/// SLICE 6 S5 — how one feed's tracks classified at the render cursor. The shake was invisible for a
/// long time because nothing reported that the interpolation machinery, though correct, never ran: a
/// feed permanently on `clamped_old` means the cursor is falling behind the retained history, which IS
/// that condition. A healthy live feed reads mostly `blended`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct DevWindowCensus {
    /// Tracks genuinely interpolating (the cursor sits between two delivered poses).
    pub blended: u32,
    /// Tracks whose cursor precedes their whole history — clamped to the oldest pose.
    pub clamped_old: u32,
    /// Tracks at or past their newest pose — FROZEN (required; the client never coasts).
    pub clamped_new: u32,
}

/// The (P2) transfer view — empty-but-present so P2 transfer diagnosis is purely
/// additive (a new variant), never a reshape of this type.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum DevTransferView {
    /// No transfer in flight (the only P1.5 state).
    None,
}

/// ★ ONE REALM'S WEATHER AS THE CLIENT HOLDS IT (ruling B147 WA1): its newest statement.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct DevWeather {
    /// The realm, as `{:?}`.
    pub realm: String,
    /// The statement's generation, step and universe tick.
    pub generation: u32,
    pub step: u64,
    pub at: u64,
    /// Its systems, and of them the lows.
    pub systems: u64,
    pub lows: u64,
}

/// ★ WHAT THE CLIENT HOLDS OF THE REALMS' ARTIFACTS (slice 8c stage C4c).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct DevArtifacts {
    /// Realms whose artifact head arrived.
    pub realms: u64,
    /// Of those, realms whose whole pyramid is here (the far view is whole).
    pub whole: u64,
    /// Pyramid levels received whole, summed over realms.
    pub levels: u64,
    /// Tiles received, summed over realms.
    pub tiles: u64,
    /// Parts refused: no head yet, a wrong shape, or not an artifact's part at all.
    pub refused: u64,
    /// The realms whose head the book holds, as `{:?}`, with whether each pyramid is whole
    /// (2026-09-20: the counts alone could not say WHICH planet's head had not come).
    #[serde(default)]
    pub held: Vec<(String, bool)>,
    /// ★ EVERY TILE THE BOOK HOLDS, per realm as `{:?}` with its `(face, tx, ty)` (2026-09-22, the
    /// on-foot ground): the list a chunk's missing tiles are held against.
    #[serde(default)]
    pub tiles_held: Vec<(String, u8, u32, u32)>,
    /// ★ THE REALMS WHOSE COAST MASK IS WHOLE, as `{:?}` (2026-09-22, ruling W10): the mask says
    /// which side of the water each fine node stands on, and every rung reads it, so a flight that
    /// sees the shoreline crawl can say at once whether the mask was there.
    #[serde(default)]
    pub coast_held: Vec<String>,
    /// ★ THE FINE TILES (the fine ground's way in, B2): fine parts received and fine tiles held whole, summed over
    /// realms, and the tiles each realm's book holds as `{:?}` with their count — what a waiting near chunk is held
    /// against.
    #[serde(default)]
    pub fine_parts: u64,
    #[serde(default)]
    pub fine_tiles: u64,
    #[serde(default)]
    pub fine_held: Vec<(String, u64)>,
    /// ★ THE PLANTS' PIECES (rulings B386–B391): the pieces of the 16 m tiles' plants records landed whole, summed over realms.
    #[serde(default)]
    pub plants_pieces: u64,
    /// ★ THE FAR LAKE LISTS FOLDED (ruling B116 part 2): the realms whose far lake list the book folded into its far
    /// levels, as `{:?}` with the list's row count — a far view whose lakes vanish at rung 13 says at once whether the
    /// list was there.
    #[serde(default)]
    pub far_held: Vec<(String, u64)>,
}

/// The decoded, delivered client state — wire truth, the agent's diagnosis surface.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DevState {
    pub phase: DevPhase,
    /// Canonical `Display` of the session id (a string — JSON cannot hold a u128).
    pub session: Option<String>,
    /// Canonical `Display` of this client's own entity (from `ServerControlMsg::OwnEntity` — the
    /// node-agnostic own-avatar signal; the client never learns which node owns it).
    pub own_entity: Option<String>,
    /// The player's LOCATION — a human-readable realm label (e.g. "System 7", later
    /// named planets/ships) derived from the authoritative FrameRef of the own entity,
    /// NOT a raw shard id (the client never sees shard processes). `None` until the own
    /// entity has a delivered pose. Fence-validated; changes only on a real cross-realm
    /// move. The player-stats-HUD source + a P2 transfer-test hook.
    pub location: Option<String>,
    /// The continuous render cursor (universe-tick units); `None` before the first
    /// snapshot. Always finite (the builder sanitizes), so this state JSON-encodes.
    pub render_cursor: Option<f64>,
    /// The freshest APPLIED universe tick (integer, run-stable + join-independent);
    /// `None` before the first snapshot. This — NOT the session-relative
    /// `snapshots_applied` count — is what `screenshot --at-tick` aligns on, so a
    /// capture lands on the same world state across runs.
    pub universe_tick: Option<u64>,
    /// SHAKE DIAGNOSIS — the newest universe tick the ENTITY pose feed has delivered (across all
    /// tracks). `None` before the first snapshot.
    ///
    /// WHY BOTH FEEDS' TICKS ARE REPORTED SEPARATELY. A player standing on a planet sees two things
    /// that must agree: their own body, composed by the shard that owns the realm they are in, and the
    /// ground under them, whose placement is authored by that realm's PARENT and relayed down. Each
    /// shard advances its own sense of universe time only when a clock sync ARRIVES from the
    /// orchestrator — there is no local per-tick advance — so the two numbers can drift apart, and the
    /// relative motion that drift produces is visible as a wobbling horizon. Reporting both, next to
    /// [`DevState::render_cursor`], is what tells a wobble caused by the render path apart from one
    /// caused by two clocks. Measure before building: the fix spans four crates on a ~50-minute build.
    pub entity_feed_newest_tick: Option<u64>,
    /// SHAKE DIAGNOSIS — the newest universe tick the REALM pose feed has delivered (across all
    /// streamed realms). `None` before the first realm frame. See
    /// [`DevState::entity_feed_newest_tick`] for why this is reported alongside it.
    pub realm_feed_newest_tick: Option<u64>,
    /// The composited render rows — each entity once, exactly what pixels show.
    pub entities: Vec<DevEntityRow>,
    /// SLICE 6 S5 — how the ENTITY feed's tracks classified at the reported cursor.
    pub entity_windows: DevWindowCensus,
    /// SLICE 6 S5 — how the REALM feed's placements classified at the same cursor.
    pub realm_windows: DevWindowCensus,
    /// SLICE 6 S5 — the two feeds' newest ticks, differenced (entity minus realm). `None` until both
    /// have delivered. This is the arrival skew whose interaction with un-cursored drawing WAS the
    /// shake; after the fix it should be small and, more importantly, harmless — both feeds are read
    /// at one cursor regardless.
    pub feed_skew_ticks: Option<i64>,
    /// The DRAWN realm boxes — each realm the client is currently rendering, with its
    /// composited center, streamed extent and body kind. Proves the composed scene is present
    /// (a box appears once its level/delta lands) and LIVE (its center moves as the composed
    /// pose feed overlays the orbit).
    pub realm_boxes: Vec<DevRealmBox>,
    /// THE ORIGIN MARKER (window_lane.md §2.7/§2.11): the realm the current scene is composed
    /// in (canonical `Debug` label) and its epoch — `(origin, origin_epoch)` as the last level
    /// stated them. `None` before the first level. The pixel gates read this: origin == home
    /// realm at login; the epoch bumps EXACTLY once per crossing.
    pub origin: Option<(String, u64)>,
    /// THE SKY THE CLIENT HOLDS (S11): `(generation, stars)` of the whole catalogue it has assembled
    /// and proved, or `None` while it holds no whole sky.
    ///
    /// ★ THE COUNT IS THE CATALOGUE'S, NOT THE DRAWN CLOUD'S. Reporting the held number keeps the
    /// client honest about what it RECEIVED. What it DREW is [`DevState::stars_drawn`], and the two
    /// disagree exactly when the sky is broken — which is the reason the second field exists.
    pub sky: Option<(u64, u64)>,
    /// ★ THE ARTIFACTS THE CLIENT HOLDS (slice 8c stage C4c): how many realms' heads arrived, how
    /// many of those pyramids are whole, the levels and tiles received, and the parts refused by
    /// name — so a flight can prove a client RECEIVED a planet's shape, and what it did not.
    #[serde(default)]
    pub artifacts: DevArtifacts,
    /// ★ THE WEATHER THE CLIENT HOLDS (ruling B147 WA1): per realm, its newest statement's generation, step and age, and
    /// its systems — so a headless run proves a client RECEIVED a planet's storms, and how old they are.
    #[serde(default)]
    pub weather: Vec<DevWeather>,
    /// ★ THE STARS ON SCREEN (owner ruling 2026-09-02 R9 step 1): how many points of light the
    /// renderer's star cloud holds RIGHT NOW. Zero while nothing is drawn.
    ///
    /// MEASURED 2026-09-01: a player stood inside a hull under a black sky while `sky` reported the
    /// whole census, because `sky` counts what the client HOLDS and the cloud had been despawned by a
    /// crossing and never rebuilt. An instrument that reports the held count certifies its own
    /// silence. This field is what a gate must read to say "the sky is drawn".
    ///
    /// Written by the render thread, read by the core thread — one shared counter, like
    /// `dev_commands_dropped`. A client with no renderer reports 0, truthfully.
    pub stars_drawn: u64,
    /// ★ THE TERRAIN ON SCREEN (slice 7): how many terrain chunks the renderer draws right now. Written
    /// by the render thread like `stars_drawn`; 0 with no renderer or no rung flag. The one instrument
    /// a picture gate waits on before it captures a hill.
    pub terrain_chunks_drawn: u64,
    /// The terrain chunks still BUILDING (slice 7): the instrument a picture gate waits on for "the
    /// whole wanted set landed" — `terrain_chunks_drawn ge 1` says the first one did, this says
    /// the last one did. 0 with no renderer or no rung flag.
    pub terrain_chunks_pending: u64,
    /// ★ THE CAMERA-MODE INSTRUMENT (2026-09-06): which view the renderer holds right now —
    /// `"first-person"`, `"third-person"`, or `"none"` in a client with no renderer. Recorded so a
    /// flight can poll it through a hand-over and confirm or refuse a seen flip; the owner reported
    /// one on the twenty-ninth flight and nothing recorded it. What the player SEES, named.
    pub camera_mode: String,
    /// ★ THE STAR PROBE (2026-09-06): the renderer's OWN projection of its brightest drawn stars —
    /// realm, screen x/y through the live camera and projection, and the star law's amplitude. A
    /// sky gate compares its expectation against THIS (the math) and THIS against the pixels (the
    /// raster), so a disagreement is split in one run instead of argued. Empty with no renderer.
    pub star_probe: Vec<DevStarProbe>,
    /// ★ THE TERRAIN STAMP (slice 8p, ruling V14 D8-7): the measured facts the renderer writes on
    /// every picture that draws ground — altitude over the recipe's surface, horizon, radius drawn,
    /// rungs and chunk counts, the star's angles, the biome, the world identity, the tick, and the
    /// ruler it planted. Written by the render thread like `star_probe`; `None` with no renderer,
    /// no rung flag, or no body under the eye. The picture gate recomputes altitude and horizon
    /// from THIS state's own pose and asserts they agree (M8-4).
    pub terrain_stamp: Option<DevTerrainStamp>,
    /// THE CAPTURE FRAME (slice 8 step 6): the renderer's own frame index of the captured
    /// picture this dump sits beside — `None` for a plain poll. Two frames of a recorded pair
    /// state indices one apart.
    #[serde(default)]
    pub capture_frame: Option<u64>,
    /// ★ WHERE THE GALAXY IS (owner ruling 2026-09-02 R1): the origin realm's centre in the galaxy's
    /// frame, in metres, as the gateway last stated it on the realm lane — the anchor the star cloud
    /// is placed by. `None` until the observer chain reaches the galaxy, which is exactly the case
    /// in which no sky is drawn; a gate reads this to tell "the chain never reached the galaxy"
    /// from "the renderer never drew".
    pub sky_anchor: Option<[f64; 3]>,
    /// IS ANYONE STILL SPEAKING FOR THE SKY (S11)? `NeverHeard`, `Confirmed` or `Quiet`, as
    /// [`vd_client::star_sky::sky_watch`] reads it.
    ///
    /// ★ THE STARS STAY ON SCREEN IN ALL THREE. A stale sky is not a wrong sky — stars do not move, so
    /// a quiet lane leaves every one of them exactly where it was. SL1 clause 6 requires a consumer
    /// past its bound to "degrade and SAY SO", and for a picture that cannot go stale, saying so IS the
    /// degradation. Hiding the stars would invent a seam (SL8 names `sprite-cull` and `flicker`) to
    /// honour a law about readings that go wrong, which this one does not.
    ///
    /// ⚠ IT DETECTS ABSENCE, NOT WRONGNESS. A server beating a frozen catalogue reads `Confirmed`, and
    /// must — the gateway folds the sky once at boot, so an unchanging generation is the normal case.
    pub sky_watch: String,
    /// FAULT/diagnosis: composed datagram rows dropped for carrying a PREVIOUS scene epoch
    /// (§2.6.6 `stale_epoch_rows`). Brief at a crossing; steady growth means the feed and the
    /// reliable lane disagree about the current scene.
    pub stale_epoch_rows: u64,
    // The honesty counters, classified so an agent reads them right: a nonzero FAULT
    // counter is a real problem; THROUGHPUT/BENIGN ones are not.
    /// THROUGHPUT: snapshots accepted by the §6.3 gate (proves frames are landing).
    pub snapshots_applied: u64,
    /// THROUGHPUT: REALM frames accepted by the gate (FA-2c) — proves the moving-realm feed is landing
    /// (a `WaitUntil{RealmFramesApplied >= 1}` closed-loop e2e polls this). 0 at walk scale (no movers).
    pub realm_frames_applied: u64,
    /// BENIGN: snapshots dropped as foreign-sub or strictly-stale (the gate working).
    pub stale_frames_dropped: u64,
    /// THROUGHPUT: input datagrams that rode the wire.
    pub sent_input_count: u64,
    /// FAULT: undecodable control/snapshot payloads from the gateway.
    pub decode_errors: u64,
    /// BENIGN (forward-compat): messages of a class/variant not relevant in P1.5,
    /// tolerated without a crash (e.g. a P2 control variant).
    pub ignored: u64,
    /// FAULT: messages from a non-gateway peer — the one-connection invariant tripped.
    pub foreign_peer_drops: u64,
    /// FAULT: delivered poses carrying a non-finite (NaN/Inf) component, sanitized at
    /// ingress. Nonzero means a sender (gateway/shard) is shipping corrupt floats — a
    /// real fault, surfaced (not silently fixed).
    pub nonfinite_poses: u64,
    /// FAULT at steady state / BENIGN right after a removal: entity rows refused by the client's
    /// RESURRECT GUARD (a straggler for an entity the reliable remove message already evicted).
    /// A brief burst after a removal is the unreliable lane draining; GROWTH at steady state means
    /// a shard keeps emitting an entity it told this client was removed — OR the guard is wrongly
    /// armed and the entity is permanently undrawable (the frozen/invisible-figure class). Surfaced
    /// here (audit :304) so `vdctl state` can tell "the shard stopped emitting" from "the client
    /// refused every row it sent".
    pub resurrect_rows_dropped: u64,
    /// BENIGN during a crossing's grace window / FAULT at steady state: rows skipped by the
    /// ONE-SPACE rule, summed across the entity AND realm feeds — a pose stated in a space other
    /// than the one this client stands in. Steady-state growth means a shard ships entities/realms
    /// in a space its observer does not stand in.
    pub foreign_space_rows: u64,
    /// BENIGN during a crossing's grace window: own-entity rows dropped as the ECHO (the old home's
    /// still-draining copy of the leaver in the space just left). Growth OUTSIDE a crossing means
    /// the echo filter is eating live rows.
    pub echo_rows_dropped: u64,
    /// THROUGHPUT: dev-control actions dequeued and applied (incl. Close/Reset).
    pub dev_commands_applied: u64,
    /// FAULT (overload): dev commands shed because the bounded mailbox was full.
    pub dev_commands_dropped: u64,
    pub transfer: DevTransferView,
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    pub(crate) fn sample() -> DevState {
        DevState {
            phase: DevPhase::Active,
            session: Some("sess-1".to_owned()),
            own_entity: Some("ent-7".to_owned()),
            location: Some("System 7".to_owned()),
            render_cursor: Some(101.5),
            universe_tick: Some(101),
            // Distinct from each other AND from `universe_tick`, so a round-trip that dropped or
            // transposed one of the two feed ticks cannot still pass.
            entity_feed_newest_tick: Some(102),
            realm_feed_newest_tick: Some(100),
            entity_windows: Default::default(),
            realm_windows: Default::default(),
            feed_skew_ticks: None,
            entities: vec![DevEntityRow {
                entity: "ent-7".to_owned(),
                pos: [1.0, 2.0, 3.0],
                orient: [0.0, 0.0, 0.0, 1.0],
                authoritative_sub: 0,
                cell: [0, 0, 0],
                frame: "PlanetCentered".to_owned(),
            }],
            realm_boxes: vec![DevRealmBox {
                realm: "Planet(7)".to_owned(),
                parent: Some("System(7)".to_owned()),
                center: [10.0, 0.0, 0.0],
                cell: [0, 0, 0],
                facing: [0.0, 0.0, 0.6, 0.8],
                extent_m: 4.0,
                body_kind: "look".to_owned(),
                luma: None,
                surface: false,
                tier: "Fine".to_owned(),
                newest_tick: Some(100),
                charter: Some(DevBodyCharter {
                    gravity_mm_s2: 9_818,
                    bulk_density_kgm3: 5_513,
                    insolation_q12: 3_065,
                    t_eq_mk: 236_785,
                    flags: 1_027,
                }),
            }],
            origin: Some(("System(7)".to_owned(), 1)),
            sky: None,
            artifacts: DevArtifacts::default(),
            weather: vec![DevWeather {
                realm: "Planet(7)".to_owned(),
                generation: 3,
                step: 8,
                at: 300,
                systems: 2,
                lows: 1,
            }],
            stars_drawn: 0,
            terrain_chunks_drawn: 0,
            terrain_chunks_pending: 0,
            camera_mode: camera_mode_name(CAMERA_MODE_NONE).to_owned(),
            star_probe: Vec::new(),
            capture_frame: Some(4242),
            terrain_stamp: Some(DevTerrainStamp {
                realm: "Planet(7)".to_owned(),
                rung_min: 0,
                rung_max: 3,
                chunks_per_rung: vec![(0, 100), (3, 69)],
                surface_m: 6_370_001.5,
                altitude_m: 3.4,
                horizon_m: 6_582.0,
                horizon_dip_deg: 0.06,
                drawn_radius_m: 372.0,
                chunk_nearest_m: 12.5,
                chunk_farthest_m: 401.0,
                chunks_drawn: 169,
                chunks_pending: 2,
                chunks_urgent: 0,
                chunks_revealed: 0,
                urgent_per_rung: vec![(1, 2)],
                urgent_frames: 4,
                frames: 600,
                built_chunks: 700,
                build_nanos: 2_800_000_000,
                build_peak_nanos: 31_000_000,
                build_peak_key: "F0 r3 (12, 34, 5)".to_owned(),
                harvested: 690,
                harvest_full: 12,
                harvest_nanos: 700_000_000,
                parent_hits: 5_000,
                parent_builds: 600,
                parent_waits: 40,
                no_body: 1,
                outside: 2,
                submitted: 705,
                awaiting_artifact: 9,
                artifact_rebuilds: 1,
                awaiting_keys: vec!["PosX 0 4000 4000 3: tiles [(0, 2, 2)]".to_owned()],
                missing_tiles: vec![],
                empty_chunks: 4,
                empty_keys: vec!["PosX 4 12 9 269".to_owned()],
                hole_columns: 2,
                hole_keys: vec!["PosX 6 984 1157 66".to_owned()],
                margin_missing: 5,
                stale_builds: 3,
                rough_builds: 6,
                rough_upgrades: 5,
                rough_resident: 1,
                coarse_per_rung: vec![(6, 2)],
                stand_ins_per_rung: vec![(6, 2, 1)],
                chunks_hidden: 0,
                lattice_edge: 1216,
                eyes: vec![("Planet(7)".to_owned(), 3.4)],
                eye_cell: [0, 0, 0],
                eye_offset_m: [0.0, 0.0, 0.0],
                eye_tier: "Fine".to_owned(),
                body_branches: vec![],
                artifact_expected: Some([0xD1, 0xD2]),
                artifact_held: None,
                lead_m: 0.0,
                build_rate_per_s: 0.0,
                eye_speed_mps: 0.0,
                ask_horizon_m: Vec::new(),
                land_latency_s: 0.0,
                ahead_m: 0.0,
                passing: 0,
                passed: 0,
                ahead_only: 0,
                passed_withdrawn: 0,
                card_boxes: 11,
                card_nanos: 22_000_000,
                card_budget_nanos: 33_000_000,
                card_per_box_ms: 2.0,
                card_boxes_per_frame: 2.75,
                card_capacity_per_s: 91.0,
                card_device_timed: true,
                card_judged: 44,
                card_stood_down: 4,
                frame_peak_ms: 33.4,
                frame_work_ns: Vec::new(),
                morph_fallbacks: 3,
                morph_seam: 0,
                vertices: 2_000_000,
                sea_vertices: 0,
                bytes_drawn: 90_000_000,
                shadow_casters: 52,
                shadow_bytes: 15_000_000,
                eye_body_m: [6_371_000.0, 2.0, 3.0],
                camera_body_xyzw: [0.0, 0.0, 0.6, 0.8],
                hud_rect_px: [10.0, 10.0, 900.0, 170.0],
                frame_ms: 34.0,
                passes_ms: vec![("main_opaque_pass_3d".to_owned(), 1.5, 20.0)],
                star: Some(DevStarAngles {
                    direction_body: [0.0, 0.0, 1.0],
                    elevation_deg: 15.0,
                    off_nose_deg: 120.0,
                }),
                biome: "Grassland".to_owned(),
                world: "0x1234abcd".to_owned(),
                tick: Some(101),
                ruler: Some(DevRuler {
                    centre_m: [1.0, -2.0, -15.0],
                    radius_m: 0.55,
                    distance_m: 15.2,
                    rung: 0,
                    cell_m: 1.0,
                }),
                ladders_forgotten: 2,
                last_forget: Some(DevLadderForget {
                    realm: "Planet(7)".to_owned(),
                    frame: 900,
                    held: 7153,
                    pending: 0,
                    rows: 1,
                    still_a_parent: false,
                }),
                scene_swaps: 1,
                swap: Some(DevSceneSwap {
                    yaw: 3.01,
                    pitch: 0.48,
                    from: Some("Planet(7)".to_owned()),
                    to: Some("Hull(9)".to_owned()),
                    rows: 1,
                    prev_origin_row: false,
                    own_frame: "PlanetCentered(7)".to_owned(),
                }),
                band_releases: 3,
                last_release: Some(DevBandRelease {
                    realm: "Planet(7)".to_owned(),
                    frame: 901,
                    released: 7153,
                    descent: true,
                    eye_before: Some([1.0, 2.0, 3.0]),
                    eye_after: [4.0, 5.0, 6.0],
                    lead_offset_m: 0.5,
                    wanted_before: 7288,
                    wanted_after: 512,
                    rows: 11,
                    lead_rows: 11,
                    origin: "Hull(9)".to_owned(),
                    own_frame: "ShipLocal(9)".to_owned(),
                    own_lead_frame: "PlanetCentered(7)".to_owned(),
                }),
                eye_foreign_frames: 4,
                eye_refusals: 2,
                eye_jump_m: 0.125,
                eye_step_m: 0.25,
                sky: None,
                frame_cost: Some(DevFrameCost {
                    window_px: [2560, 1440],
                    scale: 2.0,
                    focused: true,
                    occluded: false,
                    placements: 6460,
                    placements_moved: 0,
                    pipelines_ready: 214,
                    pipelines_waiting: 0,
                    pipelines_failed: 0,
                }),
                reconstruction: Some(DevReconstruction {
                    jitter_px: [0.25, -0.125],
                    render_px: [1284, 720],
                    display_px: [2568, 1440],
                    resets: [1, 0, 0, 0],
                    clock: 64,
                    phases: 32,
                }),
                last_gap: Some(DevBandGap {
                    realm: "Planet(7)".to_owned(),
                    frame: 902,
                    urgent: 2,
                    misses: vec![DevBandMiss {
                        key: "F0 r3 (12, 34, 5)".to_owned(),
                        rung: 3,
                        was: "absent".to_owned(),
                        near_drawn_m: 6_401.0,
                        territory_m: Some(6_957.0),
                        horizon_m: 6_582.0,
                        drawn_urgent: true,
                    }],
                    descent: true,
                    drift_m: 0.51,
                    step_m: 0.5,
                    since_descent_s: 0.36,
                    lead_m: 0.14,
                    body_radius_m: 6_371_000.0,
                    body_distance_m: 6_371_002.0,
                }),
            }),
            sky_anchor: None,
            // A fixture has heard no beat (S11).
            sky_watch: "NeverHeard".to_owned(),
            stale_epoch_rows: 8,
            snapshots_applied: 4,
            realm_frames_applied: 3,
            stale_frames_dropped: 1,
            sent_input_count: 9,
            decode_errors: 0,
            ignored: 0,
            foreign_peer_drops: 0,
            nonfinite_poses: 0,
            // Distinct non-zero values so a round-trip that dropped or transposed one of the three
            // row-drop counters cannot still pass (the same discipline as the feed ticks above).
            resurrect_rows_dropped: 5,
            foreign_space_rows: 6,
            echo_rows_dropped: 7,
            dev_commands_applied: 2,
            dev_commands_dropped: 0,
            transfer: DevTransferView::None,
        }
    }

    #[test]
    fn devstate_roundtrips_through_json_with_string_ids() {
        let state = sample();
        let json = serde_json::to_string(&state).expect("encode");
        // ids are strings (u128 cannot ride a JSON number).
        assert!(json.contains("\"session\":\"sess-1\""));
        assert!(json.contains("\"location\":\"System 7\""));
        // The orientation quat rides each row (x,y,z,w) — the identity here.
        assert!(json.contains("\"orient\":[0.0,0.0,0.0,1.0]"));
        // The drawn realm box rides its realm id + composited center + streamed extent + body kind.
        assert!(json.contains("\"realm\":\"Planet(7)\""));
        assert!(json.contains("\"extent_m\":4.0"));
        assert!(json.contains("\"facing\":[0.0,0.0,0.6,0.8]"));
        assert!(json.contains("\"body_kind\":\"look\""));
        // The origin marker rides as (label, epoch) — the pixel gates' J1 surface.
        assert!(json.contains("\"origin\":[\"System(7)\",1]"));
        assert!(json.contains("\"stale_epoch_rows\":8"));
        // The terrain stamp rides whole: its nested star angles and ruler included.
        assert!(json.contains("\"altitude_m\":3.4"));
        assert!(json.contains("\"off_nose_deg\":120.0"));
        assert!(json.contains("\"radius_m\":0.55"));
        assert!(json.contains("\"chunks_per_rung\":[[0,100],[3,69]]"));
        assert!(json.contains("\"urgent_per_rung\":[[1,2]]"));
        assert!(json.contains("\"urgent_frames\":4"));
        assert!(json.contains("\"harvest_full\":12"));
        assert!(json.contains("\"bytes_drawn\":90000000"));
        assert!(json.contains("\"shadow_casters\":52"));
        assert!(json.contains("\"shadow_bytes\":15000000"));
        assert!(json.contains("\"eye_body_m\":[6371000.0,2.0,3.0]"));
        assert!(json.contains("\"camera_body_xyzw\":[0.0,0.0,0.6,0.8]"));
        assert!(json.contains("\"hud_rect_px\":[10.0,10.0,900.0,170.0]"));
        assert!(json.contains("\"frame_ms\":34.0"));
        assert!(json.contains("\"passes_ms\":[[\"main_opaque_pass_3d\",1.5,20.0]]"));
        assert!(json.contains("\"parent_waits\":40"));
        // ★ THE LANE's REFUSALS ride the stamp, and the two artifact words.
        assert!(json.contains("\"awaiting_artifact\":9"));
        assert!(json.contains("\"artifact_rebuilds\":1"));
        assert!(json.contains("\"awaiting_keys\":[\"PosX 0 4000 4000 3: tiles [(0, 2, 2)]\"]"));
        assert!(json.contains("\"empty_chunks\":4"));
        assert!(json.contains("\"empty_keys\":[\"PosX 4 12 9 269\"]"));
        assert!(json.contains("\"hole_columns\":2"));
        assert!(json.contains("\"hole_keys\":[\"PosX 6 984 1157 66\"]"));
        assert!(json.contains("\"margin_missing\":5"));
        assert!(json.contains("\"stale_builds\":3"));
        assert!(json.contains("\"lattice_edge\":1216"));
        assert!(json.contains("\"artifact_expected\":[209,210]"));
        assert!(json.contains("\"artifact_held\":null"));
        // ★ THE BOARDING INSTRUMENT rides the stamp: the forget count, the last forget and the
        // facing the view took at the last scene swap.
        assert!(json.contains("\"ladders_forgotten\":2"));
        assert!(json.contains("\"still_a_parent\":false"));
        assert!(json.contains("\"scene_swaps\":1"));
        assert!(json.contains("\"prev_origin_row\":false"));
        assert!(json.contains("\"own_frame\":\"PlanetCentered(7)\""));
        assert!(json.contains("\"band_releases\":3"));
        assert!(json.contains("\"own_lead_frame\":\"PlanetCentered(7)\""));
        assert!(json.contains("\"lead_offset_m\":0.5"));
        assert!(json.contains("\"eye_foreign_frames\":4"));
        assert!(json.contains("\"eye_refusals\":2"));
        assert!(json.contains("\"eye_jump_m\":0.125"));
        assert!(json.contains("\"eye_step_m\":0.25"));
        // ★ THE RECONSTRUCTION'S ROW rides the stamp (the temporal path's T2).
        assert!(json.contains("\"jitter_px\":[0.25,-0.125]"));
        assert!(json.contains("\"display_px\":[2568,1440]"));
        assert!(json.contains("\"resets\":[1,0,0,0]"));
        assert!(json.contains("\"transfer\":{\"kind\":\"none\"}"));
        // The three row-drop honesty counters ride the surface (audit :304 — a wrongly-armed
        // resurrect guard must be VISIBLE to `vdctl state`), each with its distinct sample value.
        assert!(json.contains("\"resurrect_rows_dropped\":5"));
        assert!(json.contains("\"foreign_space_rows\":6"));
        assert!(json.contains("\"echo_rows_dropped\":7"));
        let back: DevState = serde_json::from_str(&json).expect("decode");
        assert_eq!(back, state);
    }

    #[test]
    fn phase_serializes_snake_case() {
        assert_eq!(
            serde_json::to_string(&DevPhase::AwaitingSubscription).expect("encode"),
            "\"awaiting_subscription\""
        );
    }

    /// A frame-cost row written before the pipeline meter existed (G-NO-STALL, 2026-10-02) reads both counts as
    /// nought: the kept runs of earlier flights still decode.
    #[test]
    fn a_frame_cost_row_without_the_pipeline_meter_reads_nought() {
        let older = r#"{"window_px":[2560,1440],"scale":2.0,"focused":true,"occluded":false,
            "placements":6460,"placements_moved":0}"#;
        let row: DevFrameCost = serde_json::from_str(older).expect("an older row decodes");
        assert_eq!(row.pipelines_ready, 0);
        assert_eq!(row.pipelines_waiting, 0);
        assert_eq!(row.pipelines_failed, 0);
        assert_eq!(row.placements, 6460);
    }
}

/// THE TERRAIN STAMP (slice 8p; see `DevState::terrain_stamp`): what the renderer measured about
/// the ground it drew, at the frame the state was sampled.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DevTerrainStamp {
    /// The body under the eye, as `{:?}` of its `RealmId`.
    pub realm: String,
    /// The finest and the coarsest rung on screen (slice 8 step 2: every ring from the eye to the
    /// horizon), and how many chunks each rung draws, finest first.
    pub rung_min: u8,
    pub rung_max: u8,
    pub chunks_per_rung: Vec<(u8, u64)>,
    /// The recipe's surface radius under the eye, in metres, and the eye's height over it.
    pub surface_m: f64,
    pub altitude_m: f64,
    /// The smooth-sphere horizon of the sphere through the surface under the eye, from the eye's
    /// height over it: the distance along the line of sight, in metres, and its dip below level,
    /// in degrees.
    pub horizon_m: f64,
    pub horizon_dip_deg: f64,
    /// How far the ladder reaches, in metres: the horizon from the eye's height plus the horizon of
    /// the recipe's tallest ground (a peak behind the geometric horizon is still drawn).
    pub drawn_radius_m: f64,
    /// The nearest and farthest drawn chunk's origin from the eye, in metres (0 while none).
    pub chunk_nearest_m: f64,
    pub chunk_farthest_m: f64,
    /// THE DRAWN CAMERA (slice 8 step 6, the pop detector): the eye the frame was drawn from, in
    /// the body's own frame, metres, and the camera's rotation in that frame (x, y, z, w) — the
    /// camera the pixel model reconstructs for a frame, so two consecutive frames reproject into
    /// one another and a pixel's rung can be compared before and after a boundary crossed it.
    pub eye_body_m: [f64; 3],
    pub camera_body_xyzw: [f64; 4],
    /// Chunks on screen and still building — the same two counts the wait fields read.
    pub chunks_drawn: u64,
    pub chunks_pending: u64,
    /// THE BAND'S GAP (slice 8 step 4): wanted chunks inside their rung's own territory (nearer
    /// than its switch distance) that are NOT resident this frame. Zero means the ground the
    /// picture draws now is complete; M8-1 reads it every frame on a moving eye.
    pub chunks_urgent: u64,
    /// THE REVEALS' GAP: wanted chunks of peaks PAST the horizon (the skyline admits them) that
    /// are not resident — a peak the eye sees before it is built, which no lead predicts; the
    /// pop detector's, not the band's.
    pub chunks_revealed: u64,
    /// THE BAND'S GAP PER RUNG: `chunks_urgent` split by rung (rungs with no gap absent).
    pub urgent_per_rung: Vec<(u8, u64)>,
    /// THE FRAMES WITH A GAP since the client started: a gate reads the difference across a leg,
    /// so no frame escapes a poll (ruling V14 M8-1: never incomplete for one FRAME).
    pub urgent_frames: u64,
    /// THE THREE RATES' COUNTERS since the client started (M8-2a, ruling V15): the frames the
    /// terrain system ran (every frame, ground or none), the jobs the workers ran (with or
    /// without a geometry) and the wall nanoseconds they spent (a wait on a sibling's parent
    /// build included), the chunks the engine harvested, and the harvests that filled their
    /// per-frame cap. A gate reads the differences across a leg.
    pub frames: u64,
    pub built_chunks: u64,
    pub build_nanos: u64,
    /// ★ THE WORST SINGLE CHUNK (2026-09-16, the walk-gap measurement): the longest wall time ONE
    /// chunk's build took since the client started, in nanoseconds, and the key of that chunk.
    /// `build_nanos` is a SUM, so a single thirty-millisecond chunk hides inside a mean of
    /// fourteen; a flight differences these two across an interval to say whether one dense chunk
    /// held the band open. Empty and zero while nothing is built.
    pub build_peak_nanos: u64,
    pub build_peak_key: String,
    pub harvested: u64,
    pub harvest_full: u64,
    /// The main thread's nanoseconds in the harvest loop since the client started (M8-2a): the
    /// cost of an upload, against the frame.
    pub harvest_nanos: u64,
    /// THE PARENT CACHE's counts since the client started (M8-2a): claims served from the cache,
    /// claims that built a parent, claims that waited on a build in flight.
    pub parent_hits: u64,
    pub parent_builds: u64,
    pub parent_waits: u64,
    /// ★ THE LANE's REFUSALS since the client started (the far-view ship's first flights,
    /// 2026-09-20: the owner saw a globe of six chunks under an artifact and nothing here said
    /// why): requests refused for a realm with no body, for a key outside the body's ladder, and
    /// for a field not whole yet (`awaiting_artifact`: the head not here at the stated digest, a
    /// level assembling, a tile the stencil reads missing); the jobs submitted; and the realms
    /// rebuilt when their artifact arrived over recipe-built chunks.
    pub no_body: u64,
    pub outside: u64,
    pub submitted: u64,
    pub awaiting_artifact: u64,
    pub artifact_rebuilds: u64,
    /// ★ THE HOLE INSTRUMENT (the owner's coast flight, 2026-09-20): the requests refused for the
    /// artifact THIS FRAME, named with the tiles they wait for (`face rung x y z: tiles …`, capped),
    /// the chunks ever harvested with no triangle, and the ones harvested empty this frame, named
    /// (capped). A chunk built empty counts as drawn everywhere else, and the eye sees through the
    /// ground there.
    pub awaiting_keys: Vec<String>,
    /// ★ THE MISSING TILES this frame's awaiting chunks wait for, `(face, tx, ty, chunks)`, the
    /// most-waited first, capped at sixteen (2026-09-22, the on-foot ground).
    #[serde(default)]
    pub missing_tiles: Vec<(u8, u32, u32, u32)>,
    pub empty_chunks: u64,
    pub empty_keys: Vec<String>,
    /// ★ THE HOLE COLUMNS NOW: chunk columns of the realm under the eye whose every resident
    /// slice holds no triangle (the count and the first few, by their empty key), and the
    /// wanted chunks of the MARGIN class not resident (the urgent and the revealed gaps have
    /// their own fields above).
    pub hole_columns: u64,
    pub hole_keys: Vec<String>,
    pub margin_missing: u64,
    /// Chunks refused when they landed built on another artifact than the lane holds.
    pub stale_builds: u64,
    /// ★ THE ROUGH GROUND (ruling B86 item 7): chunks harvested on it (a fine tile not landed), chunks built again on
    /// the fine ground once their tiles landed, and the realm's resident chunks on it now.
    #[serde(default)]
    pub rough_builds: u64,
    #[serde(default)]
    pub rough_upgrades: u64,
    #[serde(default)]
    pub rough_resident: u64,
    /// ★ THE RESIDENT CHUNKS BUILT ON THE 128 m GROUND UNDER THE 16 m LEVEL (ruling B95) by rung — a 16 m tile they read had not
    /// landed; the lake's walls between rungs 5 and 6 (DEFERRED's player-view defects (c)) read against it.
    #[serde(default)]
    pub coarse_per_rung: Vec<(u8, u64)>,
    /// ★ THE STAND-INS STILL DRAWN by rung, each `(rung, drawn, covered)` — a stand-in stands unsunk at its own height until it
    /// is covered (`vd_client::stand_in`); one never covered stands over the finer ground for good (the lake's walls, DEFERRED's
    /// player-view defects (c)).
    #[serde(default)]
    pub stand_ins_per_rung: Vec<(u8, u64, u64)>,
    /// ★ THE DRAWN CHUNKS LEFT OUT OF THE PICTURE (ruling B89): held, but hidden by the nearer ground from the eye and the
    /// eye ahead.
    #[serde(default)]
    pub chunks_hidden: u64,
    /// The macro lattice's edge in nodes of the body under the eye as the lane holds it (zero
    /// for a body with none): what the level a rung reads is derived from.
    pub lattice_edge: u32,
    /// ★ EVERY BODY THE LANE DESCENDS THIS FRAME with the eye's altitude over it, metres
    /// (2026-09-22): the realm the stamp names is the lowest of these; a realm the pilot stands in
    /// that is NOT in this list has no body in the lane, and draws nothing.
    pub eyes: Vec<(String, f64)>,
    /// ★ THE EYE ON THE LATTICE as the camera placed it this frame (2026-09-22): its cell, its
    /// offset in metres, its tier; and per drawn body the row's tier and the reduction branch the
    /// draw centre took (`far`, `lattice`, `flat`).
    pub eye_cell: [i64; 3],
    pub eye_offset_m: [f64; 3],
    pub eye_tier: String,
    pub body_branches: Vec<(String, String, String)>,
    /// The artifact the body under the eye STATES (the digest off its look bag) and the one the
    /// lane HOLDS for it (the head that arrived) — equal when the lane builds on the field, and
    /// the two words that say which side is missing when it does not.
    pub artifact_expected: Option<[u64; 2]>,
    pub artifact_held: Option<[u64; 2]>,
    /// THE LEAD the band ran on this frame, in metres: how far the freshest delivered eye stands
    /// from the drawn eye in the body's frame (one interpolation buffer of the eye's motion
    /// through the body — a pilot inside a flying hull stands still in the hull and moves through
    /// the planet). Zero on a still stand.
    pub lead_m: f64,
    /// ★ THE BOUNDED ASK (ruling F9 item 1): what the client measured about its builders and its
    /// own motion this frame, and what the ask was bounded to.
    ///
    /// `build_rate_per_s` is the builders' CAPACITY — the worker count over the mean wall time of
    /// a build, smoothed — never the chunks they happened to finish. `eye_speed_mps` is the eye's
    /// speed through the body under it, the lead's metres over the interpolation buffer's seconds
    /// (two delivered poses, SL10 clause 7). `ask_horizon_m` is each rung's DELIVERABLE HORIZON in
    /// metres, finest first: how far that rung is asked for. EMPTY while the bound does not bind,
    /// which is the tier rule's own switch distances and the ladder every earlier flight flew.
    pub build_rate_per_s: f64,
    pub eye_speed_mps: f64,
    pub ask_horizon_m: Vec<f64>,
    /// ★ SPEED-AWARE LOADING (ruling B380): what the descent asked ahead of the eye. `land_latency_s` is the MEASURED
    /// median seconds from a piece's request at the path's class to its harvest (nought before any landed); `ahead_m` the
    /// distance from the drawn eye to the eye ahead in the body under the eye — the eye carried at its held speed over
    /// that latency, never past the drawn ground (nought where the lead alone runs: a still eye, `VD_SPEED_LEAD=0`, or a
    /// latency within the buffer). `passing` counts the wanted pieces the eye will have left before they could land,
    /// `passed` those of them the last walk left unasked under drawn ground, `ahead_only` the pieces the eye ahead alone
    /// wants, and `passed_withdrawn` the pending pieces withdrawn as passed since the client started.
    #[serde(default)]
    pub land_latency_s: f64,
    #[serde(default)]
    pub ahead_m: f64,
    #[serde(default)]
    pub passing: u64,
    #[serde(default)]
    pub passed: u64,
    #[serde(default)]
    pub ahead_only: u64,
    #[serde(default)]
    pub passed_withdrawn: u64,
    /// ★ THE CARD AS A SECOND BUILDER (ruling F9 item 2): what the card built and what it was
    /// allowed, since the client started. `card_boxes` counts the chunks the card sampled and the
    /// worker handed to the same geometry step; `card_nanos` is the wall time those boxes took on
    /// the card; `card_budget_nanos` is the time the frames GRANTED the card (its share of every
    /// frame). A gate reads the differences across a leg, so a leg states the card's own rate and
    /// how much of its budget it used. All three are zero where no card builds — an untrusted GPU,
    /// or `VD_TERRAIN_GPU=0`.
    pub card_boxes: u64,
    pub card_nanos: u64,
    pub card_budget_nanos: u64,
    /// The card's MEASURED time for one box, smoothed, in milliseconds, and how many boxes this
    /// frame's own budget allows at that time. Zero while no card builds.
    pub card_per_box_ms: f64,
    pub card_boxes_per_frame: f64,
    /// THE CARD'S OWN CAPACITY, chunks a second — the smaller of what its pipeline carries and what
    /// its share of every second pays for. This is the number the bounded ask adds to the workers'
    /// own, so a flight can say how much of the horizon the card bought.
    pub card_capacity_per_s: f64,
    /// WHETHER THE CARD'S TIME IS THE DEVICE'S OWN READING (its timestamps) or the host's wall
    /// clock around the submit. The budget rations the card's time, so which clock measured it is
    /// part of the measurement.
    pub card_device_timed: bool,
    /// ★ THE STAND-DOWN RULE (the owner's step after Step 15): how many frames judged the queue
    /// for the card, and how many of them STOOD IT DOWN because the CPU workers could finish the
    /// queue before that ground reaches the screen. A card that builds nothing on a still stand
    /// says so here, and a gate reads the difference across a leg. Both are zero where no card
    /// builds at all.
    pub card_judged: u64,
    pub card_stood_down: u64,
    /// THE WORST SINGLE FRAME of the last second, in milliseconds: the terrain system times the
    /// gap between its own runs, which is the frame. The engine's `frame_ms` is a SMOOTHED
    /// average and hides one long frame; a second builder on the renderer's own device is judged
    /// by exactly that frame, so the peak is stated beside the mean.
    pub frame_peak_ms: f32,
    /// ★ THE FRAME'S OWN WORK, piece by piece, since the client started: the piece's name, the
    /// wall NANOSECONDS it cost in all, its worst SINGLE FRAME, and how many times it RAN. The
    /// pieces are the builders' throughput read, the bounded ask's arithmetic, the wanted set's
    /// DESCENT and the crossfade materials' rewrite. A gate reads the differences across a leg,
    /// so a frame rate that falls with the bound on names its own cause.
    pub frame_work_ns: Vec<(String, u64, u64, u64)>,
    /// The geomorph's counts over the drawn chunks (slice 8 step 3): vertices whose morph
    /// target fell back to the coarser field (no parent triangle on their radial within the
    /// sink bound), vertices on a face seam (the field by rule), and vertices in all.
    pub morph_fallbacks: u64,
    pub morph_seam: u64,
    pub vertices: u64,
    /// ★ THE SEA SHEETS' VERTICES over the drawn chunks (the speed step, part ten: the sheet's thinning over the deep sea).
    #[serde(default)]
    pub sea_vertices: u64,
    /// The drawn chunks' mesh bytes as the engine uploads them (M8-2's census) — the built mesh,
    /// so under the flat-shading switch (vertices duplicated per face) they count the duplicates
    /// while `vertices` counts the library's.
    pub bytes_drawn: u64,
    /// THE SHADOW LADDER (D8-8's shadow cost): the coarse casters on the shadow layer, and
    /// their bytes on the GPU.
    pub shadow_casters: u64,
    pub shadow_bytes: u64,
    /// THE OVERLAY'S RECTANGLE in the picture, pixels (left, top, right, bottom): where the HUD
    /// drew its lines this frame — the one part of a picture that legitimately differs between
    /// two runs of one code (its tick readout), so a picture compare leaves it out. Zero when no
    /// HUD drew.
    pub hud_rect_px: [f32; 4],
    /// THE FRAME'S ANATOMY (D8-8's product form, MEASURED before it is built): the frame's time
    /// in milliseconds, smoothed by the engine's own frame-time diagnostic.
    pub frame_ms: f32,
    /// Each render pass's time this frame, smoothed: (the pass, its CPU milliseconds encoding
    /// it, its GPU milliseconds running it — zero where the GPU offers no timestamps). What a
    /// frame is made of: the prepass, the shadows, the main pass, the copy out.
    pub passes_ms: Vec<(String, f32, f32)>,
    /// The star the ground is lit by, or `None` when a work light stands in (no luminous row).
    pub star: Option<DevStarAngles>,
    /// The biome under the eye, as the recipe names it.
    pub biome: String,
    /// The world identity the client declared (the generator tag), as hex.
    pub world: String,
    /// The freshest delivered universe tick at the frame.
    pub tick: Option<u64>,
    /// The ruler ball, when the centre ray met the ground within the drawn radius.
    pub ruler: Option<DevRuler>,
    /// ★ THE BOARDING INSTRUMENT (2026-09-14, the walk-aboard blank): how many times the terrain
    /// has FORGOTTEN a realm's ladder because that realm's row was absent from a frame's scene.
    /// A forget releases every chunk of that realm, so a pilot who boards a hull and loses the
    /// planet's row for one frame rebuilds the whole band. The count runs from the client's start.
    pub ladders_forgotten: u64,
    /// The last forget, with what it cost.
    pub last_forget: Option<DevLadderForget>,
    /// ★ THE SCENE SWAP the view last took (the same instrument): how many swaps the camera has
    /// taken since the client started, and what the last one read.
    pub scene_swaps: u64,
    pub swap: Option<DevSceneSwap>,
    /// ★ THE BOARDING INSTRUMENT, second half (2026-09-14): how many FRAMES released more than a
    /// handful of one realm's chunks at once, and what the last such frame read. A forget is not
    /// the only way a band dies: a wanted set computed from an eye in the wrong frame releases
    /// every drawn chunk through the ordinary release loop, with no forget at all.
    pub band_releases: u64,
    pub last_release: Option<DevBandRelease>,
    /// ★ THE FOREIGN EYE (2026-09-14): the frames whose own pose was stated in a realm's frame
    /// other than the one the picture is composed in. The descent refuses such a frame, so the
    /// count is how long the pilot's own pose and the picture's origin disagreed — a boarding
    /// crossing whose level lands a beat after the pose does.
    pub eye_foreign_frames: u64,
    /// ★ THE CAMERA'S OWN REFUSAL (2026-09-15): how many frames the CAMERA refused the own pose
    /// because it was stated in a realm other than the one the picture is composed in, and placed
    /// the eye it last placed instead. The terrain's `eye_foreign_frames` counts the same
    /// disagreement at either cursor; this counts the frames the eye itself was held.
    pub eye_refusals: u64,
    /// ★ THE JUMP AND ITS BOUND (the same instrument): the largest distance the placed eye moved
    /// in ONE frame, and the largest distance the DELIVERED own pose moved in one frame, both in
    /// metres and both measured only between two readings of ONE realm's frame. The eye may never
    /// jump farther than the pilot was delivered — before the refusal a boarding read the planet's
    /// whole radius here against a walking step.
    pub eye_jump_m: f64,
    pub eye_step_m: f64,
    /// ★ THE BAND'S LAST GAP (2026-09-16, the walk-gap measurement): the last frame whose band
    /// went incomplete, and what was missing on it. The stamp is polled every forty-five
    /// milliseconds and a gap lasts ONE frame, so `chunks_urgent` alone misses most of them; this
    /// row is LATCHED and a flight reads it whenever `urgent_frames` moved.
    pub last_gap: Option<DevBandGap>,
    /// ★ THE SKY ON THIS FRAME (slice 8s): which body's air the eye got, its shell, the eye's radius
    /// from that body's centre, the render mode, the control knob, the sun disc, and the derived
    /// Rayleigh coefficient against Bruneton's Earth value. `None` while no body with air is in
    /// the window (an airless stand, or the sky switched off).
    pub sky: Option<DevSkyStamp>,
    /// ★ THE FRAME'S COST AS THE WINDOW PAYS IT (2026-09-24, the window's heat): the window's
    /// own pixels and focus, and how many chunk placements this frame wrote and how many of them
    /// changed a value. Absent in a state from an older client.
    #[serde(default)]
    pub frame_cost: Option<DevFrameCost>,
    /// ★ THE RECONSTRUCTION'S ROW (the temporal path's T2): the frame's jitter, its two picture sizes
    /// and the history's restarts — written by the headless capture onto the frame's own stamp. Absent
    /// without the reconstruction, and in a state from an older client.
    #[serde(default)]
    pub reconstruction: Option<DevReconstruction>,
}

/// ★ THE RECONSTRUCTION'S ROW on [`DevTerrainStamp`] (the temporal path's T2; the design §12.3): what
/// the frame's render picture sampled and how often the history restarted — what the gates need to
/// reproject a jittered picture exactly and to count G-RESET.
///
/// Example: the hull flies the 240 m/s leg under `VD_TEMPORAL=1 VD_RENDER_SCALE=0.5`; frame 1 706's row
/// reads the jitter `[0.25, -0.1667]` (render pixel `i` sampled the scene at `i + 0.5 + jitter`), the
/// render picture 1 284 × 720, the display picture 2 568 × 1 440, and the resets `[1, 0, 0, 0]` — the
/// first frame's, and none on the leg.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct DevReconstruction {
    /// The projection's offset of the frame's render picture, in render pixels.
    pub jitter_px: [f32; 2],
    /// The render picture's size (the grid the main passes draw).
    pub render_px: [u32; 2],
    /// The display picture's size (the reconstruction's output).
    pub display_px: [u32; 2],
    /// The history's restarts by cause since the client's start: the first frame, a lost device, a
    /// new display size, a tool's jump.
    pub resets: [u64; 4],
    /// ★ THE JITTER'S CLOCK (the design §12.2, the converged still): the frames since the history last
    /// restarted — the phase is this count modulo [`Self::phases`].
    #[serde(default)]
    pub clock: u32,
    /// The jitter's phases a cycle at this frame's render scale (⌈8 ÷ s²⌉).
    #[serde(default)]
    pub phases: u32,
}

/// ★ THE FRAME'S COST ROW on [`DevTerrainStamp`] (2026-09-24, the window's heat). Every earlier
/// frame number came from the headless capture (1284 × 720, paced at 60 Hz); this row says what
/// the window itself draws, so a reading states which picture it measured.
///
/// Example: a pilot holds a hull still over the home planet in a Retina window. The row reads
/// `window_px` 2560 × 1440 at `scale` 2, `focused` true, and `placements` 6 460 with
/// `placements_moved` 0 — every chunk was written and none moved.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct DevFrameCost {
    /// The window's drawn size in PHYSICAL pixels (zero in the headless capture: no window).
    pub window_px: [u32; 2],
    /// The window's scale factor (physical pixels per logical pixel).
    pub scale: f32,
    /// Whether the window has the keyboard focus, and whether the system reports it hidden.
    pub focused: bool,
    pub occluded: bool,
    /// The chunk placements written this frame (drawn chunks, casters and twins), and how many
    /// of them changed the placement's value.
    pub placements: u64,
    pub placements_moved: u64,
    /// ★ THE PIPELINE METER (G-NO-STALL, ruling B33, 2026-10-02): the engine's cached pipelines READY at the end of the
    /// newest rendered frame, and those still WAITING (queued or compiling). A ready count that grows after the
    /// pre-roll, or any that waits, is a pipeline compiled in the middle of play. Nought on a stamp written before the
    /// meter existed.
    #[serde(default)]
    pub pipelines_ready: u64,
    #[serde(default)]
    pub pipelines_waiting: u64,
    /// ★ G-PIPELINES-OK (the move to Bevy 0.20, UP3 item 15): the cached pipelines that FAILED to build (a shader the
    /// device or the translator refused). Every stand on every path must read nought; nought on an older stamp.
    #[serde(default)]
    pub pipelines_failed: u64,
}

/// THE SKY'S ROW on [`DevTerrainStamp`] (slice 8s).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DevSkyStamp {
    pub realm: String,
    pub bottom_m: f64,
    pub top_m: f64,
    pub eye_r_m: f64,
    pub raymarched: bool,
    /// The lookup mode's far distance for the air in front of the ground, metres (S5): the drawn
    /// radius, set per frame, so the table reaches as far as the drawn ground.
    pub lut_far_m: f64,
    pub flat: bool,
    /// Whether `VD_SKY_PICK` held the pick on this body (S6's measurement knob).
    pub pick_held: bool,
    pub sun_disk_deg: f64,
    pub rayleigh_ratio: f64,
    pub ozone: bool,
}

/// ONE FRAME WHOSE BAND WENT INCOMPLETE (see [`DevTerrainStamp::last_gap`]): the realm, the frame,
/// how many urgent chunks were missing, the missing chunks themselves (capped), and what the
/// descent did on that frame - whether it re-cut the ring, how far the LEAD eye had moved from the
/// last cut before it did, the threshold that decides a re-cut, the seconds since the previous cut,
/// and the lead's own metres. Example: the walker crosses a crest, the descent re-cuts the ring
/// after half a metre of travel, a rung-3 column the skyline hid comes inside the horizon, and this
/// row names it with `was` reading "absent".
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DevBandGap {
    pub realm: String,
    pub frame: u64,
    pub urgent: u64,
    pub misses: Vec<DevBandMiss>,
    pub descent: bool,
    pub drift_m: f64,
    pub step_m: f64,
    pub since_descent_s: f64,
    pub lead_m: f64,
    /// ★ THE GAP'S BODY (2026-09-27, the walk leg's far-planet gap): the radius of the body whose
    /// ladder lacks the chunks and the drawn eye's distance from its centre, metres — so a reader
    /// can tell a far body drawn as a point from the ground under the walker. Absent (zero) in a
    /// state from an older client.
    #[serde(default)]
    pub body_radius_m: f64,
    #[serde(default)]
    pub body_distance_m: f64,
}

/// ONE MISSING URGENT CHUNK (see [`DevBandGap`]): the chunk, its rung, what the PREVIOUS descent's
/// wanted set called it ("absent", "margin", "revealed" or "urgent"), and the DRAWN eye's own
/// reading of its column - the nearest point, the rung's territory edge, the eye's horizon, and
/// whether that eye's own ring calls the chunk urgent. `was` reading "absent" means this very
/// descent first wanted the chunk, so no builder could have had it; "urgent" means the ring asked
/// for it earlier and the builders are late.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DevBandMiss {
    pub key: String,
    pub rung: u8,
    pub was: String,
    pub near_drawn_m: f64,
    /// The rung's territory edge, metres — `None` at the TOP rung, whose territory is unbounded
    /// (`LadderView::territory_m` says infinity there, and JSON cannot carry an infinity: it
    /// travels as `null` and the reader refuses the whole state — MEASURED 2026-09-18 on the
    /// hull gate, a gap row at rung 18 in the star system's space).
    pub territory_m: Option<f64>,
    pub horizon_m: f64,
    pub drawn_urgent: bool,
}

/// ONE WHOLESALE RELEASE (see [`DevTerrainStamp::last_release`]): the realm whose chunks went,
/// the frame, how many went, whether the descent recomputed the wanted set on that frame, the
/// ladder's eye in the body's own frame before and after the descent (metres), the lead offset's
/// length, the wanted set's size before and after, the rows the drawn scene and the LEAD scene
/// held, the origin, and the frame the own pose was delivered in at the drawn cursor and at the
/// lead cursor — the pair that says whether one frame read two origins at once.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DevBandRelease {
    pub realm: String,
    pub frame: u64,
    pub released: u64,
    pub descent: bool,
    pub eye_before: Option<[f64; 3]>,
    pub eye_after: [f64; 3],
    pub lead_offset_m: f64,
    pub wanted_before: u64,
    pub wanted_after: u64,
    pub rows: u64,
    pub lead_rows: u64,
    pub origin: String,
    pub own_frame: String,
    pub own_lead_frame: String,
}

/// ONE FORGET (see [`DevTerrainStamp::last_forget`]): the realm whose ladder went, the frame it
/// went on, the chunks it held drawn and the chunks it had building, how many rows the scene held
/// at that frame, and whether any remaining row still names it as its parent.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DevLadderForget {
    pub realm: String,
    pub frame: u64,
    pub held: u64,
    pub pending: u64,
    pub rows: u64,
    pub still_a_parent: bool,
}

/// ONE SCENE SWAP (see [`DevTerrainStamp::swap`]): the facing the view took from the delivered
/// pose, the realm it left, the realm it entered, how many rows the new scene held, and whether
/// the realm it LEFT (a boarding pilot's planet) still had a row in that scene.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DevSceneSwap {
    pub yaw: f64,
    pub pitch: f64,
    pub from: Option<String>,
    pub to: Option<String>,
    pub rows: u64,
    pub prev_origin_row: bool,
    /// ★ THE FRAME THE FACING CAME FROM (2026-09-14): the own pose the camera read yaw and pitch
    /// from is a statement in ONE realm's frame. A swap that reads a pose still stated in the
    /// realm the pilot LEFT takes a facing that means another direction in the new frame.
    pub own_frame: String,
}

/// The star's angles at the stand (slice 8p): how high over the local level and how far off the
/// camera's nose, both in degrees.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct DevStarAngles {
    pub elevation_deg: f64,
    pub off_nose_deg: f64,
    /// ★ THE SUN'S DIRECTION IN THE BODY'S FRAME (slice 8s), unit: the gate casts every ground pixel
    /// onto the globe and asks whether the sun is up there — under the sky the night side is black
    /// (the engine's grey ambient is gone; the dome lights only the day side).
    pub direction_body: [f64; 3],
}

/// The ruler ball (slice 8p): a sphere of stated radius at a stated eye-relative centre, in the
/// composed picture's frame (metres from the eye, the frame's own axes) — what a gate projects
/// through the pilot camera to predict the ball's pixel radius.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct DevRuler {
    pub centre_m: [f64; 3],
    pub radius_m: f64,
    pub distance_m: f64,
    /// The rung the ball stands on (the tier rule at its distance) and that rung's cell, in metres:
    /// the probe states the ball's distance in these cells.
    pub rung: u8,
    pub cell_m: f64,
}

/// One star the renderer projected itself (see `DevState::star_probe`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DevStarProbe {
    /// The star's realm, as `{:?}` of its `RealmId` (the same spelling the sky gate prints).
    pub realm: String,
    /// Screen position through the renderer's camera and projection, in pixels from the top-left.
    pub x: f64,
    pub y: f64,
    /// The star law's amplitude at the eye (the same Tier-A `star_draw` the shader mirrors).
    pub amplitude: f64,
}

/// The camera-mode codes the renderer publishes on its shared handle (an atomic byte the bin threads
/// from the render thread to the dev state, exactly like the star count) — one number per view.
pub const CAMERA_MODE_NONE: u8 = 0;
pub const CAMERA_MODE_FIRST_PERSON: u8 = 1;
pub const CAMERA_MODE_THIRD_PERSON: u8 = 2;

/// The view's name for the dev state. An unknown code names itself as such — never a guess.
#[must_use]
pub fn camera_mode_name(code: u8) -> &'static str {
    match code {
        CAMERA_MODE_NONE => "none",
        CAMERA_MODE_FIRST_PERSON => "first-person",
        CAMERA_MODE_THIRD_PERSON => "third-person",
        _ => "unknown",
    }
}

#[cfg(test)]
mod camera_mode_tests {
    use super::*;

    #[test]
    fn every_camera_code_has_its_name_and_a_stranger_says_so() {
        assert_eq!(camera_mode_name(CAMERA_MODE_NONE), "none");
        assert_eq!(camera_mode_name(CAMERA_MODE_FIRST_PERSON), "first-person");
        assert_eq!(camera_mode_name(CAMERA_MODE_THIRD_PERSON), "third-person");
        assert_eq!(camera_mode_name(7), "unknown");
    }
}
