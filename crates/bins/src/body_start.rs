//! ★ THE BODY STARTS WHEN ITS CHARTER IS TOLD (the star system's physics, ruling B140).
//!
//! A realm no longer derives its own charter: its parent computes what the body IS and how it moves and tells it
//! (`PlacementTold`, held in `vd_sim::stub::told::ToldCharter`). So the three things a body's shard used to build at boot
//! — its body definition, its surface statement and its first solve — start here, the tick the told charter lands, and
//! the sources the solve feeds (the artifact ship, the fine tiles, the ground parked children stand on) are armed by
//! [`arm_sources`], from the store at once or the tick the solve lands. Nothing here reads the realm's own orbit.
//!
//! Example: the home planet's shard boots, plants its regions and waits; its star system reads its head and tells it its
//! charter; the next tick its body is defined from the told gravity and density, its surface is stated, and its world is
//! read from its store (or solved off the tick) from the told words — the same words, so the same world.

use std::sync::Arc;

use bevy_ecs::world::World;
use vd_core::look::BodyCharter;
use vd_core::pose::{FrameRef, RealmId};

use crate::artifact_boot::ArtifactBoot;
use crate::fine_source::FineMeter;
use vd_terrain::sea_wind::SeasonRows;

/// What a started body holds: its definition (with its sea once solved) and its first solve, when it has a solid surface.
pub struct BodyStart {
    /// The body the recipe defines from the told charter — `None` where the recipe defines none (no seed, a radius off
    /// the ladder).
    pub body: Option<vd_terrain::BodyDefinition>,
    /// The first solve (read or running) — `None` for a body with no solid surface (a giant states no surface).
    pub boot: Option<ArtifactBoot>,
}

/// ★ THE SEA A REALM STATES (ruling B140): its solved level in whole millimetres, where the TOLD charter puts its water
/// liquid at the surface (the realm's own solve on what it was told; never a told word passed on).
#[must_use]
pub fn told_sea_mm(charter: &BodyCharter, sea_m: Option<i32>) -> Option<i32> {
    crate::charter_with_sea(*charter, sea_m).sea_offset_mm
}

/// ★ START THE BODY from its told charter: define it (`look_r`, the realm's own outline radius, and the told gravity and
/// density), state its surface, begin its first solve (read from the realm's store or solved off the tick), and arm the
/// sources at once when the store held the world.
///
/// # Errors
/// The realm's store holds a wrong artifact (the boot's refusal, now raised the tick the body starts).
#[allow(clippy::too_many_arguments)]
pub fn start_body(
    world: &mut World,
    own_realm: RealmId,
    own_frame: FrameRef,
    look_r: Option<f64>,
    universe_seed: u64,
    charter: &BodyCharter,
    solve_cores: vd_terrain::par::Cores,
    fine_meter: &mut Option<Arc<FineMeter>>,
) -> Result<BodyStart, String> {
    let body = match own_frame {
        FrameRef::PlanetCentered { planet_seed } => look_r.and_then(|r| {
            vd_terrain::BodyDefinition::from_seed(
                planet_seed,
                r,
                vd_terrain::BodyFacts::new(charter.gravity_mm_s2, charter.bulk_density_kgm3),
            )
        }),
        _ => None,
    };
    // A body with no solid surface states no surface (slice 8c stage C4, the owner's answer to ask F).
    let solid = charter.flags & vd_core::look::CHARTER_FLAG_SOLID_SURFACE != 0;
    let surface = body
        .as_ref()
        .filter(|_| solid)
        .map(|_| vd_core::look::SurfaceStmt {
            frame: own_frame,
            generator: vd_terrain::declared_world_tag(universe_seed),
        });
    let boot = match (&body, solid) {
        (Some(body), true) => {
            let store = world.resource::<vd_sim::stub::exterior::RealmStore>();
            // ★ THE RUN'S HOLD on a whole world's solve (`VD_WORLD_SOLVES`), by the planet's own seed.
            let hold = match own_frame {
                FrameRef::PlanetCentered { planet_seed } => {
                    crate::artifact_boot::world_solve_held(planet_seed)
                }
                _ => false,
            };
            Some(
                ArtifactBoot::begin_held(
                    store.0.as_deref().map(|s| s as &dyn vd_sim::io::Store),
                    // The artifact's OWN key (ruling B22 step 1): a column rule's change leaves it valid.
                    vd_terrain::artifact_world_tag(universe_seed),
                    body,
                    &crate::solve_words_of(charter),
                    Box::new(crate::artifact_worker::ThreadedWorker::with_cores(
                        solve_cores,
                    )),
                    hold,
                )
                .map_err(|reason| format!("this realm's store holds a wrong artifact: {reason}"))?,
            )
        }
        _ => None,
    };
    let sea = boot
        .as_ref()
        .and_then(ArtifactBoot::artifact)
        .and_then(|a| a.sea());
    let body = body.map(|b| b.with_sea_m(sea));
    // ★ THE BODY'S OWN PULL (rulings B140, B143): `g·R²` from its told charter at its centre, over whatever field its
    // children make — the field every occupant of this realm falls in.
    if let Some(radius_m) = look_r {
        let mut field = world.resource_mut::<vd_sim::stub::drive::RealmField>();
        field.0 = Some(crate::with_own_body(
            field.0.take(),
            charter.gravity_mm_s2,
            radius_m,
        ));
    }
    // ★ THE BODY'S AIR (the weather design §18, W4.4; ruling B403): its medium from the told charter over the sea's sphere by
    // the barometric law, with the climate's wind where the world holds it already (else armed again when it lands).
    if let Some(radius_m) = look_r {
        let sea_radius_m = radius_m + f64::from(told_sea_mm(charter, sea).unwrap_or(0)) / 1000.0;
        let air = crate::air::AirFacts::of(charter, sea_radius_m);
        let wind = boot.as_ref().and_then(ArtifactBoot::wind).cloned();
        world.resource_mut::<vd_sim::stub::drive::RealmMedium>().0 =
            air.map(|a| crate::air::medium_of(a, wind));
        match air {
            Some(a) => world.insert_resource(a),
            None => {
                world.remove_resource::<crate::air::AirFacts>();
            }
        }
    }
    {
        let mut config = world.resource_mut::<vd_sim::stub::StubConfig>();
        config.surface = surface;
        config.sea_mm = told_sea_mm(charter, sea);
        config.artifact = boot
            .as_ref()
            .and_then(ArtifactBoot::artifact)
            .map(|a| a.digest());
    }
    match boot.as_ref().map(ArtifactBoot::solving) {
        Some(true) => {
            let reason = boot.as_ref().and_then(|b| b.solving);
            tracing::info!(%own_realm, ?reason, "the body started from its told charter; its world is solved off the tick")
        }
        Some(false) => match boot.as_ref().and_then(|b| b.held) {
            Some(reason) => tracing::warn!(
                %own_realm,
                ?reason,
                "the body started from its told charter; its world's solve is HELD by the run's control \
                 (VD_WORLD_SOLVES): no world until a start without the hold"
            ),
            None => tracing::info!(
                %own_realm,
                "the body started from its told charter; its world was read from the store"
            ),
        },
        None => {
            tracing::info!(%own_realm, "the body started from its told charter; it has no solid surface to solve")
        }
    }
    // Armed whenever the world is in hand — also while only its climate or its far shares are computed (a world kept before
    // them): the ground is served as it is stored, and what reads the record is armed when it lands ([`arm_late`]).
    if let Some((boot, body)) = boot.as_ref().zip(body.as_ref())
        && boot.artifact().is_some()
    {
        arm_sources(
            world,
            own_realm,
            universe_seed,
            body,
            boot,
            solve_cores,
            fine_meter,
        );
    }
    Ok(BodyStart { body, boot })
}

/// ★ ARM THE SOURCES THE WORLD FEEDS (slice 8c stage C4c; B2; ruling B81 Q6): the artifact ship, the fine tiles where the
/// 128 m level applies, the ground the realm's parked children stand on, and what reads the climate ([`arm_climate`]).
/// Called once the world is in hand — read from the store, or landed from the solve.
#[allow(clippy::too_many_arguments)]
pub fn arm_sources(
    world: &mut World,
    own_realm: RealmId,
    universe_seed: u64,
    body: &vd_terrain::BodyDefinition,
    boot: &ArtifactBoot,
    solve_cores: vd_terrain::par::Cores,
    fine_meter: &mut Option<Arc<FineMeter>>,
) {
    let Some(artifact) = boot.artifact() else {
        return;
    };
    // ★ THE SHIP WAITS FOR THE FAR SHARES' FOLD (ruling B247 item 3) when it is the one thing owed: armed when it lands.
    if !boot.far_owed() {
        arm_ship(world, own_realm, universe_seed, body, boot);
    }
    let mut ground_book = None;
    if let Some(work) =
        crate::fine_source::FineWork::new(own_realm, *body, Arc::clone(artifact), solve_cores.0)
    {
        *fine_meter = Some(work.meter());
        ground_book = Some(work.ground_book());
        world.insert_resource(work.climate());
        *world.resource_mut::<vd_sim::stub::fine_ship::FineSource>() =
            vd_sim::stub::fine_ship::FineSource(Some(Box::new(work)));
        tracing::info!(threads = solve_cores.0, "the fine tiles are armed");
    }
    *world.resource_mut::<vd_sim::stub::stand::GroundSource>() =
        vd_sim::stub::stand::GroundSource(Some(Box::new(crate::ground::ShardGround::new(
            *body,
            Arc::clone(artifact),
            ground_book,
        ))));
    arm_climate(world, body, boot);
}

/// ★ ARM THE ARTIFACT SHIP over what the boot holds now: the artifact with its climate record and its far shares, each once it is
/// here. A ship armed again over a landing is a newer source, and the gateways take it (`TileSource::revision`).
fn arm_ship(
    world: &mut World,
    own_realm: RealmId,
    universe_seed: u64,
    body: &vd_terrain::BodyDefinition,
    boot: &ArtifactBoot,
) {
    let Some(source) = boot.artifact().and_then(|artifact| {
        crate::artifact_source::artifact_source_of(
            own_realm,
            vd_terrain::artifact_world_tag(universe_seed),
            body,
            artifact,
            boot.wind().map(AsRef::as_ref),
            boot.far().map(|f| f.as_slice()),
        )
    }) else {
        return;
    };
    *world.resource_mut::<vd_sim::stub::artifact_ship::ArtifactSource>() =
        vd_sim::stub::artifact_ship::ArtifactSource(Some(source));
    tracing::info!(
        sea_m = ?boot.artifact().and_then(|a| a.sea()),
        climate = boot.wind().is_some(),
        far_shares = boot.far().is_some(),
        "the artifact ship is armed"
    );
}

/// ★ ARM WHAT READS THE BODY'S CLIMATE (found 2026-12-22): the air its occupants feel takes its wind (W4.4; ruling B403), the fine
/// tiles' solves begin (`crate::fine_source::FineClimate`: their channels carry each season's water, their plants read its warmth
/// and rain), and the live weather is armed. Nothing here is armed while the record is still being computed; a body with no
/// climate begins its solves at once.
fn arm_climate(world: &mut World, body: &vd_terrain::BodyDefinition, boot: &ArtifactBoot) {
    if boot.climate_owed() {
        tracing::info!(
            "the body's climate is still being computed: the stored ground is served, and no fine tile is solved before it lands"
        );
        return;
    }
    if let (Some(air), Some(wind)) = (
        world.get_resource::<crate::air::AirFacts>().copied(),
        boot.wind(),
    ) {
        world.resource_mut::<vd_sim::stub::drive::RealmMedium>().0 =
            Some(crate::air::medium_of(air, Some(Arc::clone(wind))));
    }
    if let Some(door) = world
        .get_resource::<crate::fine_source::FineClimate>()
        .cloned()
    {
        door.land(boot.wind().map(|w| (Arc::clone(w), boot.solve_words())));
    }
    arm_weather(world, body, boot);
}

/// ★ WHAT LANDED OVER A WORLD ALREADY IN HAND (rulings B109, B247 item 3): the ship is armed again with it, and a climate computed
/// again reaches everything that reads it on this shard, the same tick.
pub fn arm_late(
    world: &mut World,
    own_realm: RealmId,
    universe_seed: u64,
    body: &vd_terrain::BodyDefinition,
    boot: &ArtifactBoot,
    landed: crate::artifact_boot::Landed,
) {
    arm_ship(world, own_realm, universe_seed, body, boot);
    if landed.climate {
        arm_climate(world, body, boot);
    }
}

/// ★ ARM THE LIVE WEATHER (ruling B147): where the told charter has air and the chain's season rows are in hand — the
/// epoch read from the realm store or drawn once from the OS's entropy and kept there, the store's edited storms with it.
/// Called once the climate is held ([`arm_climate`]). A body with no air, or rows still owed, arms nothing.
fn arm_weather(world: &mut World, body: &vd_terrain::BodyDefinition, boot: &ArtifactBoot) {
    let Some(rows) = boot.season_rows() else {
        return;
    };
    let Some(charter) = world
        .resource::<vd_sim::stub::told::ToldCharter>()
        .0
        .as_ref()
        .map(|held| held.charter)
    else {
        return;
    };
    let Some(storm_body) =
        crate::weather_source::storm_body(body.radius_m(), &charter, SeasonRows::clone(rows))
    else {
        return;
    };
    let (epoch, edited, kept) = {
        let mut store = world.resource_mut::<vd_sim::stub::exterior::RealmStore>();
        match store.0.as_deref_mut() {
            Some(store) => {
                let Some((epoch, drawn)) =
                    crate::weather_source::epoch_of(store, &mut vd_io_prod::entropy::OsEntropy)
                else {
                    tracing::warn!("the weather waits: the OS's entropy source did not answer");
                    return;
                };
                (
                    epoch,
                    crate::weather_source::edited_storms(store),
                    if drawn { "drawn and kept" } else { "read" },
                )
            }
            None => {
                let mut source = vd_io_prod::entropy::OsEntropy;
                let Some(epoch) = vd_sim::io::Entropy::draw_u64(&mut source) else {
                    tracing::warn!("the weather waits: the OS's entropy source did not answer");
                    return;
                };
                (epoch, Vec::new(), "drawn, NOT kept (no realm store)")
            }
        }
    };
    let edited_count = edited.len();
    *world.resource_mut::<vd_sim::stub::weather::WeatherSource>() =
        vd_sim::stub::weather::WeatherSource(Some(Box::new(
            crate::weather_source::ShardWeather::new(epoch, storm_body, edited),
        )));
    tracing::info!(
        epoch = kept,
        edited = edited_count,
        seasons = rows.seasons,
        "the live weather is armed"
    );
}
