//! ★ G-GROUND-JOINED (F8-15d, ruling PH83; the step 1 plan's §3.122): THE GAME'S OWN PROVIDER, over the game's own
//! artifact source, BEHIND THE GAME'S OWN SHIPS, GATEWAY AND NETWORK ([`vd_tests::ground_rig`]), and THE CLIENT'S OWN
//! RECEIVER at the end of the way. Only the solves are played ([`super::Rig`]): a 128 m tile takes a core some seconds.
//!
//! WHY. The provider's gates ask it as the ship asks, and the gates of the ship and of the gateway answer as the
//! provider answers. A review of F8-15d found that the two sides did not fit: the provider sent all the levels of a
//! tile as one record, and the gateway files a record as one level and gives a session the coarsest one first. No
//! player would have got the near ground, and every gate was green.
//!
//! **Example.** Two players log in at two places of a planet whose ground nobody saw before. The provider makes the
//! tiles round them, the planet's shard sends them, the gateway keeps them, and some seconds later each client holds
//! every tile that its eye reads, from the level that it reads it at, and can draw it.
//!
//! ★ AND THE DISK IS READ BY OTHERS THAN THE TICK, as in the game (F8-17a; the step 1 plan's §3.127, rules (b) and (v); ADDED behind an outside reader's point: this rig had no disk and passed no word of what goes out next
//! on to the provider, so no gate joined the two sides, and half of a login's tiles never came).

use super::bodies::trodden;
use super::gates::{lake_at, small_world};
use super::*;
use crate::artifact_source::ArtifactTiles;
use crate::ground::ShardGround;
use std::cell::Cell;
use vd_client::artifact_book::ArtifactReceiver;
use vd_core::entity_kind::EntityKind;
use vd_core::glam::DVec3;
use vd_core::ids::EntityId;
use vd_core::law::{FieldFn, point_mass_pull};
use vd_core::pose::{LatticePos, StampedPose};
use vd_core::rng::SplitMix64;
use vd_harness::fabric::LinkPolicy;
use vd_sim::runtime::ClockSample;
use vd_sim::stub::artifact_ship::TileSource;
use vd_sim::stub::drive::RealmField;
use vd_sim::stub::exterior::RealmStore;
use vd_sim::stub::fine_ship::ViewPlaces;
use vd_sim::stub::stand::{Ground as _, GroundSource};
use vd_sim::stub::{
    OwnedTransients, RealmAuthority, StubConfig, StubStats, Transient, TransientStatus,
};
use vd_tests::SHARD;
use vd_tests::ground_rig::{Ground, Rig as Cluster, places, planet_body};
use vd_tests::rigs::world_of as world_on;
use vd_wire::session_flow::ArtifactView;

/// How many jobs the played workers take in a tick, and how many tiles the window holds: a place is made in seconds.
const HANDS: usize = 64;

/// The provider of a planet's computer, with the workers and the disk that the test plays: each question that one tick asks the disk is answered before the next one.
#[derive(Clone)]
struct Played {
    rig: Arc<Mutex<Rig>>,
    workers: Arc<Mutex<Workers>>,
}

impl Played {
    fn new(rig: Rig, takes: [(u64, u64); 2]) -> Played {
        let workers = Workers {
            takes,
            now: 0,
            jobs: Vec::new(),
            rng: SplitMix64::new(17),
        };
        Played {
            rig: Arc::new(Mutex::new(rig)),
            workers: Arc::new(Mutex::new(workers)),
        }
    }

    fn rig(&self) -> std::sync::MutexGuard<'_, Rig> {
        self.rig.lock().expect("the played provider")
    }
}

/// The workers of a planet's computer: each job that they do, with the tick that it ends at.
struct Workers {
    /// How many ticks a solve takes, and any other job, from the least to the most.
    takes: [(u64, u64); 2],
    now: u64,
    jobs: Vec<(u64, Job)>,
    rng: SplitMix64,
}

impl Workers {
    /// A tick begins: the jobs that are done.
    fn end(&mut self) -> Vec<Job> {
        self.now += 1;
        let now = self.now;
        let (done, others) = self.jobs.drain(..).partition(|(at, _)| *at <= now);
        self.jobs = others;
        let done: Vec<(u64, Job)> = done;
        done.into_iter().map(|(_, job)| job).collect()
    }

    /// They begin a job.
    fn begin(&mut self, job: Job) {
        let is_solve = matches!(
            job,
            Job::Solve(..) | Job::Round(..) | Job::Plain(_) | Job::Plants(..)
        );
        let (least, most) = self.takes[usize::from(!is_solve)];
        let ends = self.now + self.rng.range_u64(least, most + 1);
        self.jobs.push((ends, job));
    }
}

/// The realm's store as the disk shows it.
struct Shown<'a>(&'a dyn Store);

impl reader::Moment for Shown<'_> {
    fn row(&self, key: &[u8], look: &mut dyn FnMut(&[u8])) -> Result<(), StoreError> {
        self.0.get(key).iter().for_each(|row| look(row));
        Ok(())
    }

    fn rows(&self, prefix: &[u8], look: &mut dyn FnMut(&[u8])) -> Result<(), StoreError> {
        self.0.scan(prefix).iter().for_each(|(_, row)| look(row));
        Ok(())
    }
}

impl FineTiles for Played {
    fn places(&self, view: &ArtifactView) -> ViewPlaces {
        self.rig().work.places(view)
    }
    fn place(&self, id: PlaceId) -> Place {
        self.rig().work.place(id)
    }
    fn window(&self) -> usize {
        self.rig().work.window()
    }
    fn tick(
        &self,
        store: Option<&mut dyn Store>,
        asked: &GroundWork<'_>,
    ) -> Vec<(RecordName, Stored)> {
        let rig = self.rig();
        if let (Some(disk), Some(store)) = (&rig.disk, store.as_deref()) {
            for question in disk.desk.queued().concat() {
                let found = reader::found_in(&Shown(store), &question).expect("the store reads");
                assert!(disk.desk.answers(question, Ok(found)), "the shelf listens");
            }
        }
        let mut workers = self.workers.lock().expect("the workers");
        for job in workers.end() {
            let answer = rig.play(job);
            rig.answers.send(answer).expect("the provider listens");
        }
        let news = rig.work.tick(store, asked);
        rig.jobs.try_iter().for_each(|job| workers.begin(job));
        news
    }
    fn stored(&self, store: Option<&dyn Store>, record: RecordName) -> Option<Stored> {
        self.rig().work.stored(store, record)
    }
    fn read(&self, store: Option<&dyn Store>, record: RecordName, held: u8, to: u8) -> Opened {
        self.rig().work.read(store, record, held, to)
    }
    fn room_ahead(&self) -> usize {
        self.rig().work.room_ahead()
    }
    fn ahead(
        &self,
        store: Option<&dyn Store>,
        record: RecordName,
        held: u8,
        to: u8,
    ) -> (usize, usize) {
        self.rig().work.ahead(store, record, held, to)
    }
    fn forget(&self, tiles: &[GroundTile]) {
        self.rig().work.forget(tiles);
    }
    fn far_lakes(&self) -> Option<Arc<[Bytes]>> {
        self.rig().work.far_lakes()
    }
}

/// ★ THE PLANET OF THE GATE: 500 m of even land with one lake in it.
struct Planet {
    world: World,
    laws: Arc<Laws>,
    /// Whether the body's climate is known. Until then the planet's computer computes it.
    has_climate: Cell<bool>,
    /// Whether the realm's store holds the far ground that the tool made (ruling B398).
    has_far_ground: Cell<bool>,
    /// Whether others than the tick read the realm's store, as in the game; how many workers there are; and how long they need ([`Workers::takes`]).
    has_disk: Cell<bool>,
    hands: Cell<usize>,
    takes: Cell<[(u64, u64); 2]>,
    /// The provider of the computer that runs now.
    now: Mutex<Option<Played>>,
}

impl Planet {
    fn new() -> Planet {
        let world = small_world(&[(lake_at(Face::PosX, (12, 12), 1), 300)]);
        assert_eq!(world.body, planet_body(), "the body that the charter names");
        let laws = Arc::new(Laws::of(&world, 1));
        Planet {
            world,
            laws,
            has_climate: Cell::new(true),
            has_far_ground: Cell::new(false),
            has_disk: Cell::new(true),
            hands: Cell::new(HANDS),
            takes: Cell::new([(1, 1); 2]),
            now: Mutex::default(),
        }
    }

    /// The game's own source of the artifact's messages.
    fn tiles(&self) -> ArtifactTiles {
        let artifact = Arc::clone(&self.world.artifact);
        let wind = self.has_climate.get().then(climate);
        ArtifactTiles::new(REALM, 9, artifact, self.world.body, wind.as_ref(), None)
            .expect("a lattice")
    }

    /// The climate is known: the provider hears of it, and the source of the messages is a newer one, as the shard
    /// program arms the two (`crate::body_start::arm_late`).
    fn climate_lands(&self) -> ArtifactTiles {
        assert!(!self.has_climate.replace(true), "it lands once");
        let now = self.now.lock().expect("the planet");
        now.as_ref().expect("a computer runs").rig().climate_lands();
        self.tiles()
    }

    /// `of` the ground as the world's laws give it once the lake stands where they put it.
    fn truth<T>(&self, of: impl FnOnce(&Truth<'_>) -> T) -> T {
        let now = self.now.lock().expect("the planet");
        let rig = now.as_ref().expect("a computer runs").rig();
        of(&Truth {
            rig: &rig,
            levels: self.laws.rest(),
            known: Default::default(),
        })
    }
}

impl Ground for Planet {
    fn computer(&self) -> (Box<dyn TileSource>, Box<dyn FineTiles>) {
        let mut rig = Rig::before_climate(&self.world, &self.laws, self.hands.get(), None);
        if self.has_climate.get() {
            rig.climate_lands();
        }
        if self.has_disk.get() {
            let (reader, disk) = PlayedDisk::new();
            rig.work.lock().shelf.reads_by(reader);
            rig.disk = Some(disk);
        }
        let played = Played::new(rig, self.takes.get());
        *self.now.lock().expect("the planet") = Some(played.clone());
        (Box::new(self.tiles()), Box::new(played))
    }
    fn band(&self) -> ((i32, i32, i16), u32) {
        let artifact = &self.world.artifact;
        let lattice = self.world.body.macro_lattice().expect("a lattice");
        let (low_m, high_m) = artifact.drawn_range_m(&lattice);
        let levels = artifact.pyramid.len() as u32;
        ((low_m, high_m, artifact.sea_m), levels)
    }
    fn drawn_m(&self) -> (f64, f64) {
        // (The played tiles stand at 500 m and up to 15 m more: `template`.)
        (500.0, 515.0)
    }
    fn stream(&self) -> Vec<Bytes> {
        self.tiles().artifact_parts()
    }
    fn rows(&self, (_, face, tx, ty): GroundTile) -> Vec<Bytes> {
        self.tiles().tile(face, tx, ty).expect("a tile of a face")
    }
    fn ground(&self, tile: GroundTile, need: u8) -> Vec<Bytes> {
        let key = key_of(tile).expect("a fine tile");
        let messages = self.truth(|truth| truth.messages(key, need));
        messages.expect("the lake settled")
    }
    fn plants(&self, tile: GroundTile) -> Vec<Bytes> {
        let key = key_of(tile).expect("a fine tile");
        let record = self.truth(|truth| truth.record(FineForm::Plants, key));
        plants_messages(tile, &record.expect("the lake settled"))
    }
    fn far(&self) -> Vec<Bytes> {
        let rows = self.laws.shores.keys().flat_map(|tile| {
            let content = self.truth(|truth| truth.finished((FineLevel::L1, *tile)));
            let content = content.expect("the lake settled");
            self.laws.far_rows(*tile, content)
        });
        let lakes = encode_far_nodes(&rows.collect::<Vec<_>>());
        assert!(
            lakes.len() > encode_far_nodes(&[]).len(),
            "the lake is far ground"
        );
        let record = if self.has_far_ground.get() {
            self.truth(|truth| truth.rig.far_ground(&self.world, truth))
        } else {
            lakes
        };
        let now = self.now.lock().expect("the planet");
        let rig = now.as_ref().expect("a computer runs").rig();
        rig.work.far_parts_of(&record).to_vec()
    }
}

/// ★ EVERY CLIENT CAN DRAW ITS GROUND: the game's own receiver takes each message that came to it, in the order that
/// they came, and holds every tile that the player's eye reads from the level that it reads it at.
///
/// (Not the plants: a played plants record carries a content and no plants.)
fn the_clients_can_draw(cluster: &mut Cluster<Planet>) {
    let clients: Vec<_> = cluster.clients.iter().map(|(c, at)| (*c, *at)).collect();
    for (client, eye) in clients {
        let mut receiver = ArtifactReceiver::default();
        for message in &cluster.client(client).ground {
            let part = postcard::from_bytes::<BulkMsg>(message).expect("a part of the ground");
            if !matches!(part, BulkMsg::PlantsPart { .. }) {
                receiver.accept(part);
            }
        }
        let refused = receiver.counters;
        let refused = [refused.shape, refused.no_head, refused.not_artifact];
        assert_eq!((refused, receiver.counters.duplicates), ([0; 3], 0));
        let book = receiver.book();
        let cache = book.get(REALM).expect("the planet's ground");
        assert!(cache.whole() & cache.far_applied());
        let is_ground = cluster.ground.has_far_ground.get();
        assert_eq!(cache.far_ground(), is_ground, "the solved tiles are known");
        for (tile, need) in cluster.fine_needs(eye) {
            let (level, key) = key_of(tile).expect("a fine tile");
            let held = match level {
                FineLevel::L1 => cache.fine(),
                FineLevel::L2 => cache.finer(),
            };
            let held = held.and_then(|book| book.held_from(key));
            assert!(
                held.is_some_and(|held| held <= u32::from(need)),
                "{tile:?}: {held:?}"
            );
        }
    }
}

/// ★ G-GROUND-JOINED: two players log in at two places while the planet's computer still computes its climate: they
/// have the stored ground, and no fine tile is made. The climate is known, and then each has its whole ground with the
/// wind over the sea. One goes to a third place. Then the planet's computer starts again over the realm's own store,
/// and the other one goes to a new place while the cable loses every tenth message. Each time every client gets its
/// whole ground, nothing comes twice, and at the end it can draw it.
#[test]
fn the_games_own_provider_fits_the_ship_the_gateway_and_the_client() {
    let planet = Planet::new();
    planet.has_climate.set(false);
    let mut cluster = Cluster::new(5, planet);
    let store = RealmStore(Some(Box::new(LateStore::default())));
    world_on(&mut cluster.topo, SHARD).insert_resource(store);
    let mut places = places();
    let mut next = || places.next().expect("a place of the evening");
    let first = cluster.joins(next());
    let second = cluster.joins(next());
    cluster.runs(100);
    for client in [first, second] {
        let came = &cluster.client(client).ground;
        let came = came.iter().map(|message| postcard::from_bytes(message));
        let came: Vec<BulkMsg> = came.map(|part| part.expect("a part")).collect();
        let is_row = |part: &&BulkMsg| matches!(part, BulkMsg::ArtifactTile { .. });
        let is_fine = |part: &&BulkMsg| matches!(part, BulkMsg::FineTilePart { .. });
        assert!(came.iter().filter(is_row).count() > 0, "the stored ground");
        assert_eq!(came.iter().filter(is_fine).count(), 0, "no fine tile yet");
    }
    let newer = cluster.ground.climate_lands();
    cluster.says_more(Box::new(newer));
    cluster.arrives("the climate is known after two players logged in at two places");
    cluster.goes(first, next());
    cluster.arrives("the first player goes to a new place");
    cluster.computer_starts();
    cluster.link(LinkPolicy {
        drop_p: 0.1,
        max_extra_delay_ticks: 2,
        ..LinkPolicy::default()
    });
    cluster.goes(second, next());
    cluster.arrives("the planet's computer starts again, and the cable loses messages");
    the_clients_can_draw(&mut cluster);
}

/// ★ ONE PLAYER LOGS IN over a place that nobody saw before, where the records are as long as in the game, and gets the whole ground. (With records a third as long, or with every other one of them, the text before
/// passed: what waits must fill what goes out in two ticks.)
fn logs_in(place: usize, hands: usize, takes: [(u64, u64); 2]) {
    MORE_LINKS.set(30_000);
    let planet = Planet::new();
    planet.hands.set(hands);
    planet.takes.set(takes);
    let mut cluster = Cluster::new(5, planet);
    let store = RealmStore(Some(Box::new(LateStore::default())));
    world_on(&mut cluster.topo, SHARD).insert_resource(store);
    cluster.joins(places().nth(place).expect("a place of the evening"));
    cluster.arrives(&format!(
        "a player logs in over place {place}, {hands} workers"
    ));
}

/// ★ G-JOINED-DISK: A PLAYER GETS THE WHOLE GROUND WHERE OTHERS READ THE DISK AND RECORDS ARE AS LONG AS IN THE GAME. Several tiles of the place are made in one tick, in front of the ones that wait.
///
/// **Example.** A pilot lands on a plain of the home belt that nobody visited. The planet's workers make the tiles, the disk writes them and reads them back, and each hill comes.
///
/// PREDICTED before its run: RED on the text before (an outside reader's run: 153 of the 294 tiles never came), GREEN with the cure of the marks ahead.
#[test]
fn g_joined_disk_a_players_ground_comes_whole_where_others_read_the_disk() {
    logs_in(3, HANDS, [(1, 1); 2]);
}

/// The same at three places with twelve workers, where a solve takes one to three seconds and any other job one to three ticks.
#[test]
#[ignore = "a wide run: run it in a release build after a change of the ground's sender or of its provider"]
fn g_joined_disk_and_where_solves_take_their_time() {
    for place in [3, 6, 9] {
        logs_in(place, 12, [(20, 60), (1, 3)]);
    }
}

/// ★ THE FAR GROUND THAT THE TOOL MADE GOES THE SAME WAY (ruling B398; F8-15d's third review, point 1): the realm's
/// store holds it when the planet's computer starts. A player logs in and gets the whole ground, and the game's own
/// receiver reads the far ground: it knows from then on which fine tiles are solved, so it waits for no other one.
#[test]
fn the_far_ground_of_the_store_reaches_the_client() {
    let planet = Planet::new();
    planet.has_far_ground.set(true);
    let mut cluster = Cluster::new(5, planet);
    let mut store = LateStore::default();
    let world = &cluster.ground.world;
    let (list, record) = cluster.ground.truth(|truth| {
        let list = far_lakes_key(truth.rig.work.inputs[0]);
        (list, truth.rig.far_ground(world, truth))
    });
    store.put(&list, &record.into());
    store.commit();
    store.flush();
    world_on(&mut cluster.topo, SHARD).insert_resource(RealmStore(Some(Box::new(store))));
    cluster.joins(places().next().expect("a place of the evening"));
    cluster.arrives("a player logs in over a planet whose far ground is made");
    the_clients_can_draw(&mut cluster);
}

/// ★ THE PLANET'S GROUND UNDER ITS OWN THINGS, as the shard program arms it: the game's own ground over the provider
/// that runs now.
fn arms_the_ground(cluster: &mut Cluster<Planet>) {
    let bodies = {
        let now = cluster.ground.now.lock().expect("the planet");
        now.as_ref().expect("a computer runs").rig().work.bodies()
    };
    let world = &cluster.ground.world;
    let ground = ShardGround::new(world.body, Arc::clone(&world.artifact), Some(bodies));
    let source = GroundSource(Some(Box::new(ground)));
    world_on(&mut cluster.topo, SHARD).insert_resource(source);
}

/// What a crate did on the planet: its place and its speed by the tick that its record speaks at, how many steps waited
/// for their ground, and whether it rests at the end.
struct Slide {
    path: BTreeMap<u64, (DVec3, DVec3)>,
    waits: u64,
    rests: bool,
}

/// ★ A CRATE FALLS ONTO A PLAIN THAT NOBODY SAW BEFORE, from 3 m over the coarser ground that stands there, at 3 m/s
/// along it, and slides until it rests. At each of the ticks `lost_at` the planet's computer loses all that its memory
/// held of the ground, and its store alone has it.
fn slides(dir: DVec3, lost_at: &[u64]) -> Slide {
    let planet = Planet::new();
    // (The bodies' own loader is no part of this rig: the tick reads the store here.)
    planet.has_disk.set(false);
    let mut cluster = Cluster::new(7, planet);
    let gm = 0.33 * cluster.ground.world.body.radius_m().powi(2);
    let id = EntityId::pack(EntityKind::Debris, 1, 1, 0);
    arms_the_ground(&mut cluster);
    let world = world_on(&mut cluster.topo, SHARD);
    world.insert_resource(RealmStore(Some(Box::new(LateStore::default()))));
    let field = FieldFn(Arc::new(move |at, _| point_mass_pull(gm, at)));
    world.insert_resource(RealmField(Some(field)));
    let ground = world.resource::<GroundSource>().0.as_deref();
    let coarse_m = ground.and_then(|ground| ground.radius_m(dir));
    let (frame, now) = (
        world.resource::<StubConfig>().frame,
        world.resource::<ClockSample>().universe_tick,
    );
    let pose = StampedPose {
        vel: dir.any_orthonormal_vector() * 3.0,
        ..StampedPose::at_rest(frame, dir * (coarse_m.expect("the rows") + 3.0), now)
    };
    let fence = world.resource::<RealmAuthority>().0;
    let thing = Transient {
        pose,
        anchor_fence: fence.expect("the planet's shard has its lease"),
        status: TransientStatus::Held { outbound: None },
        prev_at: pose.universe_tick,
        prev_offset: pose.pos,
        stay: vd_wire::intershard::GENESIS_STAY,
    };
    let mut owned = world.resource_mut::<OwnedTransients>();
    owned.0.insert(id, thing);
    let mut path = BTreeMap::new();
    for tick in 0..SLIDE_TICKS {
        if lost_at.contains(&tick) {
            cluster.computer_starts();
            arms_the_ground(&mut cluster);
        }
        cluster.runs(1);
        let owned = world_on(&mut cluster.topo, SHARD).resource::<OwnedTransients>();
        let thing = owned.0.get(&id).or_else(|| owned.still().get(&id));
        let pose = thing.expect("the crate is in the planet's realm").pose;
        let at = pose.pos.delta_m(LatticePos::ORIGIN, pose.frame.tier());
        path.insert(pose.universe_tick.0, (at, pose.vel));
    }
    let world = world_on(&mut cluster.topo, SHARD);
    Slide {
        path,
        waits: world.resource::<StubStats>().ground_waits,
        rests: world
            .resource::<OwnedTransients>()
            .still()
            .get(&id)
            .is_some(),
    }
}

/// How long a slide is watched: the crate falls for about 13 s, slides for about 11, and rests.
const SLIDE_TICKS: u64 = 560;

/// ★ G-BODY-JOINED: A CRATE SLIDES ON AS IF ITS GROUND HAD NEVER LEFT THE MEMORY (rule W; the step 1 plan's §3.122 item
/// 3 (k)). The realm's own steps read the game's own ground over the game's own provider here; each side's gates play
/// the other side.
/// 1. A crate falls onto a plain that nobody saw before, from over the coarser ground, which stands metres over the
///    plain there. The work makes its tiles for it, with no viewer, and it comes to rest on the finest ground.
/// 2. The same crate does the same, and the planet's computer loses all that its memory held of the ground three times:
///    while the crate falls, while it slides, and when it rests. The moving crate waits for some ticks while its tiles
///    are read back, and takes the steps that it missed. Its whole path is the first one's, bit for bit.
///
/// PREDICTED before its run: PASSES. Where the ground says that nothing is on its way, the sliding crate takes a step
/// on the coarser ground, metres over the plain, and the paths part.
#[test]
fn a_crate_slides_on_as_if_its_ground_had_never_left_the_memory() {
    let planet = Planet::new();
    let _ = planet.computer();
    let dir = places().next().expect("a place");
    // (The tile's played height, and the coarser ground there.)
    let radius_m = planet.world.body.radius_m();
    let tiles = {
        let now = planet.now.lock().expect("the planet");
        let rig = now.as_ref().expect("a computer runs").rig();
        trodden(&rig, dir * (radius_m + 500.0))
    };
    let nearest = tiles.into_iter().find(|(level, _)| *level == FineLevel::L2);
    let content = planet.truth(|truth| truth.finished(nearest.expect("a 16 m tile")));
    let ground_m = radius_m + 500.0 + f64::from(content.expect("the lake settled") % HEIGHTS);
    let rows = ShardGround::new(planet.world.body, Arc::clone(&planet.world.artifact), None);
    let coarse_m = rows.radius_m(dir).expect("the rows");
    assert!(coarse_m > ground_m + 5.0, "{coarse_m} over {ground_m}");

    let [stays, lost] = [&[][..], &[120, 330, 540]].map(|lost_at| slides(dir, lost_at));
    let falls = |at: u64| {
        stays
            .path
            .values()
            .nth(at as usize)
            .map(|(at, _)| at.length())
    };
    println!(
        "waits {} and {}, stamps {} and {}; {:?} m at the first loss, {:?} m at the second one",
        stays.waits,
        lost.waits,
        stays.path.len(),
        lost.path.len(),
        falls(120).map(|m| m - ground_m),
        falls(330).map(|m| m - ground_m),
    );
    assert!(
        falls(120) > Some(ground_m + 1.0),
        "it falls at the first loss"
    );
    assert!(
        falls(330) < Some(ground_m + 0.01),
        "it slides at the second one"
    );
    assert!(stays.rests & lost.rests, "both crates rest");
    let (_, (rest, _)) = stays.path.last_key_value().expect("a path");
    let over_m = rest.length() - ground_m;
    assert!(
        over_m.abs() < 0.01,
        "it rests on the finest ground: {over_m} m"
    );
    let again = lost.waits - stays.waits;
    assert!(
        (2..=8).contains(&again),
        "it waits for its ground twice: {again}"
    );
    let parted = lost
        .path
        .iter()
        .find(|(tick, at)| stays.path.get(tick).is_some_and(|b| b != *at));
    assert_eq!(parted, None, "the paths are one");
    assert_eq!(lost.path.last_key_value(), stays.path.last_key_value());
}
