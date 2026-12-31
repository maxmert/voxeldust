//! ★ G-GROUND-ARRIVES (the physics track's F8-15d, ruling PH83; the step 1 plan's §3.122): THE SOLVED GROUND OF A
//! PLANET REACHES EVERY PLAYER, WHOLE AND ONCE, through the parts that the game runs ([`vd_tests::ground_rig`]): the
//! planet's shard with its two ships, the star system's shard that states the planet's charter, the gateway with its
//! cache, and the network between them.
//!
//! The ship's own tests answer a gateway that this repository wrote as a model, and the gateway's own tests ask a
//! planet's computer that is a model too. Here both are the real ones. Only the ground is stated by this test
//! ([`Solved`]): its places are named by the generator's own rules, as the game's provider names them, and each record
//! is a message that names itself, so what a client got can be counted. (The game's own provider goes through the same
//! rig in vd-bins: G-GROUND-JOINED.)
//!
//! **Example.** Two players stand on the planet, one on each side. The cable between the gateway and the planet's shard
//! is cut for five seconds, and the first player walks round the planet meanwhile. The cable is back: some seconds
//! later each client has every tile that its player's eye reads, and no tile came twice.

use std::cell::Cell;
use std::collections::BTreeMap;
use std::sync::{Arc, Mutex, MutexGuard};

use vd_core::glam::DVec3;
use vd_core::ground_place::{GroundTile, Place, PlaceId};
use vd_core::ids::NodeId;
use vd_core::rng::SplitMix64;
use vd_harness::fabric::LinkPolicy;
use vd_sim::io::{Bytes, Store};
use vd_sim::stub::artifact_ship::TileSource;
use vd_sim::stub::fine_ship::{
    Cargo, FineTiles, GroundWork, Kind, NONE_HELD, Opened, RecordName, Stored, Unread, ViewPlaces,
};
use vd_terrain::fine::place::{PlaceName, PlaceRules};
use vd_tests::ground_rig::{
    Ground, NODES, RADIUS_M, Rig, even_climate, levels_of, places, planet_body,
};
use vd_tests::rigs::PLANET;
use vd_tests::{GATEWAY, SHARD};
use vd_wire::channels::BulkMsg;
use vd_wire::session_flow::ArtifactView;

/// The solved ground's digest.
const DIGEST: [u64; 2] = [3, 1];
/// The finest mean level that a tile is made at where the views read its coarse levels alone.
const FAR_FIRST_LEVEL: u8 = 2;
/// The bytes of one part of a record: half a page, so a player's whole ground is some megabytes.
const PART_BYTES: usize = 2_000;
/// ★ HOW MANY PARTS EACH RECORD OF A TILE HAS: a computer can stop, and a cable can be cut, in the middle of one.
const PARTS: u32 = 2;
/// How many parts the far record has.
const FAR_PARTS: u32 = 3;
/// How many parts the wind over the sea has, once the planet's climate is known.
const WIND_PARTS: u32 = 2;
/// For how many ticks the gateway keeps a ground after the last word that named it: six holds of two beats and a tick.
const KEPT_TICKS: u64 = 126;
/// How many records the planet's workers make in a tick, and how many of them the window holds.
const HANDS: usize = 48;
const WINDOW: usize = 64;

fn encoded(part: &BulkMsg) -> Bytes {
    vd_sim::io::bytes(postcard::to_allocvec(part).expect("a part encodes"))
}

/// The head of the planet's ground, and its pyramid: one level, all of it at nought metres. Where the climate is known
/// the head states the wind's parts.
fn head(has_climate: bool) -> BulkMsg {
    BulkMsg::ArtifactHead {
        realm: PLANET,
        world_tag: 9,
        version: 2,
        edge: NODES,
        digest: DIGEST,
        tiles_per_edge: 1,
        levels: 1,
        sea_m: 0,
        coast_parts: 0,
        low_m: 0,
        high_m: 0,
        wind_parts: if has_climate { WIND_PARTS } else { 0 },
        records: true,
    }
}

fn pyramid() -> BulkMsg {
    let side = NODES as usize / 2;
    BulkMsg::ArtifactPyramid {
        realm: PLANET,
        level: 1,
        part: 0,
        parts: 1,
        z_m: vec![0; 6 * side * side],
        water_m: Vec::new(),
    }
}

/// The record of the planet's climate, with the wind over its sea.
fn wind() -> Vec<BulkMsg> {
    let record = even_climate().to_bytes();
    assert!(vd_terrain::sea_wind::SeaWind::from_bytes(&record).is_some());
    let cuts = record.chunks(record.len().div_ceil(WIND_PARTS as usize));
    let parts = cuts.zip(0..).map(|(bytes, part)| BulkMsg::ArtifactWind {
        realm: PLANET,
        part,
        parts: WIND_PARTS,
        bytes: bytes.to_vec(),
    });
    parts.collect()
}

/// One of the artifact's own tiles: its rows, then its rock record's parts.
fn rows((_, face, tx, ty): GroundTile) -> Vec<Bytes> {
    let rows = BulkMsg::ArtifactTile {
        realm: PLANET,
        face,
        tx,
        ty,
        rows: vec![7; PART_BYTES],
    };
    let rocks = (0..PARTS).map(|part| BulkMsg::ArtifactRecordPart {
        realm: PLANET,
        face,
        tx,
        ty,
        part,
        parts: PARTS,
        bytes: vec![part as u8; PART_BYTES],
    });
    let messages = std::iter::once(rows).chain(rocks);
    messages.map(|message| encoded(&message)).collect()
}

/// The record of one mean level of a fine tile. Its first part states the level.
fn ground((level, face, tx, ty): GroundTile, mean: u8) -> impl Iterator<Item = Bytes> {
    let label = [vd_terrain::fine::tile::RANGE_FORM, mean, 1, 0];
    (0..PARTS).map(move |part| {
        let mut bytes = label.repeat(usize::from(part == 0));
        bytes.resize(PART_BYTES, mean);
        encoded(&BulkMsg::FineTilePart {
            realm: PLANET,
            level,
            face,
            tx,
            ty,
            part,
            parts: PARTS,
            bytes,
        })
    })
}

/// The standing plants of a 16 m tile.
fn plants((_, face, tx, ty): GroundTile) -> Vec<Bytes> {
    let parts = (0..PARTS).map(|part| BulkMsg::PlantsPart {
        realm: PLANET,
        face,
        tx,
        ty,
        piece: vd_terrain::plants::record::PLANTS_PIECE,
        part,
        parts: PARTS,
        bytes: vec![1; PART_BYTES],
    });
    parts.map(|part| encoded(&part)).collect()
}

/// One part of the planet's far record.
fn far(part: u32) -> BulkMsg {
    BulkMsg::ArtifactLakes {
        realm: PLANET,
        part,
        parts: FAR_PARTS,
        bytes: vec![part as u8; PART_BYTES],
    }
}

/// The records of a tile's levels from `need` up to `held`, one a level, the coarsest first.
fn levels((tile, held): (GroundTile, u8), need: u8) -> Vec<Bytes> {
    let levels = (need..held.min(levels_of(tile.0))).rev();
    levels.flat_map(|level| ground(tile, level)).collect()
}

/// ★ THE SOLVED GROUND OF THE PLANET, as this test states it to the two ships of the planet's shard.
#[derive(Clone)]
struct Solved {
    facts: Arc<Facts>,
    went: Went,
    /// Whether the planet's climate is known, so the ground has its wind; and the number of this source at its
    /// computer.
    has_climate: bool,
    revision: u64,
}

/// ★ HOW OFTEN EACH RECORD WENT TO THE GATEWAY, by its level: the planet's computers read a record to send it, and for
/// nothing else.
type Went = Arc<Mutex<BTreeMap<(RecordName, u8), u32>>>;

struct Facts {
    rules: PlaceRules,
    /// The finest level that the realm has of each record: what the workers made, some ticks after it was first asked
    /// for.
    has: Mutex<BTreeMap<RecordName, u8>>,
}

impl Solved {
    /// The ground of a planet's computer that has just started: nothing is made yet.
    fn new(has_climate: bool, went: &Went) -> Solved {
        let pixel_rad = vd_core::geometry::drawable_theta_min_rad();
        let rules = PlaceRules::of(&planet_body(), (0, 0, 0), 1, pixel_rad);
        let rules = rules.expect("a macro lattice");
        let has = Mutex::default();
        Solved {
            facts: Arc::new(Facts { rules, has }),
            went: Arc::clone(went),
            has_climate,
            revision: 1,
        }
    }

    fn has(&self) -> MutexGuard<'_, BTreeMap<RecordName, u8>> {
        self.facts.has.lock().expect("the stated ground")
    }

    /// The levels of a record go to the gateway.
    fn goes(&self, record: RecordName, levels: std::ops::Range<u8>) {
        let mut went = self.went.lock().expect("the count");
        for level in levels {
            *went.entry((record, level)).or_default() += 1;
        }
    }

    /// The place of a name.
    fn list(&self, id: PlaceId) -> Place {
        let name = PlaceName::of_id(id.0);
        let read = (name.level, name.read_at());
        Place::of(id.0, read, self.facts.rules.tiles(name))
    }
}

/// The ground under a view: flat, at the radius.
const UNDER: Option<(f64, f64)> = Some((RADIUS_M, RADIUS_M));

impl TileSource for Solved {
    fn digest(&self) -> [u64; 2] {
        DIGEST
    }
    fn revision(&self) -> u64 {
        self.revision
    }
    fn head(&self) -> Bytes {
        encoded(&head(self.has_climate))
    }
    fn artifact_parts(&self) -> Vec<Bytes> {
        let mut parts = vec![pyramid()];
        parts.extend(self.has_climate.then(wind).unwrap_or_default());
        parts.iter().map(encoded).collect()
    }
    fn place_under(&self, view: &ArtifactView) -> Option<PlaceId> {
        let name = self.facts.rules.base(view.dir, view.radial_m, UNDER);
        name.map(|name| PlaceId(name.id()))
    }
    fn place(&self, id: PlaceId) -> Place {
        self.list(id)
    }
    fn tile(&self, face: u8, tx: u32, ty: u32) -> Option<Vec<Bytes>> {
        let tile = (0, face, tx, ty);
        self.goes((tile, Kind::Ground), 0..1);
        Some(rows(tile))
    }
}

/// A record on its way.
#[derive(Debug)]
struct Parts(std::vec::IntoIter<Bytes>);

impl Cargo for Parts {
    fn next(&mut self, _store: Option<&dyn Store>) -> Result<Option<Bytes>, Unread> {
        Ok(self.0.next())
    }
}

impl FineTiles for Solved {
    fn places(&self, view: &ArtifactView) -> ViewPlaces {
        let (rules, dir, radial_m) = (&self.facts.rules, view.dir, view.radial_m);
        let fine = rules.fine(dir, radial_m, UNDER);
        let plants = rules.plants(dir, radial_m, &fine).into_iter();
        let ground = fine.iter().map(|name| (PlaceId(name.id()), name.need));
        ViewPlaces {
            ground: ground.collect(),
            plants: plants.map(|name| PlaceId(name.id())).collect(),
        }
    }
    fn place(&self, id: PlaceId) -> Place {
        self.list(id)
    }
    fn window(&self) -> usize {
        WINDOW
    }
    fn tick(
        &self,
        _store: Option<&mut dyn Store>,
        work: &GroundWork<'_>,
    ) -> Vec<(RecordName, Stored)> {
        let whole_from = |need: u8| {
            if need < FAR_FIRST_LEVEL {
                0
            } else {
                FAR_FIRST_LEVEL
            }
        };
        let ground = work.ground.iter();
        let ground = ground.map(|(tile, need)| ((*tile, Kind::Ground), whole_from(*need)));
        let plants = work.plants.iter().map(|tile| ((*tile, Kind::Plants), 0));
        let made: Vec<(RecordName, u8)> = ground.chain(plants).take(HANDS).collect();
        self.has().extend(made.iter().copied());
        let never = false;
        let made = made.into_iter();
        made.map(|(record, finest)| (record, Stored { finest, never }))
            .collect()
    }
    fn stored(&self, _store: Option<&dyn Store>, record: RecordName) -> Option<Stored> {
        let finest = self.has().get(&record).copied();
        Some(Stored {
            finest: finest.unwrap_or(NONE_HELD),
            never: false,
        })
    }
    fn read(
        &self,
        _store: Option<&dyn Store>,
        (tile, kind): RecordName,
        held: u8,
        to: u8,
    ) -> Opened {
        let (parts, went): (Vec<Bytes>, _) = match kind {
            Kind::Ground => (levels((tile, held), to), to..held.min(levels_of(tile.0))),
            Kind::Plants => (plants(tile), 0..1),
        };
        self.goes((tile, kind), went);
        let bytes = parts.iter().map(|part| part.len()).sum();
        Opened::Cargo(Box::new(Parts(parts.into_iter())), bytes)
    }
    fn forget(&self, _tiles: &[GroundTile]) {}
    fn far_lakes(&self) -> Option<Arc<[Bytes]>> {
        Some((0..FAR_PARTS).map(|part| encoded(&far(part))).collect())
    }
}

/// The planet of the evening: each of its computers starts with nothing made.
struct Stated {
    /// Whether the planet's climate is known. It stands in the store from then on.
    has_climate: Cell<bool>,
    /// What went to the gateway, whichever computer sent it.
    went: Went,
}

impl Stated {
    fn new(has_climate: bool) -> Stated {
        let (has_climate, went) = (Cell::new(has_climate), Went::default());
        Stated { has_climate, went }
    }

    /// The ground of a computer of the planet that starts now.
    fn solved(&self) -> Solved {
        Solved::new(self.has_climate.get(), &self.went)
    }

    /// ★ HOW MANY RECORDS WENT TO THE GATEWAY ONCE MORE since this was asked last, each level of a tile counted by
    /// itself.
    fn went_again(&self) -> usize {
        let mut went = self.went.lock().expect("the count");
        let again = went.values().filter(|times| **times > 1).count();
        went.values_mut().for_each(|times| *times = 1);
        again
    }
}

/// The planet's computer has computed the climate: it states the wind too, with a newer source.
fn the_climate_lands(rig: &mut Rig<Stated>) {
    assert!(!rig.ground.has_climate.replace(true), "it lands once");
    let newer = Solved {
        revision: 2,
        ..rig.ground.solved()
    };
    rig.says_more(Box::new(newer));
}

impl Ground for Stated {
    fn computer(&self) -> (Box<dyn TileSource>, Box<dyn FineTiles>) {
        let solved = self.solved();
        (Box::new(solved.clone()), Box::new(solved))
    }
    fn band(&self) -> ((i32, i32, i16), u32) {
        ((0, 0, 0), 1)
    }
    fn drawn_m(&self) -> (f64, f64) {
        (0.0, 0.0)
    }
    fn stream(&self) -> Vec<Bytes> {
        self.solved().artifact_parts()
    }
    fn rows(&self, tile: GroundTile) -> Vec<Bytes> {
        rows(tile)
    }
    fn ground(&self, tile: GroundTile, need: u8) -> Vec<Bytes> {
        levels((tile, NONE_HELD), need)
    }
    fn plants(&self, tile: GroundTile) -> Vec<Bytes> {
        plants(tile)
    }
    fn far(&self) -> Vec<Bytes> {
        (0..FAR_PARTS).map(|part| encoded(&far(part))).collect()
    }
}

/// ★ G-GROUND-ARRIVES: THE STORY OF ONE EVENING. Each act ends with every client's ground whole and nothing twice; and
/// the planet's computers send the gateway nothing twice that it still keeps.
///
/// 1. Two players log in at two places.
/// 2. The first one stands at a new place and goes home, and some ticks later the second one comes there. The gateway
///    keeps a place for 126 ticks after the last view that read it, and says so; the planet's shard counts on that.
///    Example: at 110 ticks the gateway still has the place, and nothing goes to it again; at 130 all of it does.
/// 3. The cable between the gateway and the planet's shard is cut for five seconds, and the first player walks to a new
///    place meanwhile. The gateway kept every place.
/// 4. The gateway's words alone wait in the cable for five seconds. (So it is for a pilot in orbit, whose way the star
///    system's shard states over another cable.) The first player leaves its place meanwhile, and the last words that
///    name the place come late. Three seconds later the gateway has let the place go, and the second player comes
///    there. The planet's shard dates each word by the gateway's own statements, so it does not count on that place.
/// 5. The planet's computer has computed the climate at last. Each client gets its record, and nothing of the rest
///    again.
/// 6. The planet's computer starts again and knows nothing of what it sent. The climate stands in its store.
/// 7. A third player logs in while the cable loses every third message.
#[test]
fn g_ground_arrives_whole_and_once_through_the_real_parts() {
    let mut rig = Rig::new(5, Stated::new(false));
    let mut places = places();
    let mut next = || places.next().expect("a place of the evening");
    let home = next();
    let first = rig.joins(home);
    let second = rig.joins(next());
    rig.arrives("two players log in at two places");
    assert_eq!(rig.ground.went_again(), 0, "each record went once");

    for empty in [5, 45, 66, 72, 78, 84, 95, 110, 130, 180] {
        let here = next();
        rig.goes(first, here);
        rig.arrives("the first player goes to a new place");
        rig.stands(first, home);
        rig.runs(empty);
        rig.goes(second, here);
        rig.arrives(&format!("the place was empty for {empty} ticks"));
        let again = rig.ground.went_again();
        let must = if empty <= KEPT_TICKS {
            again == 0
        } else {
            again > 200
        };
        assert!(must, "{again} records went again after {empty} ticks");
    }

    let cut = LinkPolicy {
        partitioned: true,
        ..LinkPolicy::default()
    };
    rig.link(cut);
    rig.runs(10);
    rig.goes(first, next());
    rig.runs(90);
    rig.link(LinkPolicy::default());
    rig.arrives("the cable to the planet's shard was cut for five seconds");
    assert_eq!(rig.ground.went_again(), 0, "the gateway kept every place");

    let left = next();
    rig.goes(first, left);
    rig.arrives("the first player goes to one more place");
    rig.fabric.set_policy(GATEWAY, SHARD, cut);
    rig.runs(10);
    rig.goes(first, next());
    rig.runs(90);
    rig.link(LinkPolicy::default());
    rig.runs(65);
    rig.goes(second, left);
    rig.arrives("the last words of a place waited five seconds in the cable");
    assert!(
        rig.ground.went_again() > 200,
        "the gateway let the place go"
    );

    the_climate_lands(&mut rig);
    rig.arrives("the planet's climate is known");
    assert_eq!(rig.ground.went_again(), 0, "the climate alone is new");

    rig.computer_starts();
    rig.goes(first, next());
    rig.arrives("the planet's computer knows nothing of what it sent");

    rig.link(LinkPolicy {
        drop_p: 0.3,
        max_extra_delay_ticks: 5,
        ..LinkPolicy::default()
    });
    let _ = rig.joins(next());
    rig.goes(first, next());
    rig.arrives("a third player logs in while the cable loses every third message");
}

/// What the evenings held, so that a run can say that they were some.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Held {
    /// How often a player went to another place, and how often one logged out and another one came.
    walks: u32,
    leaves: u32,
    /// How often the cable to the planet's computer was cut both ways, for the gateway's words alone, and how often it
    /// lost messages or was slow.
    cuts: u32,
    late_words: u32,
    bad_lines: u32,
    /// How often that computer took no word, and in how many ticks the gateway threw the oldest words away then.
    full: u32,
    thrown: u32,
    /// How often the planet's computer and the gateway's started again.
    computers: u32,
    gateways: u32,
    /// Whether the planet's climate became known in the evening.
    climates: u32,
}

/// For how many views the gateway's node has room, for a computer that takes none. (The game's has room for 4 MiB, thirty
/// thousand of them.)
const VIEWS: usize = 40;

/// ★ ONE EVENING: three players on a planet whose computer has a beat of its own, and forty things that happen one
/// after the other. In the end every cable is whole and everybody stands still, and each player has the whole ground.
///
/// In two evenings of three the planet's climate becomes known somewhere among the forty things; in the third one it
/// stood in the store before. (It has dice of its own, so it moves nothing else.)
///
/// Then one more player logs in and walks round every place of the evening. Its client has nothing yet, so it sees each
/// tile that the gateway's copy lacks; the others can have such a tile from an earlier visit.
fn evening(seed: u64) -> Held {
    let mut rng = SplitMix64::new(seed);
    let mut held = Held::default();
    let beat = [5, 10, 20][rng.range_u64(0, 3) as usize];
    let lands = SplitMix64::new(!seed).range_u64(0, 60);
    let mut rig = Rig::beside(seed, Stated::new(lands >= 40), beat);
    rig.has_room_for(VIEWS);
    // (Few places, so that the players come back to them.)
    let all: Vec<DVec3> = places().collect();
    let at = rng.range_u64(0, all.len() as u64) as usize;
    let some: Vec<DVec3> = all.iter().cycle().skip(at).take(5).copied().collect();
    let somewhere = |rng: &mut SplitMix64| some[rng.range_u64(0, some.len() as u64) as usize];
    for _ in 0..3 {
        rig.joins(somewhere(&mut rng));
    }
    let cut = LinkPolicy {
        partitioned: true,
        ..LinkPolicy::default()
    };
    let bad = LinkPolicy {
        drop_p: 0.3,
        max_extra_delay_ticks: 20,
        ..LinkPolicy::default()
    };
    let full = LinkPolicy {
        send_reject_p: 1.0,
        ..LinkPolicy::default()
    };
    for thing in 0..40 {
        if thing == lands {
            the_climate_lands(&mut rig);
            held.climates += 1;
        }
        let what = rng.range_u64(0, 100);
        let words = |rig: &Rig<Stated>, policy| rig.fabric.set_policy(GATEWAY, SHARD, policy);
        let counts = match what {
            0..=6 => {
                rig.link(cut);
                &mut held.cuts
            }
            7..=14 => {
                words(&rig, cut);
                &mut held.late_words
            }
            15..=22 => {
                words(&rig, full);
                &mut held.full
            }
            23..=29 => {
                rig.link(bad);
                &mut held.bad_lines
            }
            30..=33 => {
                rig.computer_starts();
                &mut held.computers
            }
            34..=37 => {
                rig.link(LinkPolicy::default());
                let who = *rig.clients.keys().next().expect("a player");
                rig.leaves(who);
                rig.joins(somewhere(&mut rng));
                &mut held.leaves
            }
            38..=39 => {
                rig.link(LinkPolicy::default());
                rig.gateway_starts();
                rig.has_room_for(VIEWS);
                for _ in 0..3 {
                    rig.joins(somewhere(&mut rng));
                }
                &mut held.gateways
            }
            _ => {
                let clients: Vec<NodeId> = rig.clients.keys().copied().collect();
                let who = clients[rng.range_u64(0, clients.len() as u64) as usize];
                rig.stands(who, somewhere(&mut rng));
                &mut held.walks
            }
        };
        *counts += 1;
        for _ in 0..rng.range_u64(1, 90) {
            rig.runs(1);
            held.thrown += u32::from(rig.threw_away() > 0);
        }
        if rng.chance(0.4) {
            rig.link(LinkPolicy::default());
        }
    }
    rig.link(LinkPolicy::default());
    let what = format!("evening {seed} beside a beat of {beat}: {held:?}");
    rig.arrives(&what);
    let now: Vec<DVec3> = rig.clients.values().copied().collect();
    let last = rig.joins(now[0]);
    for (stop, dir) in now.iter().chain(&some).enumerate() {
        rig.stands(last, *dir);
        rig.arrives(&format!("{what}: stop {stop} of the new player"));
    }
    held
}

/// The evenings of these seeds, and that they held enough of everything.
fn evenings(seeds: impl Iterator<Item = u64>) {
    let mut all = [0; 10];
    for seed in seeds {
        let held = evening(seed);
        println!("evening {seed}: {held:?}");
        let held = [
            held.walks,
            held.leaves,
            held.cuts,
            held.late_words,
            held.bad_lines,
            held.full,
            held.thrown,
            held.computers,
            held.gateways,
            held.climates,
        ];
        for (all, held) in all.iter_mut().zip(held) {
            *all += held;
        }
    }
    assert!(all.iter().all(|times| *times > 0), "{all:?}");
}

/// ★ G-GROUND-EVENINGS (F8-15d, asked for by both of its reviews; ruling PH83; the step 1 plan's §3.122; written before
/// its run): WHATEVER HAPPENS ON AN EVENING, IN THE END EACH PLAYER HAS THE WHOLE GROUND, AND NOTHING CAME TWICE. Both
/// halves are the real ones: the planet's shard with its two ships, and the gateway with its cache. The planet's
/// computer has a beat of its own; players walk, log out and log in; cables are cut both ways or one way, are slow or
/// lose messages; the gateway throws its oldest words away; both computers start again.
///
/// **Example.** The gateway's words for the planet's computer wait in a cut cable while a pilot flies to the mountains,
/// and the oldest of them are thrown away. The pilot flies back to the spaceport when the cable is whole again. The
/// planet's computer learns from the gateway's next statement that the gateway let the spaceport go meanwhile.
/// (The last three are the first ones, of two hundred, that show three faults put in on purpose: the gateway lets a
/// ground go after half of the time that it states, evening 4; the planet's computer counts on a ground for three
/// times the time that the gateway states, evening 45; and it dates the gateway's words by its own clock, evening 133.)
#[test]
fn g_ground_evenings_whatever_happens_the_ground_is_whole_and_once() {
    evenings([0, 2, 4, 45, 133].into_iter());
}

/// The same with two hundred evenings: `cargo test --release -p vd-tests --test ground_arrives_e2e -- --ignored`.
#[test]
#[ignore = "a wide run: run it in a release build after a change of the ground's way"]
fn g_ground_evenings_two_hundred_evenings() {
    evenings(0..200);
}
