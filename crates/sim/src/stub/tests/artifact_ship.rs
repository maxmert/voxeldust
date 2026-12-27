//! ★ THE ARTIFACT SHIP ON THE SCHEDULE (slice 8c stage C4c and the far-view ship): a gateway's want is answered with
//! the head and the pyramid's parts, paced, on the realm audience, once; a stale want is dropped; a want for another
//! realm is refused; the tiles a viewer's view reaches go four a tick and each once to that gateway's cache, the places
//! under several views in turn (F8-15d); ★ ONE PATH (ruling B88): an occupant is shipped no tile of its own — its
//! gateway's view of it is; nothing ships with no source or no authority; ★ a source that lands later over the same
//! artifact (its climate record, its far shares) is sent again, once, to each gateway that draws the realm.

use super::*;
use crate::stub::artifact_ship::{ArtifactSource, ArtifactWants, TILE_BYTES_PER_TICK, TileSource};
use vd_core::ground_place::{Place, PlaceId};
use vd_wire::session_flow::{ArtifactView, BulkAudience, CopyStatement, ShardToGateway};

/// The place `id` over the tiles `tiles` of the face `face`.
fn place_of(id: PlaceId, face: u8, tiles: std::ops::Range<u32>) -> Place {
    let tiles = tiles.map(|k| (0, face, k, 0)).collect();
    Place { id, need: 0, tiles }
}

/// A stated source: one head, eleven pyramid parts (more than one tick's pace), six tiles under
/// any direction off the centre (five the source holds). It counts how often its parts are asked
/// for: the emitter may ask only on a tick with a want it answers. The count is the source's OWN
/// (a shared static raced between tests of one binary: 3 against 2 in the coverage run). Its number
/// is stated too: a later source over the same artifact has another.
#[derive(Default)]
struct Stated {
    asked: std::sync::Arc<std::sync::atomic::AtomicU32>,
    revision: u64,
}

pub(super) const DIGEST: [u64; 2] = [0xD1, 0xD2];

/// The rig's realm once its ground is solved: it states the digest of the stated sources.
pub(super) fn solved() -> StubConfig {
    StubConfig {
        artifact: Some(DIGEST),
        ..config()
    }
}

impl TileSource for Stated {
    fn digest(&self) -> [u64; 2] {
        DIGEST
    }
    fn revision(&self) -> u64 {
        self.revision
    }
    fn head(&self) -> crate::io::Bytes {
        crate::io::bytes(vec![0xA0])
    }
    fn artifact_parts(&self) -> Vec<crate::io::Bytes> {
        self.asked.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        (0..11u8).map(|k| crate::io::bytes(vec![0xB0, k])).collect()
    }
    fn place_under(&self, view: &ArtifactView) -> Option<PlaceId> {
        // The view's distance from the centre is handed to the source, in metres of the realm's
        // frame.
        assert!(view.radial_m > 0.0, "{}", view.radial_m);
        // (A view of the far side looks down -Z.)
        Some(PlaceId(u128::from(view.dir[2] < 0.0)))
    }
    fn place(&self, id: PlaceId) -> Place {
        // The far side reads ground this artifact's lattice does not cover: the source names tiles
        // past the lattice, and the gateway gets no tile at all.
        let tiles = [0..6, 5..7][id.0 as usize].clone();
        place_of(id, 2, tiles)
    }
    fn tile(&self, face: u8, tx: u32, ty: u32) -> Option<Vec<crate::io::Bytes>> {
        (tx < 5).then(|| vec![crate::io::bytes(vec![0xC0, face, tx as u8, ty as u8])])
    }
}

/// The bulk bytes the shard sent to the gateway this tick with the audience given, in order.
fn bulks(sent: &[(NodeId, MsgClass, Vec<u8>)], want: &BulkAudience) -> Vec<Vec<u8>> {
    sent.iter()
        .filter(|(to, class, _)| *to == GATEWAY && *class == MsgClass::Bulk)
        .filter_map(
            |(_, _, bytes)| match postcard::from_bytes::<ShardToGateway>(bytes) {
                Ok(ShardToGateway::BulkFor {
                    audience, bytes, ..
                }) if audience == *want => Some(bytes),
                _ => None,
            },
        )
        .collect()
}

/// The tiles' own messages among them (their first byte 0xC0 and up): a gateway whose first word to this
/// shard is a view gets the head and the parts beside its tiles.
fn tiles_of(sent: &[(NodeId, MsgClass, Vec<u8>)], want: &BulkAudience) -> Vec<Vec<u8>> {
    let mut out = bulks(sent, want);
    out.retain(|b| b[0] >= 0xC0);
    out
}

fn want_msg(realm: RealmId, digest: [u64; 2]) -> Inbound {
    want_msg_from(GATEWAY, realm, digest)
}

/// The head want of the gateway given.
fn want_msg_from(gateway: NodeId, realm: RealmId, digest: [u64; 2]) -> Inbound {
    wire_msg(
        gateway,
        MsgClass::Control,
        &GatewayToShard::ArtifactWant {
            realm,
            digest,
            view: None,
        },
    )
}

fn view_msg(realm: RealmId, digest: [u64; 2], radial_m: f64) -> Inbound {
    view_msg_dir(realm, digest, [0.0, 0.0, 1.0], radial_m)
}

/// The same viewer's want, from a stated direction: a gateway that composes the realm's far side
/// states the direction its session looks from.
fn view_msg_dir(realm: RealmId, digest: [u64; 2], dir: [f64; 3], radial_m: f64) -> Inbound {
    wire_msg(
        GATEWAY,
        MsgClass::Control,
        &GatewayToShard::ArtifactWant {
            realm,
            digest,
            view: Some(ArtifactView { dir, radial_m }),
        },
    )
}

/// The gateway says that it speaks for its copy `copy` of the realm's ground (F8-15d).
fn copy_msg(realm: RealmId, copy: u64) -> Inbound {
    let (at, kept) = (TickId(1), 126);
    let stated = ArtifactView::nobody(CopyStatement { at, kept, copy });
    view_msg_dir(realm, DIGEST, stated.dir, stated.radial_m)
}

/// ★ THE ONE TILE PATH: a viewer's want reaches the tiles the source names under its view,
/// which go out four a tick on the realm audience, each once per gateway; a second view of the
/// same ground adds nothing. ★ F8-15d: a head want brings the head and the parts, and no tile
/// again; another copy of the gateway's gets all of its tiles again. A view that comes before the
/// source is here is not kept: the gateway says it again at its next beat.
#[test]
fn a_viewers_want_is_answered_with_tiles_on_the_realm_audience_each_once() {
    let mut rig = Rig::with_config(solved());
    rig.grant_realm();
    let realm = config().realm;
    let audience = BulkAudience::Realm(realm);
    let looks = || view_msg(realm, DIGEST, 1_000.0);
    // Before the source is here no view waits.
    let _ = rig.tick(vec![copy_msg(realm, 1), looks()]);
    assert!(rig.world.resource::<ArtifactWants>().1.is_empty());
    *rig.world.resource_mut::<ArtifactSource>() = ArtifactSource(Some(Box::new(Stated::default())));
    assert!(bulks(&rig.tick(vec![]), &audience).is_empty());
    // The source names six tiles (five it holds): four this tick, one the next, then nothing.
    // (The head and its parts go beside them: this process never answered this gateway.)
    let out = tiles_of(&rig.tick(vec![copy_msg(realm, 1), looks()]), &audience);
    assert_eq!(out.len(), 4);
    assert_eq!(out[0], vec![0xC0, 2, 0, 0]);
    let out = tiles_of(&rig.tick(vec![]), &audience);
    assert_eq!(out, vec![vec![0xC0, 2, 4, 0]]);
    assert!(tiles_of(&rig.tick(vec![]), &audience).is_empty());
    // The same view again: every tile is held by that gateway already.
    let _ = rig.tick(vec![copy_msg(realm, 1), looks()]);
    assert!(bulks(&rig.tick(vec![]), &audience).is_empty());
    assert_eq!(rig.world.resource::<StubStats>().artifact_tiles_sent, 5);
    // The stream of the head and its parts goes again where the gateway asks for it, and no tile with it.
    let words = vec![want_msg(realm, DIGEST), copy_msg(realm, 1), looks()];
    let mut out = bulks(&rig.tick(words), &audience);
    out.extend(bulks(&rig.tick(vec![]), &audience));
    let marks: Vec<u8> = out.iter().map(|b| b[0]).collect();
    assert_eq!(marks, [vec![0xA0], vec![0xB0; 11]].concat());
    // Another copy of the gateway's holds nothing yet; a view that came before its first word counts for it too.
    let words = vec![looks(), copy_msg(realm, 2)];
    let mut out = bulks(&rig.tick(words), &audience);
    out.extend(bulks(&rig.tick(vec![]), &audience));
    let tiles: Vec<u8> = out.iter().map(|b| b[2]).collect();
    assert_eq!(tiles, [0, 1, 2, 3, 4]);
}

#[test]
fn a_gateways_want_is_answered_paced_on_the_realm_audience_once() {
    let mut rig = Rig::with_config(solved());
    rig.grant_realm();
    let realm = config().realm;
    let audience = BulkAudience::Realm(realm);
    // A want before the source is here waits; a want for another realm is refused.
    let _ = rig.tick(vec![
        want_msg(realm, DIGEST),
        want_msg(RealmId::Planet(99), DIGEST),
    ]);
    assert_eq!(rig.world.resource::<StubStats>().artifact_wants_received, 1);
    assert_eq!(rig.world.resource::<StubStats>().artifact_wants_foreign, 1);
    assert_eq!(rig.world.resource::<ArtifactWants>().0.len(), 1);
    let counter = std::sync::Arc::new(std::sync::atomic::AtomicU32::new(0));
    *rig.world.resource_mut::<ArtifactSource>() = ArtifactSource(Some(Box::new(Stated {
        asked: std::sync::Arc::clone(&counter),
        ..Stated::default()
    })));
    let asked = || counter.load(std::sync::atomic::Ordering::SeqCst);
    let asked_before = asked();
    // Tick one: the head and eight parts; tick two: the last three, and the want is done.
    let out = bulks(&rig.tick(vec![]), &audience);
    assert_eq!(out.len(), 1 + 8);
    assert_eq!(out[0], vec![0xA0]);
    assert_eq!(out[1], vec![0xB0, 0]);
    assert_eq!(out[8], vec![0xB0, 7]);
    let out = bulks(&rig.tick(vec![]), &audience);
    assert_eq!(out, vec![vec![0xB0, 8], vec![0xB0, 9], vec![0xB0, 10]]);
    assert!(rig.world.resource::<ArtifactWants>().0.is_empty());
    assert_eq!(asked() - asked_before, 2, "once per answering tick");
    // ★ With no want the source is never asked for its parts (the 96 ms tick of the second
    // flight): a quiet tick costs nothing.
    assert!(bulks(&rig.tick(vec![]), &audience).is_empty());
    assert_eq!(asked() - asked_before, 2);
    // A stale want (another digest) is dropped and counted, and asks for no parts; a fresh one
    // is answered again.
    let _ = rig.tick(vec![want_msg(realm, [1, 1])]);
    assert!(bulks(&rig.tick(vec![]), &audience).is_empty());
    assert_eq!(rig.world.resource::<StubStats>().artifact_wants_stale, 1);
    assert_eq!(asked() - asked_before, 2);
    // A want that arrives with the source here is answered on the same tick (the handler runs
    // before the emitter): the head and eight parts at once.
    assert_eq!(
        bulks(&rig.tick(vec![want_msg(realm, DIGEST)]), &audience).len(),
        9
    );
    {
        let stats = rig.world.resource::<StubStats>();
        assert_eq!(stats.artifact_heads_sent, 2);
        assert_eq!(stats.artifact_pyramid_parts_sent, 11 + 8);
        assert_eq!(stats.artifact_wants_received, 3);
    }
}

/// ★ ONE PATH (ruling B88, the owner: *"one way only — through gateway"*): an occupant standing over
/// tiles is shipped none of its own, on any audience; the tiles under it go to its gateway's cache
/// when the gateway states its view, as every other viewer's do. Example: a walker stands on the home
/// belt; the planet's shard sends her nothing directly, and her gateway's view of her brings the
/// tiles under her boots into its cache, from which she is served.
#[test]
fn an_occupant_is_shipped_no_tile_of_its_own() {
    let mut rig = Rig::with_config(solved());
    rig.grant_realm();
    let _ = rig.attach();
    let realm = config().realm;
    let source = ArtifactSource(Some(Box::new(Stated::default())));
    assert_eq!(format!("{source:?}"), "ArtifactSource { present: true }");
    *rig.world.resource_mut::<ArtifactSource>() = source;
    rig.world
        .resource_mut::<Dots>()
        .0
        .get_mut(&SESSION)
        .expect("the attached dot")
        .pose = StampedPose::at_rest(
        config().frame,
        DVec3::new(0.0, 0.0, 1_000.0),
        UniverseTick(5),
    );
    for _ in 0..3 {
        let sent = rig.tick(vec![]);
        assert!(bulks(&sent, &BulkAudience::Sessions(vec![SESSION])).is_empty());
        assert!(bulks(&sent, &BulkAudience::Realm(realm)).is_empty());
    }
    assert_eq!(rig.world.resource::<StubStats>().artifact_tiles_sent, 0);
    // Her gateway's view of her: the tiles under it go to the cache, four this tick.
    let out = tiles_of(
        &rig.tick(vec![view_msg(realm, DIGEST, 1_000.0)]),
        &BulkAudience::Realm(realm),
    );
    assert_eq!(out.len(), 4);
}

/// ★ A TILE QUEUES ONCE PER GATEWAY, whatever its sessions ask: two views of the same ground in
/// one tick name the same tiles, and the second view adds nothing the first one queued. Example:
/// a pilot and her wingman look at the same valley through one gateway; the planet's shard queues
/// that valley once and ships it once.
#[test]
fn two_views_in_one_tick_queue_each_tile_once() {
    let mut rig = Rig::with_config(solved());
    rig.grant_realm();
    let realm = config().realm;
    let audience = BulkAudience::Realm(realm);
    *rig.world.resource_mut::<ArtifactSource>() = ArtifactSource(Some(Box::new(Stated::default())));
    // Both views name the same six tiles: the first queues them, the second finds them queued.
    let out = tiles_of(
        &rig.tick(vec![
            view_msg(realm, DIGEST, 1_000.0),
            view_msg(realm, DIGEST, 2_000.0),
        ]),
        &audience,
    );
    assert_eq!(out.len(), 4);
    assert_eq!(out[0], vec![0xC0, 2, 0, 0]);
    // The queue held two tiles, never eight: the next tick ships the fifth, and the sixth is past
    // the lattice.
    let out = tiles_of(&rig.tick(vec![]), &audience);
    assert_eq!(out, vec![vec![0xC0, 2, 4, 0]]);
    assert_eq!(tiles_of(&rig.tick(vec![]), &audience).len(), 0);
    assert_eq!(rig.world.resource::<StubStats>().artifact_tiles_sent, 5);
}

/// ★ A TILE RECORD THAT SHIPS NOTHING IS DROPPED: a view over ground this artifact does not cover
/// names tiles past the lattice, so the queue drains with no tile out and the shard forgets that
/// gateway's tile record. Example: a gateway composes the planet's far side; the planet's shard
/// holds no tile there, ships nothing, and keeps no record of the ask.
#[test]
fn a_tile_record_that_ships_nothing_is_dropped() {
    let mut rig = Rig::with_config(solved());
    rig.grant_realm();
    let realm = config().realm;
    *rig.world.resource_mut::<ArtifactSource>() = ArtifactSource(Some(Box::new(Stated::default())));
    let sent = rig.tick(vec![view_msg_dir(realm, DIGEST, [0.0, 0.0, -1.0], 1_000.0)]);
    assert_eq!(tiles_of(&sent, &BulkAudience::Realm(realm)).len(), 0);
    assert_eq!(rig.world.resource::<StubStats>().artifact_tiles_sent, 0);
    // The gateway asked, the shard shipped nothing, and the record is gone.
    assert_eq!(rig.world.resource::<StubStats>().artifact_wants_received, 1);
    assert_eq!(rig.world.resource::<ArtifactWants>().1.len(), 0);
}

/// Without the realm's authority nothing ships, whatever the source holds or is asked.
#[test]
fn the_ship_waits_for_the_realms_authority() {
    let mut rig = Rig::with_config(solved());
    *rig.world.resource_mut::<ArtifactSource>() = ArtifactSource(Some(Box::new(Stated::default())));
    let _ = rig.attach_request(SESSION, GATEWAY);
    let _ = rig.tick(vec![want_msg(config().realm, DIGEST)]);
    let sent = rig.tick(vec![]);
    assert!(bulks(&sent, &BulkAudience::Realm(config().realm)).is_empty());
    assert!(bulks(&sent, &BulkAudience::Sessions(vec![SESSION])).is_empty());
    assert_eq!(rig.world.resource::<StubStats>().artifact_heads_sent, 0);
}

/// A source whose ground under any view is twenty tiles, all held.
struct Twenty;

impl TileSource for Twenty {
    fn digest(&self) -> [u64; 2] {
        DIGEST
    }
    fn revision(&self) -> u64 {
        0
    }
    fn head(&self) -> crate::io::Bytes {
        crate::io::bytes(vec![0xA0])
    }
    fn artifact_parts(&self) -> Vec<crate::io::Bytes> {
        Vec::new()
    }
    fn place_under(&self, _view: &ArtifactView) -> Option<PlaceId> {
        Some(PlaceId(0))
    }
    fn place(&self, id: PlaceId) -> Place {
        place_of(id, 1, 0..20)
    }
    fn tile(&self, face: u8, tx: u32, ty: u32) -> Option<Vec<crate::io::Bytes>> {
        Some(vec![crate::io::bytes(vec![0xC1, face, tx as u8, ty as u8])])
    }
}

/// A source whose ground under any view is six deep-basin tiles: each its rows and two record parts of 400 KiB.
struct Deep;

impl TileSource for Deep {
    fn digest(&self) -> [u64; 2] {
        DIGEST
    }
    fn revision(&self) -> u64 {
        0
    }
    fn head(&self) -> crate::io::Bytes {
        crate::io::bytes(vec![0xA0])
    }
    fn artifact_parts(&self) -> Vec<crate::io::Bytes> {
        Vec::new()
    }
    fn place_under(&self, _view: &ArtifactView) -> Option<PlaceId> {
        Some(PlaceId(0))
    }
    fn place(&self, id: PlaceId) -> Place {
        place_of(id, 3, 0..6)
    }
    fn tile(&self, face: u8, tx: u32, ty: u32) -> Option<Vec<crate::io::Bytes>> {
        let part = |k: u8| {
            crate::io::bytes(
                [vec![0xD0 + k, face, tx as u8, ty as u8], vec![0; 400 << 10]].concat(),
            )
        };
        Some(vec![
            crate::io::bytes(vec![0xC2, face, tx as u8, ty as u8]),
            part(0),
            part(1),
        ])
    }
}

/// ★ A DEEP BASIN'S TILES SHIP BY THE BYTE PACE, MESSAGE BY MESSAGE (ruling B263): each tile's rows then its record's parts,
/// in order across the ticks; a tick sends no further message once its bytes pass [`TILE_BYTES_PER_TICK`] (so no tick
/// passes it by more than one message); every tile once. Example: the dry basin's tile (3, 12, 2), four parts of 512 KiB,
/// goes over two ticks beside its neighbours, never in one burst past the link's retry buffer.
#[test]
fn a_deep_basins_tiles_ship_by_the_byte_pace_with_their_parts_in_order() {
    let mut rig = Rig::with_config(solved());
    rig.grant_realm();
    let realm = config().realm;
    *rig.world.resource_mut::<ArtifactSource>() = ArtifactSource(Some(Box::new(Deep)));
    let audience = BulkAudience::Realm(realm);
    let mut all: Vec<Vec<u8>> = Vec::new();
    let mut ticks = 0usize;
    let mut tick = tiles_of(&rig.tick(vec![view_msg(realm, DIGEST, 1_000.0)]), &audience);
    while !tick.is_empty() {
        let bytes: usize = tick.iter().map(Vec::len).sum();
        let largest = tick.iter().map(Vec::len).max().unwrap_or(0);
        assert!(
            bytes < TILE_BYTES_PER_TICK + largest,
            "a tick of {bytes} bytes"
        );
        all.extend(tick);
        ticks += 1;
        tick = tiles_of(&rig.tick(Vec::new()), &audience);
    }
    assert!(ticks >= 4, "the parts spread over ticks: {ticks}");
    let order: Vec<(u8, u8)> = all.iter().map(|b| (b[0], b[2])).collect();
    let want: Vec<(u8, u8)> = (0..6u8)
        .flat_map(|tx| [(0xC2, tx), (0xD0, tx), (0xD1, tx)])
        .collect();
    assert_eq!(
        order, want,
        "each tile's rows then its parts, every tile once, in order"
    );
}

/// One run of G-SHIP-ROOM on a shard of the kind `kind`: the first two bytes of each message that goes to the gateway,
/// in each of the ticks whose lane has room for so many small messages as `rooms` says.
fn room_run(kind: NodeKind, rooms: &[usize]) -> Vec<Vec<[u8; 2]>> {
    use crate::runtime::{BULK_AHEAD_BYTES, BULK_FRAME_FLOOR_BYTES};
    let realm = config().realm;
    let mut rig = Rig::with_config_and_kind(solved(), kind);
    rig.grant_realm();
    *rig.world.resource_mut::<ArtifactSource>() = ArtifactSource(Some(Box::new(Stated::default())));
    let mut asks = vec![want_msg(realm, DIGEST), view_msg(realm, DIGEST, 1_000.0)];
    let mut run = Vec::new();
    for room in rooms {
        let waits = BULK_AHEAD_BYTES - room * BULK_FRAME_FLOOR_BYTES;
        let _ = rig
            .world
            .resource_mut::<OutboundBox>()
            .2
            .insert(GATEWAY, waits);
        let sent = rig.tick(std::mem::take(&mut asks));
        let messages = bulks(&sent, &BulkAudience::Realm(realm));
        let named = messages.iter().map(|b| [b[0], *b.get(1).unwrap_or(&0)]);
        run.push(named.collect());
    }
    run
}

/// ★ G-SHIP-ROOM (F8-15a, ruling PH83; the step 1 plan's §3.118 item 4; written before its run), on two shard kinds
/// (HR4): a shard sends a gateway no more of its ground than the lane toward it takes, in the order of its ship. It
/// loses nothing and sends nothing twice. The head goes before its parts, and the parts before the tiles.
///
/// Example: the cable between the planet's computer and the gateway's is slow, and tiles of an earlier view fill its
/// lane. The planet's shard keeps what the gateway asked for, and sends it as the lane empties.
///
/// PREDICTED for a lane that always says that it has room (the text before F8-15a, which asked nobody): FAILS at the
/// first tick, where the head, eight parts and four tiles go into a full lane.
#[test]
fn g_ship_room_a_shard_sends_what_the_lane_takes() {
    let rooms = [0, 1, 3, 9, 100, 100];
    let part = |k: u8| [0xB0, k];
    let tile = [0xC0, 2];
    let want: Vec<Vec<[u8; 2]>> = vec![
        Vec::new(),
        vec![[0xA0, 0]],
        (0..3).map(part).collect(),
        (3..11).map(part).chain([tile]).collect(),
        vec![tile; 4],
        Vec::new(),
    ];
    let system = room_run(system_kind(), &rooms);
    assert_eq!(system, want);
    assert_eq!(system, room_run(planet_kind(), &rooms), "G-IDENTICAL");
}

/// ★ TWENTY TILES UNDER ONE VIEW SHIP FOUR A TICK, EACH ONCE: the queue drains over five ticks and
/// every tile goes to the gateway's cache once. Example: a pilot flies low along a coast; the shard
/// queues each new tile under her gateway's view and ships it once.
#[test]
fn twenty_tiles_under_one_view_ship_four_a_tick_each_once() {
    let mut rig = Rig::with_config(solved());
    rig.grant_realm();
    let realm = config().realm;
    *rig.world.resource_mut::<ArtifactSource>() = ArtifactSource(Some(Box::new(Twenty)));
    let audience = BulkAudience::Realm(realm);
    let first = tiles_of(&rig.tick(vec![view_msg(realm, DIGEST, 1_000.0)]), &audience).len();
    let rest: usize = (0..5)
        .map(|_| tiles_of(&rig.tick(vec![]), &audience).len())
        .sum();
    assert_eq!(
        (first, first + rest),
        (4, 20),
        "four a tick, every one of the twenty"
    );
    assert_eq!(
        rig.world.resource::<ArtifactWants>().1[&GATEWAY].sent.len(),
        20
    );
    assert_eq!(rig.world.resource::<StubStats>().artifact_tiles_sent, 20);
}

/// A second gateway, which holds the realm and states no view.
const OTHER: NodeId = NodeId(21);

/// What the shard sent `to` this tick on the realm's audience: the first byte of each message (0xA0 the head, 0xB0 a
/// part, 0xC0 a tile).
fn kinds_to(sent: &[(NodeId, MsgClass, Vec<u8>)], to: NodeId) -> Vec<u8> {
    let sent: Vec<_> = sent
        .iter()
        .filter(|(at, _, _)| *at == to)
        .map(|(_, class, bytes)| (GATEWAY, *class, bytes.clone()))
        .collect();
    bulks(&sent, &BulkAudience::Realm(config().realm))
        .iter()
        .map(|b| b[0])
        .collect()
}

/// The source with this number, over the same artifact.
fn source(revision: u64) -> ArtifactSource {
    ArtifactSource(Some(Box::new(Stated {
        revision,
        ..Stated::default()
    })))
}

/// ★ A LATE RECORD GOES AGAIN, ONCE, TO EACH GATEWAY THAT DRAWS THE REALM: a source built later over the same artifact
/// is answered at the gateway's next view — the head, then the parts, its tiles not again — and a gateway that states
/// no view is sent nothing. Example: a gateway takes the home planet while its climate is still computed; the record
/// lands 40 s later, and the next view its sessions state brings the record.
#[test]
fn a_later_source_goes_again_once_to_each_gateway_that_views() {
    let mut rig = Rig::with_config(solved());
    rig.grant_realm();
    let realm = config().realm;
    *rig.world.resource_mut::<ArtifactSource>() = source(1);
    // Two gateways ask and are answered; the first states a view and gets its tiles.
    let sent = rig.tick(vec![
        want_msg(realm, DIGEST),
        want_msg_from(OTHER, realm, DIGEST),
    ]);
    let head_and_eight = [vec![0xA0], vec![0xB0; 8]].concat();
    assert_eq!(kinds_to(&sent, GATEWAY), head_and_eight);
    assert_eq!(kinds_to(&sent, OTHER), head_and_eight);
    let sent = rig.tick(vec![view_msg(realm, DIGEST, 1_000.0)]);
    assert_eq!(
        kinds_to(&sent, GATEWAY),
        [vec![0xB0; 3], vec![0xC0; 4]].concat()
    );
    assert_eq!(kinds_to(&rig.tick(vec![]), GATEWAY), vec![0xC0]);
    // The later source lands: with no view stated nothing goes.
    *rig.world.resource_mut::<ArtifactSource>() = source(2);
    assert!(kinds_to(&rig.tick(vec![]), GATEWAY).is_empty());
    // The next view brings the head and the parts again, and no tile the gateway holds.
    let sent = rig.tick(vec![view_msg(realm, DIGEST, 1_000.0)]);
    assert_eq!(kinds_to(&sent, GATEWAY), head_and_eight);
    assert!(kinds_to(&sent, OTHER).is_empty());
    let sent = rig.tick(vec![view_msg(realm, DIGEST, 1_000.0)]);
    assert_eq!(kinds_to(&sent, GATEWAY), vec![0xB0; 3]);
    // Answered: the views after it bring nothing more.
    let sent = rig.tick(vec![view_msg(realm, DIGEST, 1_000.0)]);
    assert!(kinds_to(&sent, GATEWAY).is_empty());
    assert_eq!(rig.world.resource::<StubStats>().artifact_heads_sent, 3);
}

/// ★ AN ANSWER BEGUN FROM AN EARLIER SOURCE STARTS OVER, so no gateway's copy mixes two sources' parts. Example: eight
/// of the home planet's parts are out when its climate record lands; the head goes again and every part after it.
#[test]
fn an_answer_in_progress_starts_over_from_a_later_source() {
    let mut rig = Rig::with_config(solved());
    rig.grant_realm();
    let realm = config().realm;
    *rig.world.resource_mut::<ArtifactSource>() = source(1);
    let sent = rig.tick(vec![want_msg(realm, DIGEST)]);
    let head_and_eight = [vec![0xA0], vec![0xB0; 8]].concat();
    assert_eq!(kinds_to(&sent, GATEWAY), head_and_eight);
    *rig.world.resource_mut::<ArtifactSource>() = source(2);
    assert_eq!(kinds_to(&rig.tick(vec![]), GATEWAY), head_and_eight);
    assert_eq!(kinds_to(&rig.tick(vec![]), GATEWAY), vec![0xB0; 3]);
    assert!(kinds_to(&rig.tick(vec![]), GATEWAY).is_empty());
}

/// ★ A GATEWAY THIS PROCESS NEVER ANSWERED IS ANSWERED AT ITS FIRST VIEW: what it holds came from another process.
/// Example: the planet's shard restarts under a gateway that still draws the planet; the gateway asks for no head, and
/// its next view brings it.
#[test]
fn a_gateway_never_answered_by_this_process_is_answered_at_its_first_view() {
    let mut rig = Rig::with_config(solved());
    rig.grant_realm();
    let realm = config().realm;
    *rig.world.resource_mut::<ArtifactSource>() = source(1);
    let sent = rig.tick(vec![view_msg(realm, DIGEST, 1_000.0)]);
    assert_eq!(
        kinds_to(&sent, GATEWAY),
        [vec![0xA0], vec![0xB0; 8], vec![0xC0; 4]].concat()
    );
    assert_eq!(
        kinds_to(&rig.tick(vec![]), GATEWAY),
        [vec![0xB0; 3], vec![0xC0]].concat()
    );
}

/// A source of a whole planet: a view `k` metres up stands over the place `k` of five tiles, from the tile `4 k` on (of
/// the last three digits of `k` alone), so two places side by side share one tile, and places a thousand apart share
/// all five; a view under the ground stands over none. It names the lists that it made.
#[derive(Clone, Default)]
struct Wide(std::sync::Arc<std::sync::Mutex<Vec<u128>>>);

impl TileSource for Wide {
    fn digest(&self) -> [u64; 2] {
        DIGEST
    }
    fn revision(&self) -> u64 {
        0
    }
    fn head(&self) -> crate::io::Bytes {
        crate::io::bytes(vec![0xA0])
    }
    fn artifact_parts(&self) -> Vec<crate::io::Bytes> {
        Vec::new()
    }
    fn place_under(&self, view: &ArtifactView) -> Option<PlaceId> {
        (view.radial_m >= 0.0).then_some(PlaceId(view.radial_m as u128))
    }
    fn place(&self, id: PlaceId) -> Place {
        self.0.lock().expect("the lists").push(id.0);
        let first = 4 * (id.0 % 1_000) as u32;
        place_of(id, 4, first..first + 5)
    }
    fn tile(&self, face: u8, tx: u32, ty: u32) -> Option<Vec<crate::io::Bytes>> {
        let tx = tx.to_le_bytes();
        let tile = vec![0xC4, face, tx[0], tx[1], ty as u8];
        Some(vec![crate::io::bytes(tile)])
    }
}

/// ★ G-BASE-TURN (F8-15d, ruling PH83; the step 1 plan's §3.122; written before its run), on two shard kinds (HR4): THE
/// VIEWS OF ONE GATEWAY GET THEIR TILES IN TURN, each its nearest one first; a tile that two of them read goes once; a
/// place's list is made once, however often its view is stated; and a crowd that lands in one tick has at most sixteen
/// lists made a tick.
///
/// Example: a pilot lands on the home planet's north while a miner logs in on its south, both through one gateway.
///
/// PREDICTED on the text before F8-15d: FAILS at the first tick, where the pilot's first four tiles go and none of the
/// miner's.
#[test]
fn g_base_turn_the_views_of_a_gateway_get_their_tiles_in_turn() {
    let story = |kind: NodeKind| {
        let source = Wide::default();
        let mut rig = Rig::with_config_and_kind(solved(), kind);
        rig.grant_realm();
        *rig.world.resource_mut::<ArtifactSource>() =
            ArtifactSource(Some(Box::new(source.clone())));
        let realm = config().realm;
        let tiles = |rig: &mut Rig, words: Vec<Inbound>| -> Vec<u16> {
            let sent = tiles_of(&rig.tick(words), &BulkAudience::Realm(realm));
            let named = sent.iter().map(|b| u16::from_le_bytes([b[2], b[3]]));
            named.collect()
        };
        let looks = |places: &[i32]| -> Vec<Inbound> {
            let views = places.iter();
            views
                .map(|k| view_msg(realm, DIGEST, f64::from(*k)))
                .collect()
        };
        let lists = || std::mem::take(&mut *source.0.lock().expect("the lists"));
        // Two places side by side and one far away; a view under the ground reads no tile.
        let four = [100, 101, 200, -1];
        let turns: Vec<Vec<u16>> = (0..6).map(|_| tiles(&mut rig, looks(&four))).collect();
        let first = lists();
        // Forty more views over ground that the gateway holds.
        let held: Vec<i32> = (1..=40).map(|k| 1_000 * k + 100).collect();
        let mut words = looks(&held);
        let made: Vec<(usize, usize)> = (0..4)
            .map(|_| {
                let sent = tiles(&mut rig, std::mem::take(&mut words));
                (sent.len(), lists().len())
            })
            .collect();
        // Forty views over ground that nobody saw before.
        let new: Vec<i32> = (0..40).map(|k| 300 + 10 * k).collect();
        let mut words = looks(&new);
        let came: Vec<u16> = (0..60)
            .flat_map(|_| tiles(&mut rig, std::mem::take(&mut words)))
            .collect();
        (turns, first, made, came)
    };
    let (turns, first, made, came) = story(system_kind());
    let want: Vec<Vec<u16>> = vec![
        vec![400, 404, 800, 401],
        vec![405, 801, 402, 406],
        vec![802, 403, 407, 803],
        vec![408, 804],
        Vec::new(),
        Vec::new(),
    ];
    assert_eq!(turns, want, "[G-BASE-TURN] the tiles of each tick");
    assert_eq!(first, [100, 101, 200], "[G-BASE-TURN] the lists");
    let paced = [(0, 16), (0, 16), (0, 8), (0, 0)];
    assert_eq!(made, paced, "[G-BASE-TURN] a crowd over held ground");
    let each: BTreeSet<u16> = came.iter().copied().collect();
    assert_eq!(
        (came.len(), each.len()),
        (200, 200),
        "[G-BASE-TURN] a crowd over new ground"
    );
    let system = (turns, first, made, came);
    assert_eq!(story(planet_kind()), system, "G-IDENTICAL");
}

/// ★ G-SHIP-VIEWS (F8-15d, ruling PH83; the step 1 plan's §3.122; written before its run), on two shard kinds (HR4): A
/// REALM THAT ANSWERS NOBODY NOW KEEPS NO HEAP OF VIEWS. A gateway states forty views at each of sixty ticks, once
/// while the realm's ground is still being solved, and once while the realm does not hold its lease (a pause). After
/// each tick the realm keeps no more views than one tick brought. Then the realm goes on, and the next statement gets
/// its tiles, each one once.
///
/// Example: the home planet's computer loses the word of the orchestrator for a minute, and a thousand players stand on
/// the planet.
///
/// PREDICTED on the text before the cure: FAILS in both cases (the views of the whole time wait).
#[test]
fn g_ship_views_a_realm_that_answers_nobody_keeps_no_heap_of_views() {
    let waits = |kind: NodeKind, has_ground: bool| {
        let mut rig = Rig::with_config_and_kind(solved(), kind);
        let realm = config().realm;
        let audience = BulkAudience::Realm(realm);
        let solved = || ArtifactSource(Some(Box::new(Wide::default())));
        if has_ground {
            *rig.world.resource_mut::<ArtifactSource>() = solved();
        } else {
            rig.grant_realm();
        }
        let looks = || -> Vec<Inbound> {
            let views = 100..140;
            views
                .map(|k| view_msg(realm, DIGEST, f64::from(k)))
                .collect()
        };
        let mut most = 0;
        for _ in 0..60 {
            assert!(bulks(&rig.tick(looks()), &audience).is_empty());
            let wants = &rig.world.resource::<ArtifactWants>().1;
            let waits = wants.get(&GATEWAY).map_or(0, |want| want.views.len());
            most = most.max(waits);
        }
        if has_ground {
            rig.grant_realm();
        } else {
            *rig.world.resource_mut::<ArtifactSource>() = solved();
        }
        let mut words = looks();
        let sent = (0..60).map(|_| rig.tick(std::mem::take(&mut words)));
        let tiles = sent.flat_map(|sent| tiles_of(&sent, &audience));
        let tiles: Vec<Vec<u8>> = tiles.collect();
        let each: BTreeSet<&Vec<u8>> = tiles.iter().collect();
        // (The tick of the grant sent the first ones.)
        let sent = rig.world.resource::<StubStats>().artifact_tiles_sent;
        (most, sent, tiles.len() - each.len())
    };
    for has_ground in [false, true] {
        let system = waits(system_kind(), has_ground);
        assert!(system.0 <= 40, "[G-SHIP-VIEWS] {has_ground}: {system:?}");
        assert_eq!((system.1, system.2), (161, 0), "[G-SHIP-VIEWS] the tiles");
        assert_eq!(waits(planet_kind(), has_ground), system, "G-IDENTICAL");
    }
}

/// ★ G-SHIP-WORLD (F8-15d, ruling PH83; the step 1 plan's §3.122; written before its run), on two shard kinds (HR4):
/// THE WORDS ABOUT ANOTHER GROUND than the one that the realm states bring nothing and leave nothing. A planet's
/// computer comes back with a ground that was solved anew. The gateway still holds the copy of the older ground, and
/// for some beats it says its views of that one: no tile of the new ground goes. Then it speaks for a copy of the new
/// ground, and the tiles come.
///
/// Example: a star system is solved again with a newer law over night, while pilots stand on its home planet. Before
/// the cure the hills of the new ground came to them among the older ones.
///
/// PREDICTED on the text before the cure: FAILS at the first view.
#[test]
fn g_ship_world_the_words_about_an_older_ground_bring_nothing() {
    let story = |kind: NodeKind| {
        let mut rig = Rig::with_config_and_kind(solved(), kind);
        rig.grant_realm();
        *rig.world.resource_mut::<ArtifactSource>() =
            ArtifactSource(Some(Box::new(Stated::default())));
        let realm = config().realm;
        let audience = BulkAudience::Realm(realm);
        let says = |digest: [u64; 2], copy: u64| {
            let (at, kept) = (TickId(1), 126);
            let stated = ArtifactView::nobody(CopyStatement { at, kept, copy });
            let stated = view_msg_dir(realm, digest, stated.dir, stated.radial_m);
            vec![stated, view_msg(realm, digest, 1_000.0)]
        };
        let older = [DIGEST[0], DIGEST[1] + 1];
        for _ in 0..3 {
            let sent = rig.tick(says(older, 1));
            assert!(
                bulks(&sent, &audience).is_empty(),
                "[G-SHIP-WORLD] {kind:?}"
            );
        }
        let wants = rig.world.resource::<ArtifactWants>();
        assert_eq!((wants.1.len(), wants.2.len()), (0, 0), "{kind:?}");
        let stale = rig.world.resource::<StubStats>().artifact_wants_stale;
        assert_eq!(stale, 6, "{kind:?}");
        tiles_of(&rig.tick(says(DIGEST, 2)), &audience)
    };
    let system = story(system_kind());
    let tiles: Vec<u8> = system.iter().map(|b| b[2]).collect();
    assert_eq!(tiles, [0, 1, 2, 3]);
    assert_eq!(story(planet_kind()), system, "G-IDENTICAL");
}

/// ★ G-SHIP-GOES-ON (F8-15d, ruling PH83; the step 1 plan's §3.122; a review's point; written before its run), on two
/// shard kinds (HR4): A GATEWAY THAT ASKS AGAIN WHILE ITS ANSWER GOES OUT CHANGES NOTHING. Each part goes once, in
/// order, however often the gateway asks. A word after the last part brings the whole stream again: the gateway's copy
/// is a new one then.
///
/// Example: the home planet's computer starts, and its first ticks take a second each. The gateway hears nothing for a
/// beat, and asks again before each of those ticks.
///
/// PREDICTED on the text before the cure: FAILS at the second tick, where the head and the first eight parts go again.
#[test]
fn g_ship_goes_on_a_word_in_the_middle_of_an_answer_changes_nothing() {
    let story = |kind: NodeKind| {
        let mut rig = Rig::with_config_and_kind(solved(), kind);
        rig.grant_realm();
        *rig.world.resource_mut::<ArtifactSource>() = source(1);
        let realm = config().realm;
        let mut asks = || {
            let sent = rig.tick(vec![want_msg(realm, DIGEST)]);
            bulks(&sent, &BulkAudience::Realm(realm))
        };
        [asks(), asks(), asks()]
    };
    let parts =
        |places: std::ops::Range<u8>| -> Vec<Vec<u8>> { places.map(|k| vec![0xB0, k]).collect() };
    let first = [vec![vec![0xA0]], parts(0..8)].concat();
    let want = [first.clone(), parts(8..11), first];
    let system = story(system_kind());
    assert_eq!(system, want, "[G-SHIP-GOES-ON]");
    assert_eq!(story(planet_kind()), system, "G-IDENTICAL");
}

/// ★ G-SHIP-ENDED (F8-15d, ruling PH83; the step 1 plan's §3.122; written before its run), on two shard kinds (HR4): A
/// GATEWAY THAT ENDED FOR GOOD LEAVES NOTHING IN THE SHIP: its want, its tiles' record and the number of the source
/// that it was answered from go. The other gateway's stay.
///
/// Example: a cluster starts a second gateway for an evening and stops it at night. The home planet's shard forgets it.
///
/// PREDICTED on the text before the cure: FAILS (the ended gateway's tiles and its number stay for the life of the
/// shard).
#[test]
fn g_ship_ended_an_ended_gateway_leaves_nothing() {
    let story = |kind: NodeKind| {
        let mut rig = Rig::with_config_and_kind(solved(), kind);
        rig.grant_realm();
        *rig.world.resource_mut::<ArtifactSource>() = source(1);
        let realm = config().realm;
        let view = Some(ArtifactView {
            dir: [0.0, 0.0, 1.0],
            radial_m: 1_000.0,
        });
        let looks = |gateway: NodeId| {
            let digest = DIGEST;
            let want = GatewayToShard::ArtifactWant {
                realm,
                digest,
                view,
            };
            wire_msg(gateway, MsgClass::Control, &want)
        };
        let _ = rig.tick(vec![looks(GATEWAY), looks(OTHER)]);
        let known = |rig: &Rig| -> Vec<Vec<NodeId>> {
            let ArtifactWants(heads, tiles, _, answered) = rig.world.resource::<ArtifactWants>();
            vec![
                heads.keys().copied().collect(),
                tiles.keys().copied().collect(),
                answered.keys().copied().collect(),
            ]
        };
        let before = known(&rig);
        rig.world
            .resource_mut::<crate::runtime::EndedPeers>()
            .0
            .push(OTHER);
        let _ = rig.tick(vec![]);
        (before, known(&rig))
    };
    let mut both = vec![GATEWAY, OTHER];
    both.sort();
    let system = story(system_kind());
    assert_eq!(system.0, vec![both; 3]);
    let left = vec![Vec::new(), vec![GATEWAY], vec![GATEWAY]];
    assert_eq!(system.1, left, "[G-SHIP-ENDED]");
    assert_eq!(story(planet_kind()), system, "G-IDENTICAL");
}
