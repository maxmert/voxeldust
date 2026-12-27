//! ★ THE ARTIFACT SHIP — the shard's side (the landform arc, slice 8c stage C4c and the far-view
//! ship; the owner's ruling of 2026-09-19: the solve runs once on the server and its artifact is
//! shipped to every client; SL3: a realm draws itself, whoever looks).
//!
//! The sim never names the generator: what it ships are BYTES a provider hands it — the
//! [`TileSource`] the composition root injects once the artifact is here (the shape of
//! `RealmStore`). Two ships run every tick:
//!
//! 1. **THE WANTS** — a gateway that composes a picture with this realm in it, at any rung, for any
//!    session (in orbit, on the ground, passing by) has read this realm's artifact digest off the
//!    realm's own look bag and asked for the artifact (`GatewayToShard::ArtifactWant`). The shard
//!    answers with the HEAD and the PYRAMID's parts, paced, as `BulkFor { audience: Realm }`: the
//!    gateway caches them once per realm and serves every session that draws the realm. A want at
//!    a digest this realm does not hold is dropped and counted.
//! 2. **THE TILES** — ONE PATH for every viewer (ruling B88, the owner: *"one way only — through gateway"*): each
//!    gateway states once a beat the VIEW every session behind it has of this realm (`GatewayToShard::ArtifactWant {
//!    view }`: a direction and a distance from the realm's centre) — the realm's own occupants among them, whose eye
//!    the gateway reads off the snapshot this realm sends their clients, a pilot aboard a hull over it, anyone who
//!    draws it. ★ BY PLACES SINCE F8-15d (ruling PH83; the step 1 plan's §3.122): the source names the PLACE under a
//!    view, and a place's list is made and walked once for each gateway, however many views stand over it and however
//!    often they say so. Its tiles go to the gateway's cache for this realm, a bounded number a tick, the places in
//!    turn, each tile once per gateway; the gateway serves every session the ones its own view reaches. No tile goes to
//!    a session directly.
//!
//! Each goes out on the reliable Bulk lane to the asking gateway, which caches the bytes without decoding a tile. ★
//! F8-15a (ruling PH83; the step 1 plan's §3.118 item 3 (n)): never more of them than that lane takes
//! ([`OutboundBox::bulk_room`]); what has no room waits here, in its order, and nothing is lost. Nothing crosses UPWARD
//! and no pose leaves this realm (SL2, SL7).
//!
//! ★ A LATE RECORD IS ANSWERED AGAIN (2026-12-22): the climate record and the far shares may land after a gateway took
//! the artifact, under the same digest, and a gateway whose copy is whole asks no more. So each source states its
//! number ([`TileSource::revision`]), and a gateway that draws the realm and was answered from an earlier source is
//! answered again.
//!
//! ★ AN ANSWER THAT IS UNDER WAY GOES ON (F8-15d): a gateway that asks again while its answer goes out changes nothing.
//!
//! **Example.** A pilot in a hull in orbit sees the home planet. Her gateway reads the planet's
//! artifact digest off the planet's look bag (relayed through the star system's window), asks the
//! planet's shard once, receives the head and the six pyramid levels over a few ticks, and serves
//! her the globe from orbit; when she lands and walks out, her view of the planet is her avatar's
//! own position, and the tiles around her follow it four a tick into the gateway's cache.

use std::collections::{BTreeMap, BTreeSet};

use bevy_ecs::prelude::*;
use vd_core::ground_place::{GroundTile, Place, PlaceId};
use vd_core::{Fence, NodeId};
use vd_wire::session_flow::{ArtifactView, BulkAudience, CopyStatement, ShardToGateway};

use super::{RealmAuthority, StubConfig, StubStats};
use crate::io::Bytes;
use crate::runtime::{EndedPeers, OutboundBox};

/// ★ THE PACE: how many tiles one tick ships to one gateway — four of 40 KB is 160 KB a tick, 3.2
/// MB a second at twenty ticks, which a reliable link carries without starving the lane the login
/// shares (the sky's own lesson, 2026-08-29). A stated pace, never a cap: every tile arrives.
pub const TILES_PER_TICK: usize = 4;
/// ★ THE BYTE PACE beside it (ruling B263): past this many bytes a tick ships no further message to a gateway (its first
/// always goes). A deep basin's tile carries its rock record in parts of up to 512 KiB — 3.2 MB at the most measured — so
/// its parts spread over ticks; all in one went past the transport's 4 MB retry buffer.
pub const TILE_BYTES_PER_TICK: usize = 1 << 20;
/// How many pyramid parts one tick ships to one asking gateway.
pub const PYRAMID_PARTS_PER_TICK: usize = 8;
/// ★ How many places one tick looks at for one gateway (F8-15d): a new place's list takes some tenths of a millisecond
/// to make, so a crowd that lands all over the planet in one tick has its lists made over some ticks.
const PLACES_PER_TICK: usize = 16;
/// How many places that went whole a gateway's record names; past them it starts over, and a place that is stated again
/// is only walked again.
const WALKED_KEPT: usize = 4_096;

/// The provider of the artifact's bytes, injected by the composition root; the sim reads bytes.
pub trait TileSource: Send + Sync {
    /// The artifact's digest — what the realm states under `TAG_ARTIFACT`, what a want names.
    fn digest(&self) -> [u64; 2];
    /// ★ THE SOURCE'S NUMBER: another for every source a provider builds, so a gateway answered from an earlier one —
    /// before this realm's climate record or its far shares landed — is known and answered again.
    fn revision(&self) -> u64;
    /// The head, encoded as the wire's `BulkMsg::ArtifactHead`.
    fn head(&self) -> Bytes;
    /// ★ THE REALM'S PARTS in order, ONE LIST the sim pages through (2026-09-22, the coast mask):
    /// the pyramid's parts first, each encoded as `BulkMsg::ArtifactPyramid`, then the coast
    /// mask's, each encoded as `BulkMsg::ArtifactCoast`. The sim never names a shape: it ships
    /// the list, paced, and the head says how many of each to expect.
    fn artifact_parts(&self) -> Vec<Bytes>;
    /// ★ THE PLACE UNDER A VIEW (in the realm's own frame; F8-15d): its tiles are the ones that the view reaches, as
    /// far as the source's own reach rule says the fine rungs read — the eye's height read over the ground the source's
    /// artifact states under it, the client's own ground (2026-10-01; over the radius, a pilot over a deep floor waited
    /// on tiles never sent). One rule for every viewer (ruling B88). `None` for a view with no direction.
    fn place_under(&self, view: &ArtifactView) -> Option<PlaceId>;
    /// A place's list, by a name that [`Self::place_under`] gave: the tiles of the level nought, the nearest first.
    fn place(&self, id: PlaceId) -> Place;
    /// ★ ONE TILE'S MESSAGES in order: its rows as `BulkMsg::ArtifactTile`, then its rock record's parts as
    /// `BulkMsg::ArtifactRecordPart` where the world holds one (ruling B263); `None` past the lattice.
    fn tile(&self, face: u8, tx: u32, ty: u32) -> Option<Vec<Bytes>>;
}

/// The injected source: `None` until the artifact is here (the shard solving it, a body with no
/// solid surface, a test rig).
#[derive(Resource, Default)]
pub struct ArtifactSource(pub Option<Box<dyn TileSource>>);

impl std::fmt::Debug for ArtifactSource {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ArtifactSource")
            .field("present", &self.0.is_some())
            .finish()
    }
}

/// ★ A GATEWAY'S WANT for this realm's artifact at a digest, and how far the answer has gone:
/// the head goes first, then the parts in order, paced.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Want {
    pub digest: [u64; 2],
    /// Whether the head went out.
    pub head_sent: bool,
    /// How many pyramid parts went out.
    pub parts_sent: usize,
}

/// ★ A GATEWAY'S TILE WANTS (the one tile path, 2026-09-20; by places since F8-15d): the views its sessions stated
/// since the last tick, the places under them that did not go out whole, and the tiles this gateway holds already (it
/// caches them per realm). The record is of one copy of the gateway's: where the gateway speaks for another one, it
/// starts over ([`TileWant::speaks_for`]).
#[derive(Debug, Default, PartialEq)]
pub struct TileWant {
    /// Which copy of the ground the gateway speaks for ([`CopyStatement::copy`]).
    copy: u64,
    pub views: Vec<ArtifactView>,
    walks: BTreeMap<PlaceId, Walk>,
    /// The place that a tile was taken from last: the next one goes after it.
    turn: Option<PlaceId>,
    /// The places that went out whole.
    walked: BTreeSet<PlaceId>,
    pub sent: BTreeSet<GroundTile>,
    /// ★ The messages of the tile being sent that have not gone yet (ruling B263): its rock record's parts, paced by bytes.
    pub partial: std::collections::VecDeque<Bytes>,
}

/// One place's walk: its tiles, once they were asked for, and how many of them were looked at.
#[derive(Debug, Default, PartialEq)]
struct Walk {
    tiles: Option<Vec<GroundTile>>,
    looked: usize,
}

impl TileWant {
    /// ★ THE GATEWAY SAYS WHICH COPY IT SPEAKS FOR. Another one than before has no tile yet, so all of them go again.
    /// The views stay: each copy keeps every tile of the artifact's own, whoever reads it.
    ///
    /// **Example.** The last pilot over the home planet logs out, and the gateway lets its copy of the ground go. A
    /// minute later another pilot logs in there. The gateway speaks for a new copy, and the pilot's tiles go to it.
    fn speaks_for(&mut self, copy: u64) {
        if self.copy != copy {
            *self = TileWant {
                copy,
                views: std::mem::take(&mut self.views),
                ..TileWant::default()
            };
        }
    }

    /// The places under the views that were stated: one walk for each new one.
    fn stand(&mut self, source: &dyn TileSource) {
        if self.walked.len() > WALKED_KEPT {
            self.walked.clear();
        }
        let views = std::mem::take(&mut self.views);
        for id in views.iter().filter_map(|view| source.place_under(view)) {
            if !self.walked.contains(&id) {
                self.walks.entry(id).or_default();
            }
        }
    }

    /// ★ THE NEXT TILE that the gateway lacks: the places in turn, each one its nearest. `None` where none lacks, or
    /// where the tick looked at as many places as it may (`looks`).
    ///
    /// **Example.** A pilot lands on the home planet's north while a miner logs in on its south, both through one
    /// gateway. Each of them gets every other tile, and the miner does not wait for the pilot's whole ring.
    fn next(&mut self, source: &dyn TileSource, looks: &mut usize) -> Option<GroundTile> {
        while *looks > 0 {
            *looks -= 1;
            let after = self.turn.map_or(PlaceId(0), |last| PlaceId(last.0 + 1));
            let later = self.walks.range(after..).next();
            let id = *later.or_else(|| self.walks.first_key_value())?.0;
            self.turn = Some(id);
            let walk = self.walks.entry(id).or_default();
            let tiles = walk.tiles.get_or_insert_with(|| source.place(id).tiles);
            let ahead = &tiles[walk.looked..];
            let passed = ahead.iter().take_while(|tile| self.sent.contains(*tile));
            let passed = passed.count();
            walk.looked += passed;
            if let Some(tile) = ahead.get(passed).copied() {
                walk.looked += 1;
                self.sent.insert(tile);
                return Some(tile);
            }
            self.walks.remove(&id);
            self.walked.insert(id);
        }
        None
    }
}

/// The wants by asking gateway — ONE head want per gateway (a newer want replaces an older,
/// unfinished one), one tile record per gateway, ★ one FINE record per gateway (ruling B87: the
/// views its sessions stated in their last beat, the fine tiles they read, what went to its cache),
/// and ★ the source each gateway was last answered from ([`TileSource::revision`]).
#[derive(Resource, Debug, Default)]
pub struct ArtifactWants(
    pub BTreeMap<NodeId, Want>,
    pub BTreeMap<NodeId, TileWant>,
    pub BTreeMap<NodeId, super::fine_ship::FineGateway>,
    pub BTreeMap<NodeId, u64>,
);

impl ArtifactWants {
    /// ★ A GATEWAY THAT ENDED for good leaves nothing here (F8-15d; the fine ship lets its own record grow old).
    fn forget(&mut self, ended: &[NodeId]) {
        let ArtifactWants(heads, tiles, _, answered) = self;
        for gateway in ended {
            heads.remove(gateway);
            tiles.remove(gateway);
            answered.remove(gateway);
        }
    }
}

impl Want {
    /// An answer not begun, at `digest`.
    fn at(digest: [u64; 2]) -> Want {
        Want {
            digest,
            head_sent: false,
            parts_sent: 0,
        }
    }
}

/// ★ THE GATEWAYS OWED AN ANSWER AGAIN: one that stated a view since the last tick and was not answered from this
/// source gets a want of its own, and an answer begun from an earlier source starts over from the head. A gateway this
/// shard has not answered at all (the shard restarted under a gateway that holds the artifact) counts so too: what it
/// holds came from another process.
///
/// **Example.** The gateway takes the home planet while its climate is still computed; the record lands 40 s later, and
/// the next view the gateway states brings it the head and the parts again, the record's 44 among them.
fn answer_again(
    source: &dyn TileSource,
    heads: &mut BTreeMap<NodeId, Want>,
    tiles: &BTreeMap<NodeId, TileWant>,
    answered: &BTreeMap<NodeId, u64>,
) {
    let revision = source.revision();
    for (gateway, want) in tiles {
        if !want.views.is_empty() & (answered.get(gateway) != Some(&revision)) {
            heads
                .entry(*gateway)
                .or_insert_with(|| Want::at(source.digest()));
        }
    }
    for (gateway, want) in heads {
        if want.head_sent & (answered.get(gateway) != Some(&revision)) {
            *want = Want::at(want.digest);
        }
    }
}

/// ★ THE WANT ARRIVES (`GatewayToShard::ArtifactWant`): recorded for this realm, refused for any
/// other (the gateway asked the wrong shard — counted, never guessed at).
pub(crate) fn on_artifact_want(
    from: NodeId,
    realm: vd_core::pose::RealmId,
    digest: [u64; 2],
    view: Option<ArtifactView>,
    config: &StubConfig,
    wants: &mut ArtifactWants,
    stats: &mut StubStats,
) {
    if realm != config.realm {
        stats.artifact_wants_foreign += 1;
        return;
    }
    // A viewer's want: the tiles its view reaches, answered by the emitter when the source is here —
    // and ★ the fine tiles it reads (ruling B87). ★ F8-15d: nobody's view is the gateway's statement of its own copy.
    if let Some(view) = view {
        // ★ WORDS ABOUT ANOTHER GROUND than the one that this realm states (F8-15d): the gateway still holds the copy
        // of an older world. It asks for this one's head as soon as it reads this realm's look.
        if config.artifact != Some(digest) {
            stats.artifact_wants_stale += 1;
            return;
        }
        let tiles = wants.1.entry(from).or_default();
        match view.statement() {
            Some(CopyStatement { copy, .. }) => tiles.speaks_for(copy),
            None => tiles.views.push(view),
        }
        wants.2.entry(from).or_default().state(view);
        stats.artifact_wants_received += 1;
        return;
    }
    // ★ A HEAD WANT ASKS FOR THE STREAM, and nothing else (F8-15d): the gateway's copy can hold a thousand tiles by
    // then, and which copy it speaks for it says itself, in its statement.
    //
    // ★ WHERE THE STREAM GOES OUT ALREADY, IT GOES ON. The gateway asks again when nothing came for a beat. Before,
    // each of those words began the stream anew, so a planet's computer whose ticks took longer than a beat never came
    // to its end. A gateway that lost the first part asks again after the last one, and gets the whole stream then.
    //
    // **Example.** The home planet's computer starts and reads its store, and some of its ticks take a second. Its 181
    // parts go out in 23 of those ticks. The gateway asks some twenty times meanwhile, and the ground is whole at the
    // 23rd tick.
    let want = wants.0.entry(from).or_insert_with(|| Want::at(digest));
    if want.digest != digest {
        *want = Want::at(digest);
    }
    stats.artifact_wants_received += 1;
}

/// ★ THE EMITTER, once a tick after the interest frames: the wants, then the viewers' tiles.
pub(crate) fn emit_artifact(
    config: Res<StubConfig>,
    authority: Res<RealmAuthority>,
    source: Res<ArtifactSource>,
    ended: Res<EndedPeers>,
    mut wants: ResMut<ArtifactWants>,
    mut stats: ResMut<StubStats>,
    mut outbox: ResMut<OutboundBox>,
) {
    wants.forget(&ended.0);
    let Some(source) = source.0.as_deref() else {
        // ★ NOTHING TO ANSWER WITH YET (a planet whose first solve runs): what the gateways state now they state again
        // at their next beat, so no heap of views grows here.
        wants.1.clear();
        return;
    };
    let ArtifactWants(heads, tiles, _, answered) = &mut *wants;
    // (Read before the views become places: a view says that somebody draws this realm.)
    answer_again(source, heads, tiles, answered);
    // The views become places also where no answer may go: a realm that waits for its lease answers nobody.
    for want in tiles.values_mut() {
        want.stand(source);
    }
    let Some(realm_fence) = authority.0 else {
        return;
    };
    // ★ THE WANTS: a want at another digest is stale (the gateway read an older statement, or
    // this realm re-solved) and is dropped; a matching one is answered head first, then parts,
    // paced, and forgotten when whole.
    //
    // THE PARTS ARE ASKED ONLY WHEN A WANT NEEDS THEM (measured on the second flight,
    // 2026-09-20): asking the source for every part on every tick cost the home planet's shard
    // 96 ms a tick — five times its budget — from the tick its artifact landed, with no want at
    // all; the source's parts are the wire's own bytes, and the bins source now holds them once.
    let digest = source.digest();
    let mut parts: Option<Vec<Bytes>> = None;
    let mut done: Vec<NodeId> = Vec::new();
    for (gateway, want) in heads.iter_mut() {
        if want.digest != digest {
            stats.artifact_wants_stale += 1;
            done.push(*gateway);
            continue;
        }
        let parts = parts.get_or_insert_with(|| source.artifact_parts());
        // ★ F8-15a: the head and each part ask the lane first; a want with no room goes on at a later tick.
        if !want.head_sent & (outbox.bulk_room(*gateway) > 0) {
            push_bulk(
                &mut outbox,
                *gateway,
                realm_fence,
                BulkAudience::Realm(config.realm),
                source.head(),
            );
            want.head_sent = true;
            answered.insert(*gateway, source.revision());
            stats.artifact_heads_sent += 1;
        }
        let mut next = want.parts_sent.min(parts.len());
        let last = (next + PYRAMID_PARTS_PER_TICK).min(parts.len());
        while want.head_sent & (next < last) & (outbox.bulk_room(*gateway) > 0) {
            push_bulk(
                &mut outbox,
                *gateway,
                realm_fence,
                BulkAudience::Realm(config.realm),
                parts[next].clone(),
            );
            stats.artifact_pyramid_parts_sent += 1;
            next += 1;
        }
        want.parts_sent = next;
        if want.head_sent & (next == parts.len()) {
            done.push(*gateway);
        }
    }
    for gateway in done {
        heads.remove(&gateway);
    }
    // ★ THE VIEWERS' TILES (the one tile path): every view a gateway stated reaches the tiles of the place under it;
    // the ones not yet sent to that gateway go out four a tick on the realm audience, the places in turn, each tile
    // once per gateway.
    let mut stale_views: Vec<NodeId> = Vec::new();
    for (gateway, want) in tiles.iter_mut() {
        // ★ MESSAGE BY MESSAGE within the byte pace: a tile's rows and parts go in order, a deep basin's over several ticks.
        // ★ F8-15a: and within what the lane toward the gateway takes.
        let (mut begun, mut sent_bytes, mut looks) = (0usize, 0usize, PLACES_PER_TICK);
        while (sent_bytes < TILE_BYTES_PER_TICK) & (outbox.bulk_room(*gateway) > 0) {
            if want.partial.is_empty() {
                if begun == TILES_PER_TICK {
                    break;
                }
                let Some(tile) = want.next(source, &mut looks) else {
                    break;
                };
                let Some(messages) = source.tile(tile.1, tile.2, tile.3) else {
                    want.sent.remove(&tile);
                    continue;
                };
                want.partial.extend(messages);
                stats.artifact_tiles_sent += 1;
                begun += 1;
            }
            let Some(bytes) = want.partial.pop_front() else {
                continue;
            };
            sent_bytes += bytes.len();
            push_bulk(
                &mut outbox,
                *gateway,
                realm_fence,
                BulkAudience::Realm(config.realm),
                bytes,
            );
        }
        if want.walks.is_empty() & want.sent.is_empty() & want.partial.is_empty() {
            stale_views.push(*gateway);
        }
    }
    for gateway in stale_views {
        tiles.remove(&gateway);
    }
}

/// One `BulkFor` to a gateway, on the reliable Bulk lane, ephemeral: a gateway that restarts
/// asks afresh.
pub(crate) fn push_bulk(
    outbox: &mut OutboundBox,
    gateway: NodeId,
    realm_fence: Fence,
    audience: BulkAudience,
    bytes: Bytes,
) {
    let msg = ShardToGateway::BulkFor {
        realm_fence,
        audience,
        bytes: bytes.to_vec(),
    };
    let encoded = postcard::to_allocvec(&msg).expect("closed wire enums serialize infallibly");
    outbox.push_bulk(gateway, crate::io::bytes(encoded));
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::io::{Durability, MsgClass};
    use vd_core::SessionId;

    /// The push: one bulk on the Bulk lane to the gateway named, ephemeral, with the audience
    /// and the bytes given. ★ F8-15a moved it from the lane of the game's words.
    #[test]
    fn a_bulk_goes_to_the_gateway_on_the_bulk_lane() {
        let mut outbox = OutboundBox::default();
        push_bulk(
            &mut outbox,
            NodeId(2),
            Fence(3),
            BulkAudience::Realm(vd_core::pose::RealmId::Planet(7)),
            crate::io::bytes(vec![0xA0]),
        );
        push_bulk(
            &mut outbox,
            NodeId(2),
            Fence(3),
            BulkAudience::Sessions(vec![SessionId(7)]),
            crate::io::bytes(vec![0xC0]),
        );
        let (to, class, bytes, durability) = &outbox.0[0];
        assert_eq!(
            (*to, *class, *durability),
            (NodeId(2), MsgClass::Bulk, Durability::Ephemeral)
        );
        assert_eq!(
            postcard::from_bytes::<ShardToGateway>(bytes).expect("decodes"),
            ShardToGateway::BulkFor {
                realm_fence: Fence(3),
                audience: BulkAudience::Realm(vd_core::pose::RealmId::Planet(7)),
                bytes: vec![0xA0],
            }
        );
        assert_eq!(outbox.0.len(), 2);
        assert_eq!(
            format!("{:?}", ArtifactSource(None)),
            "ArtifactSource { present: false }"
        );
    }
}
