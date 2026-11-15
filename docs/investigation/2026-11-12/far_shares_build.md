# The far shares, built (ruling B247 item 3; B178 Q5's data, SL6 yes)

Status: BUILT on the game's path (shard → gateway's realm cache → client), default on; `VD_FAR_SHARES=0` is a client run
control for the pictures' "before" (never the product's). Renders in `~/Downloads/voxeldust_far_shares_2026-11-12/` (outside
the repo). The diagnosis this cures is `stripes_and_far_divisions.md` §1–§2.2 (D2).

Marks: [M] measured here; [C] read in this repository's code; [A] an estimate.

---

## 1. What changed for the player

Before: the client holds the 8 km node rows only in a square of row tiles round its eye (B28's tile reach). A far texel read
the four nodes at its corners (`substance::texel_nodes`; at rung 17 four of ~3 800 nodes under it) and, outside the square,
none — today's paint (`substance::TODAY`, the moderate soil and the weathered rock face). From orbit, 1 000 km and 300 km the
plants, the soils and the provinces stopped at the square's straight edge, which moved with the eye.

After: the planet's shard folds every node's ground once per world version and ships the fold; every far texel (one spanning
3 or more nodes, or any texel whose nodes the client does not hold) draws THE AREA MEAN OF THE NODES UNDER IT at the level its
span reads, inside the old square or outside it alike. No texel falls back to today's paint on a body whose fold has landed;
the square is gone; each rung shows the same ground, only coarser (B227), a coarser level being the exact sum of the finer.

## 2. The design

### 2.1 One function, the generator's (SL10)

`crates/terrain/src/far_shares.rs` (vd-terrain, the one generator):

- **A node's words** (`node_shares`): the generator's own laws on the rows — `substance::node` (rock, the weathered face, the
  soils by weathering, salt, regolith, ice) and `CoverClimate::cover` (the plants, S7) at the node's direction under the fence
  (`node_dir`, the bits a client's draw reads) — the very functions a client runs on the rows it holds. The life rule is the
  client's named interim (air and a sea, `living_climate`; the life word B178 Q1 owed).
- **The fold** (`FarShares::make`): integer sums per cell (land nodes; the bare-rock share, each of the 12 non-rock kinds, each
  of the 7 life forms' plant shares in `SHARE_ONE`; each of the 5 provinces' node counts), level 2 (cells of 4 × 4 nodes) from
  the nodes and every coarser level the exact sum of the four under it, up to a face of one cell (levels 2–11 on the home
  planet's edge 1 216). A cell's bytes are its land nodes' means in 255ths (its land share of its nodes; nothing more where that
  rounds to nought). Integer sums, so the same bytes on any number of threads (tested on 1 and 7).
- **Why provinces, not rock kinds**: the drawing names a province's rocks itself (today `vd_terrain::substance::bare_rock`,
  which B247 item 1 made the default: a basement's one massive rock, a layered province's stack); the fold carries each
  province's share, and the client composes the rock from the same per-province node draw a near node uses — so a far texel's
  rock is the near texels' mean whatever the drawing's rule.
- **The record** (`FarShares::to_bytes`): a head (magic, `FAR_SHARES_VERSION`, the artifact's digest, the input word, the
  edge, the first level, the level count, the planes), then each level's faces' 26 planes, each a length and its code: the land
  plane by the tiles' adaptive Rice coder (`fine::coder::encode`), every other plane over its land cells alone
  (`fine::coder::encode_masked`, new: a sample outside the mask costs no bit and stands at its own prediction on both hosts), a
  plane with no land value as nothing.
- **The input word** (`input_word`): the version, the artifact's digest, the climate record's bytes, the body's words and a
  SAMPLE OF THE LAWS' OWN ANSWERS (4 096 nodes, a few milliseconds) — so a stored fold whose laws moved under the same digest
  is folded again even where nobody bumped the version (the trap the climate record fell in, B162).

### 2.2 The shard (B141's style: stored, recomputed only when its inputs change)

- `crates/bins/src/artifact_worker.rs`: `far_of` folds on the solve's cores; a full solve and a wind job fold after the climate
  they read; `start_far` folds alone (the world and its climate held). Threads below the tick and the window (B91).
- `crates/bins/src/artifact_boot.rs`: at boot the record is read under `far_shares_key(digest)` when its head names this
  version, digest and input word; else folded (with the wind when the wind is owed, alone otherwise); written to the realm
  store when it lands. `SolveReason::FarShares`.
- `crates/bins/src/body_start.rs`: when the fold is the one thing owed the artifact ship waits for it (a few seconds), so every
  gateway's first head counts its parts (a head served before them would be held by the gateway until it forgets the realm).
- `crates/sim/src/stub/built_store.rs`: `FAR_SHARES` (family tag 18) and `far_shares_key`.

### 2.3 The crossing: an EXISTING arm, the coast stream (no new arm, no wire change, no new data class beyond B178 Q5's)

The record rides `BulkMsg::ArtifactCoast` AFTER the mask, on parts of its own (`crates/bins/src/artifact_source.rs`): the coast
stream is the far view's ground words — each node's side, then the fold of every node's ground — and the head's `coast_parts`
covers both. Why this arm:

- it is the one realm-audience record every body with ground ships (the head announces it; the climate record's
  `ArtifactWind` ships only where `sea_wind::blows` — air, a day, a sea —, and `ArtifactLakes` only where the fine level
  applies, a sea): an airless moon's far view needs the shares too (its regolith and provinces), and B178 Q14 rules one
  machinery for every body;
- the gateway caches and serves it unchanged (it reads no coast part's bytes; `GatewayArtifact::whole` counts the head's
  parts), through the realm cache by the one path (B88); no shard ships to a session;
- the client's far pieces already wait for the coast (`ArtifactCache::masked_level`), so no far piece is ever built before its
  shares are here.

The client (`crates/client/src/artifact_book.rs` `accept_coast`) splits the stream at the mask's own length
(`artifact::coast_bytes`), keeps the mask as before, and decodes the record into `ArtifactCache::far_shares`; a record it does
not read (another version or digest) is set aside and counted, never refusing the mask. The player's disk cache
(`crates/bins/src/disk_cache.rs`) keeps the mask's parts and never the far record's (it is folded again under the same digest
when a law moves, as the climate record is, B162).

THE PRICE OF THE ARM: an older client refuses a coast stream longer than its mask (its length check), as an older client
refuses a newer climate record — the record-version practice the project already follows; a gateway is unaffected.

### 2.4 The client's drawing

`crates/client/src/far_fold.rs` (the bench preview's module, rewritten; the bench file switch `VD_BENCH_FAR_FOLD` RETIRED):
a texel of the piece `(face, rung, x, y)` spans `MATERIAL_STEP · 2^rung / cells_per_node` nodes (3.9 at rung 13); from 3
nodes, or wherever none of its four nodes is held, it reads the level `round(log2 span)` within the fold's levels (rung r reads
level r − 11 on an 8 km node), its four cells about its centre bilinear and — new against the preview — THROUGH THE CUBE'S
SEAMS (`FarShares::cell_at`: a cell off the face is the cell of the node at its centre across the seam, the lattice's own
walk), so a texel by a face's edge does not stop at it. Each cell is handed to the drawing's one composition
(`substance::texel_words_plants`) as weighted node draws — one a province (and a life form where plants grow) — whose sums are
the cell's own means. `crates/client/src/substance.rs` `material_map_at` reads `far_fold::of(cache)` in place of the bench file
(one line).

## 3. Costs [M]

Measured with `crates/bins/examples/far_fold.rs` (the shard's own fold) on a copy-on-write clone of slot 8's home store, the
machine shared with another agent's cluster (contended):

| | |
|---|---|
| Fold of 8 871 936 nodes, 6 threads | 1.89 s wall (the process 6.0 s with the store's read) |
| Peak memory of the process (the artifact included) | 0.94 GB |
| Record coded / raw | 2.170 MB / 19.23 MB (67 parts of 32 KiB after the mask's 68) |
| Coding / decoding | 0.07 s / 0.06 s |
| Client memory, the decoded fold | 19.2 MB per realm |

By level (cells of `2ᵏ × 2ᵏ` nodes):

| level | cells a face | cells with land | raw MB | coded MB | bytes a land cell |
|---|---|---|---|---|---|
| 2 | 304² | 138 820 | 14.42 | 1.537 | 11.1 |
| 3 | 152² | 37 062 | 3.60 | 0.440 | 11.9 |
| 4 | 76² | 10 074 | 0.90 | 0.129 | 12.8 |
| 5 | 38² | 2 800 | 0.23 | 0.040 | 14.1 |
| 6 | 19² | 841 | 0.06 | 0.013 | 15.8 |
| 7–11 | 10² … 1² | 454 | 0.02 | 0.010 | — |

THE LEVELS SHIPPED: all of them. The B246 note "an orbit view (rungs 15–18) reads levels 4–7, ~1.5 MB" was wrong: the pinned
orbit's stamp draws the disc at rungs 13–15 (218 / 206 / 20 pieces), which read levels 2–4; and a rung-10–12 texel past the
row square reads level 2 (no finer level ships). So level 2 is the far view's own level, and shipping 2–11 whole costs 2.17 MB
once per login (~0.4 s at the gateway's stated 5 MB/s a session), against today's login of ~121 MB at the walker's stand.

ON THE SHARD, IN THE GAME [M]: the home planet's shard folded the record in 1 980 ms on its solve cores at its first boot after
the build (2 169 957 bytes), stored it, and read it at every later boot (the ship armed at once); the same boot folded a far
planet with a climate record (54 129 bytes, 159 ms) and a dry one without (9 727 bytes, 6 ms) — every body with an artifact.

FRAME AND BUILD (the client at the pinned orbit, `VD_CLIENT_UNPACED=1`, five readings two seconds apart a run, the window's
path; the same cluster, back to back) [M]:

| run | before (`VD_FAR_SHARES=0`) frame ms | after frame ms | builders' ms a piece before / after |
|---|---|---|---|
| 1 | 118.6 | 123.5 | 209 / 180 |
| 2 | 28.2 | 36.6 | 148 / 173 |
| 3 | 34.3 | 38.9 | 163 / 173 |
| 4 | 119.6 | — | 249 / — |

The readings are bimodal (~30–40 ms or ~120 ms) with the machine's other work (the home shard's own fine solves, a far
planet's boot), in both variants alike; no difference attributable to the far shares stands out of that noise. By
construction the GPU's work is the same (a far texel carries the same four words; only their values change), and the builders
read four cells in place of four nodes. A clean frame reading on a quiet machine is owed if the owner wants the last
milliseconds.

## 4. Results (renders in the game's own drawing, the clouds on and held, the waves held; `~/Downloads/voxeldust_far_shares_2026-11-12/`)

| stand | before → after |
|---|---|
| pinned orbit, 6 000 km | THE SQUARE IS GONE: before, a grey-green square with straight edges round the point under the eye and pink (today's paint) outside it; after, one continuous ground — the plants, the soils and the provinces from limb to limb, the same picture as the bench preview of B246. |
| the orbit turned 12° | the east continent was all pink; it now shows its mottled plants and soils; the square's vertical edge over the west continent is gone. |
| 1 000 km over the orbit picture's edge | the straight diagonal edge with pink beyond it, top right, is gone; the rest is unchanged (it reads its nodes in both). |
| 300 km over the same | NO CHANGE (a 12× difference map is black): every texel in view reads its own nodes, which the client holds — no rung-13 piece is in view and the row square reaches the horizon. |
| m1030, 300 km and 50 km | NO CHANGE beyond the light's own drift between the shots (the same reason). |
| treeline 4731088, 10 km | NO CHANGE (the 12× difference map shows only the clouds' and the reconstruction's own frame-to-frame noise): near the ground nothing moved. |

## 5. What still shows, what is owed (B233 checked on every pair: no new straight line or seam)

- **THE PLATES' GREAT-CIRCLE EDGES (D4, B238 with generator 30)**: the folded belt's band across the west continent and its
  snowfields' edge, the long straight east coast of the east continent, the straight coasts at m1030 — all now visible from orbit
  with their real colours, exactly as the bench preview showed them.
- **THE SOLVED/UNSOLVED 128 m PIECES (D3, the advance calculation)**: at 1 000 and 300 km 1 200–1 700 far pieces stood on the
  rows during the shots; the pairs differ slightly where pieces moved to the 128 m ground between the shots.
- **A soft colour edge running roughly north–south through the east continent from orbit** (grey on its west, tan on its east):
  the bench preview shows the same edge (it is in the node data, not the fold); its cause is not traced in this step (a province
  or climate boundary — the plates' D4 is the likely one).
- **THE ARM**: an existing arm (the coast stream) — see §2.3; a dedicated arm is the owner's choice.
- **A HEAD SERVED BEFORE A LATE FOLD**: where the wind is owed at a world version's first boot, the ship is armed before the
  wind and the fold land and armed again after; a gateway that cached the first head serves it without them until it forgets the
  realm (the sea's wind has had the same gap since B109). Where only the fold is owed, the ship waits for it (2 s on the home
  planet), so this only bites a world version's very first boot. Registered in DEFERRED (D-TERRAIN-19).
- **NO FINER FAR LEVEL THAN 4 × 4 NODES**: a rung-10–12 texel past the row square reads level 2 (32 km cells) — none was in
  view at the stands rendered (§4: 300 km and 50 km unchanged); a finer level by place is the cure if a view ever shows it.
- **THE FOLD READS THE NODE LAWS**, not the solved tiles' surface plane (B178 Q4, not built): when the plane lands the fold
  reads it where the tiles are solved.

## 6. Tests, and the coverage owed (HR5; no suite, gate or coverage run, ruling B74)

Targeted tests added (each run alone):
- vd-terrain: `far_shares::tests::a_nodes_words_are_its_shares`, `a_cell_is_the_mean_of_its_land_nodes_and_the_record_round_trips`
  (1 and 7 threads the same bytes; the record's round trip; a cut, a longer or another version's record refused),
  `a_cell_off_the_face_is_read_across_the_seam`, `the_input_word_moves_with_each_input`;
  `fine::coder::tests::the_masked_code_carries_its_masked_samples_alone`.
- vd-sim: the store key in `built_store`'s key test.
- vd-bins: `artifact_boot`'s boot test (the fold stored with the first solve, read at the next boot, folded alone when lost,
  the climate untouched), `artifact_source`'s source test (the record's parts after the mask, the head's count),
  `disk_cache::tests::the_far_shares_after_the_mask_are_not_kept`.
- vd-client: `artifact_book::tests::the_far_shares_ride_the_coast_stream_after_the_mask`, `far_fold::tests::
  a_cells_draws_sum_to_its_means`, `a_far_texel_reads_the_level_its_span_spans`.

RUN (each alone): the vd-terrain, vd-sim and vd-client tests above pass; `artifact_boot`'s boot test passes (73 min in
debug on the loaded machine: it solves the moon several times); `artifact_source::tests::the_moons_artifact_as_a_source`
FAILS at an assertion this change does not touch — the tile reach 20 km over the moon's pole names more than one tile
(`artifact_source.rs`, the `tiles_under(…, r + 20_000.0).len() == 1` line) — and its new far-share assertions, moved ahead of
it, pass (run in release). That failure is the working tree's, not this step's; not investigated here.

OWED (HR5, Tier-A at 100 % region and branch): `far_shares::fold_artifact`, `input_of` and `living_climate` on a body with a
climate record (the moon carries none), `node_shares`' plants arm; `FarShares::from_bytes`' refusals of a short plane, a plane
past its bytes and a byte over 255; `cell_at`'s far-edge arm on a partial cell; the coder's masked decode of an escape at a cut;
`ThreadedWorker::start_far` and `start_wind`'s fold; the client's `far_shares_on` and `of` (the run control).

## 7. What the owner decides

1. **The arm.** Kept on the existing coast stream (B247's "an existing bulk arm"), which every body with ground ships; B178 Q5
   had named "a new bulk class and its arm" — a dedicated `ArtifactShares` arm (SL6, a wire minor) is cleaner to read and
   would let the far record come late without a new head. RECOMMENDED: keep the coast stream (no wire change; it works on
   every body today).
2. **The late head** (a gateway that cached the head before a world version's first fold landed keeps it until it forgets the
   realm; the sea's wind has the same gap): cure now (the shard re-answers its gateways when its source changes) or with the
   next transfer work. RECOMMENDED: with the next transfer work — it bites only a world version's first boot.
3. **A quiet frame reading** (Docker and every other job stopped) if the last milliseconds matter; the noisy readings show no
   difference.


**Note (2026-11-12, evening): `artifact_source::tests::the_moons_artifact_as_a_source` fails BEFORE this change too.** Run alone on
the committed tree (`78714e5`, `git archive` into a scratch build, release): the same assertion fails at line 468 — 20 km over the
moon's pole `tiles_under` names 8 tiles against the test's 1. Not caused by the far shares; the cause (the reach rule or the test's
stale expectation) is open and owed before the next suite run.

**Cause found and cured (2026-11-13): THE TEST'S EXPECTATION WAS STALE, the rule is as documented.** MEASURED (a probe in the test,
release): 20 km over the 354.6 km radius at the pole the eye stands 10.9 km over the pole's ground (363.8 km from the centre);
the seen ring is its horizon (89 km) and the tallest ground's (the band's top, 19.3 km: 118 km), 210 km; the ring's last piece
(`ring_margin_m`, one rung-9 chunk's diagonal and two nodes, 61 km) was added on 2026-10-18 (`48e2a7c`), five days after the
test's one-tile line (`639b44e`, 2026-10-13), and takes the reach to 271 km, past the face's edges: the four tiles of +Z and four
partner tiles. No eye height gives one tile on this moon under the rule (the tallest ground's horizon and the margin alone are
179 km). The test now pins the eight with the measured parts in its comment; it passes whole (release, 28 s).
