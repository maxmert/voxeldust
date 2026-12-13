# The world solve's speed (ruling B356, 2026-12-04)

The owner: *"the game will not be really playable when we need 2 days to solve one planet."* This study measures what a world
version costs today, level by level, where the time goes, what was tried, and the options with their prices. Nothing here is
built. **RULED B357: all four (A–D) in one move, after the red reflection.**

## 1. What one planet costs today (the home planet, this Mac: 4 fast + 6 efficiency cores, 24 GB)

| Level | Work | Time |
|---|---|---|
| 8 km world (the macro solve) | once per generator version | **140 min** (generator 30's first solve, B266) |
| 128 m tiles (the advance / precompute) | 53 674 land and shallow tiles + the lakes' 6 687 tiles in rounds | **~2–2½ days** on ten threads (measured pace 2026-12-04; a tile ~25 s on the full machine, 9–30 s alone on a fast core) |
| 16 m tiles | on demand only (64× the 128 m count planet-wide — never precomputed) | **5–6 s** a tile on the bench; an arrival place needs dozens |

The precompute exists for two things only: the far view from altitude never showing unsolved ground (B215 step 2, B125) and an
instant arrival anywhere. Near-ground work and development do not need it (B356).

## 2. Where a 128 m tile's time goes

Measured with `sample` on the running shard (30 s, ten solve threads) and on the bench `examples/l1_speed.rs` (the game's own
rivers path, a digest of every output; its digests equal the game's).

**The planet's typical land tile** (150 tiles drawn over the whole body, `--random 150`, ten threads as the precompute runs):
52 are land (the rest open sea, one round, 3.2 s each). The land tiles: **19 s mean** on ten threads (median 18, q90 25, max 35),
**rounds median 14** (q90 38, max 116; none at the bound). Their profile (`sample`, 60 s, ten threads):

| Part | Share |
|---|---|
| The rounds | **44 %** (the fine rounds 37 %, the coarse start 7 %) |
| The rivers' laws | **39 %** (the water surface's friction slope 20 %, the bed by Lamb & Venditti 13 %, the seasonal flows 5 %) |
| The domain (points, rock columns, triangulation) | 13 % |
| The drainage networks | 2 % |

The stands first profiled are the two ends of this spread:

| | Mountain tiles (gully, anchor: 124–162 rounds) | Wet flat tiles (savanna: 6–11 rounds) |
|---|---|---|
| The rounds (the hold's iteration) | **83 %** — the least-height walk 59 %, the round's slopes 12 %, the drainage rebuilt 7 % | 11 % |
| The rivers' laws (channel, bed, water surface) | 6 % | **64 %** — the surface's friction slope 35 %, the channel and bed 29 % |
| The domain (points, triangulation, rock columns) | 6 % | 11 % |
| The coarse start | 3 % | 8 % |

A tile is about **8 s fixed + 0.14 s a round** on one fast core.

**Structural facts behind those numbers:**

1. **Every point is solved 2.25 times.** A tile's domain is its 8×8 nodes plus a 2-node buffer each side (12×12 nodes): the
   buffer is the neighbours' ground, solved again by each neighbour. The 16 m level has the same shape (604 k links in the domain,
   269 k in the tile's own square).
2. **The rounds stop on the step, not on the error.** The settle law ends the rounds when no node's mean moves 5 m in one round.
   The trace (the gully, `--trace`): the drainage rebuilt every second round kicks the means by 20–100 m (captures to 1 400 m),
   the rounds between decay ~3 % a round, and at the stop **79–95 of the ~144 held nodes are still more than 50 m off their
   height**. The iteration is a damped fixed point (the half step's exponent n/2) whose contraction is ~0.97 a round here.
3. **The coarse start always runs 10 rounds × 60 passes** (the drainage rebuilt every pass, which B92 measured never settles):
   a fixed cost on every tile.
4. **The water surface is a root inside a root.** Each trial stage of the standard step solves its own friction slope by a root
   finder (Illinois method, ~6–15 evaluations, each with three fenced powers), and the critical stage is a 32-step bisection.

## 3. Cuts that keep every byte — tried

| Cut | Bench (six tiles, one at a time) | Digests |
|---|---|---|
| none (twice) | 109.7 s, 110.1 s | — |
| the contact rule's slope read once a point a round (not at every neighbour's reach) | 119.5 s (**slower**: the cache's room cost more than the `exp` it saved) | equal |
| an exact-order radix heap for the walk (Ahuja et al. 1990) | 112.9 s (no gain) | equal |

The walk's time is its memory: each neighbour reached reads about eight arrays at scattered places (590 k points, ~50 MB of
arrays past the caches). The profile's "heap" and "contact" frames were where those misses landed. One byte-keeping cut is left
untried: **one packed record a point** for the walk (height, slope, flags, the layers' offset in one cache line) — uncertain,
0–30 % of the walk.

## 4. The options and their prices

Every option but E changes the tiles' bytes (a fine version: the world moves once, judged by pairs on the stands).

| | Option | Gain (estimated) | Price |
|---|---|---|---|
| A | **The hold solved properly**: the node rises by an accelerated iteration (Anderson's mixing over the last rounds, or a secant per node from its own response), the drainage rebuilt by a capture rule, the stop by the hold's error | the fine rounds' 37 % about halved (~15–20 % of a tile; mountains 2–4×) | a few days of bench work; the result is the same law's fixed point, nearer it than today (today's nodes stop 50 m+ off) |
| B | **The rivers' numerics**: the stage and the friction slope by Newton's method from the neighbour's answer (warm starts), the bed's root likewise, the critical stage in closed form where the section allows | the law's 39 % cut 2–3× (~20–25 % of a tile) | ~1–2 days; the last bits move |
| C | **Bigger solve blocks**: one domain for 3×3 tiles (28×28 nodes against 9 × 12×12) cut into nine finished tiles | everything ~1.6× (4×4 tiles: ~1.8×) | ~2–3 days; the stitch only at the block's edges; ~3× a tile's memory per solve |
| D | **The coarse start by the settle law** (as the fine rounds) instead of a fixed 600 passes | most of its 7 % | small |
| E | the packed walk record (bytes kept) | 0–30 % of the walk | ~1 day, uncertain |
| F | **What is precomputed**: arrival places and the view's own tiles first, the rest of the planet as idle work (B86 item 6, B125) — the cost moves, it does not shrink | — | the far view from altitude incomplete until done |
| G | **Production hardware**: the solve is per tile, so it spreads over any number of cores and machines (B64: the same bytes on any count) | a 64-core server ~8–10× this Mac | money, not code |

A + B + C + D together: roughly **3× per planet** on this Mac (a land tile ~0.55 of today's work, over ~1.7 less ground; the
home planet's 128 m precompute ~2½ days → ~18 h); with a production server, a few hours. The lakes' phase (6 687 tiles in up to
eight rounds, scattered, ~20 h of today's precompute) gains the same factors and is worth its own look (its rounds' count). The
8 km solve (140 min) has its own single-core steps (B73's registered list).

**Not recommended now:** the GPU — these steps are priority walks, drainage trees and nested roots, a redesign rather than a port.
(The fine tiles cross to clients as shipped bytes, so SL10 does not bind the fine solve to bit-equal hosts; that is a question
for its own time.)

## 5. A playable target (a proposal for the owner)

- A first arrival on unsolved ground: **the final ground near the eye within ~30 s** on a production server.
- A planet's whole 128 m level: **within ~1–2 h** on one production server; on this Mac overnight.
- The 8 km first solve: **under ~30 min**.

Today, against it: arrival ~1–3 min (the 128 m ring then the 16 m tiles, on all ten cores); the 128 m level ~2½ days; the 8 km
solve 140 min.

## 6. B357's bench (2026-12-04): what each change bought

The six stand tiles on one thread (the gully, the anchor and the savanna with a neighbour each; `examples/l1_speed.rs`) and the 52 land
tiles of the random draw on ten threads:

| Change | Six tiles, one thread | 52 land tiles, ten threads | Bytes |
|---|---|---|---|
| none | 110 s | 19.0 s a tile, rounds mean 21 | — |
| B alone (gravel friction slope by Newton on its one-number form; sand by its plane-bed closed forms, the dunes' root on their own bracket, the least slope taken) | 101.7 s (−8 %) | | move |
| D alone (the coarse start by the settle law) | 80.9 s (−26 %) | | move |
| **B + D** | **69.6 s (1.58×)** | **12.7 s a tile (1.50×), rounds mean 12** | move |

D pays past its own 7 %: the settled coarse start hands the fine rounds a better start (the anchor 124 → 60 rounds, its neighbour
86 → 16). The hold's error stays where it was (rms 13–15 m on the savanna, 78–327 m on the mountain tiles, as before).

**Tried and reverted (no measurable gain):** each node's seasons read once (no clone a point) and a point's seasons side by side
(the bytes kept; 663 s against 647 s over the 52 tiles, inside the noise); the bed's grain roots started from the last round's
answer (~2 %).

**A — the hold's iteration: a QUALITY change, not a speed change.** A secant step per node (its own measured response, read across
a round on one drainage) REACHES THE HOLD — the mountain tiles' node means from 78–134 m rms off their rows to 9–39 m — but the rounds
never settle by the settle law (each secant step moves some node 40–300 m; the drainage rebuilt every second round kicks the means);
140 s against 70 s. Gentler (the step at most four half steps): the hold and the time as today. Damped at each overshoot: the hold
44–56 m, 109 s. The rounds' length is the drainage's capture, not the step: no form of A tried makes the solve faster. Reverted; a
hold nearer the rows moves the mountains' 128 m ground by 100 m and more — the owner's look, if wanted.

**C — 3×3-tile blocks: a loss on mountains.** The bench timed the domains and both rounds over one 28-node square against its nine
tiles' 12-node squares (`l1::bench_square_rounds`, `--block`):

| Block | Nine tiles | One block | |
|---|---|---|---|
| the savanna (5:87:98) | 26.7 s | 19.0 s | 1.41× |
| the anchor (3:102:25) | 93.1 s | 132.0 s | 0.70× |
| the gully (3:133:14) | 96.1 s | 147.7 s | 0.65× |

The domains are always ~1.6× cheaper in a block, but a block's rounds run until its slowest node settles and every round costs the
whole block; a block's solve holds ~3.5 GB (about five at once on this Mac). Not built.

**What is left:** (i) the domain's points, rock columns and triangulation shared across neighbouring tiles (the bytes kept; the
domains are 23 % of a land tile, each point built ~2.25 times — ~10 %); (ii) the rivers' laws only on the links a tile's own
ground reads (the buffer's upstream-only links skipped; ~10–15 %); (iii) the drainage's rebuild rule (B93's cure of the walls) —
the rounds' real length, the law's numerics, a world change judged by side views; (iv) production hardware; (v) what is precomputed.
With B + D the home planet's precompute is ~1½–2 days on this Mac.

## 7. B381's baseline and profile (2026-12-10, HEAD `9f4ee315`: FINE_VERSION 22, B377's fold)

`examples/l1_speed.rs` on a copy-on-write clone of the home planet's store: **the six stand tiles on one thread 56.0 s**
(3:133:14 10.75 s / 3:134:14 13.26 / 3:102:25 7.57 / 3:103:25 10.99 / 5:87:98 7.44 / 5:88:98 5.99; digests dbcf13ccec21ecee
e6e7a2ccc9b8522b 3435505a1807a43f a28f1a724d812c84 64ce0e4131599b41 b72ffa8be7a8f696); **150 random tiles on ten threads**: 102 s
wall, the 53 land tiles 11.7 s a tile (median 11.2, p90 14.7; rounds mean 11.5), a sea tile ~3 s (one round: the setup alone). The
planet's 53 674 land and shallow tiles at that pace: ~17–20 h on this Mac.

THE PROFILE (macOS `sample`, 40 s of the 53 land tiles on ten threads, symbols on; shares of all thread samples, inclusive):
the solve 82 %; THE RIVERS' LAWS (`carve::channels_by_law`) 26.8 % — `hydraulics::channel_and_bed` 15.8 % (`bed_of_shear` 15.1 %),
`surface_up` 10.8 % (`friction_slope` 9.8 %), `seasonal_flows` 6.5 % (`bucket_flows` 4.2 %), `resistance_speed` 2.7 %; the rounds'
own work (the least-height walk and the round's slopes) the rest of `l1`, with a priority queue's `Reverse::pop` 7.8 % and vector
copies (`extend_trusted`) 8.4 %; THE DOMAIN 14 % — `points::domain_points` 6.9 %, `delaunay::build` 3.7 %, `rock::point_columns`
3.5 %, `tree::tree` 3.8 %.

## 8. B381's byte-keeping cuts (2026-12-10): what they bought

Every cut keeps every output byte: the six stand tiles' and the 53 land tiles' digests (`l1_speed`) are HEAD's on every run, on one
thread, ten tiles at once and any count of threads a tile; the 16 m solve, which shares the tree, the seasons' flows, the channels'
laws and the rock columns, keeps its bytes on nine tiles round the stands (`examples/l2_speed.rs`, new: the shard's own 16 m entry on
the store's finished 128 m tiles).

| Run (HEAD's bench and the cuts back to back) | HEAD `9f4ee315` | B381 | |
|---|---|---|---|
| six stand tiles, one thread | 57.4 s | 47.9 s | −17 % |
| 53 land tiles, ten at once: solving / wall | 631 s / 77.8 s | 533 s / 64.9 s | −16 % / −17 % |
| six stand tiles, ten threads a tile (`--tile-threads 10`) | 57.4 s | 25.0 s | 2.3× |
| 53 land tiles one at a time, ten threads a tile (the agent's run) | 370 s | 148 s | 2.5× (median tile 2.6 s) |
| nine 16 m tiles, one thread (`l2_speed`) | 125.2 s | 125.0 s | the same |

Peak memory on ten tiles at once 8.3 → 9.3 GB. The planet's 128 m level at the ten-thread pace: ~17–20 h → ~14–17 h on this Mac.

THE CUTS, each measured alone on the six tiles: (1) the rounds' slopes skipped where the contact rule places every point (they were
computed and never read) and the rise summed once a point; (2) the rock layers in one list, one state byte a point for the walk;
(3) each layer's slope once a round (`Layers::set_slopes`) in place of ~3.1 exponentials a point a round; (4) the walk's queue one
64-bit word an entry (height key, then point index: the same order; a height past ±5 × 10⁸ m redoes the walk on the pair entries);
(5) the rivers' bed law's constants and its root search's fixed ends once a solve (`ShearLaw`); (6) each node's seasons read once a
tile (`KeptSeasons`); (7) WITHIN-TILE THREADS (`par::map_shared`, shares taken in turn): the domain's points and weights, the rock
columns, the node seasons, each channel point's channel and bed, the water surface level by level, the tree's receivers, the layers'
slopes (`solve_l1_rivers_on`, `domain_on`, `tree_on`, `point_columns_on`, `channels_by_law_on`; the old entries one thread).

A REGRESSION FOUND AND CURED in the check: the tree on one thread first scanned every point and only then handed a pit to the flood;
the 16 m solve rebuilds its tree on ground with pits many times a tile, and lost 13.5 % (125 → 142 s on nine tiles, every byte the
same) — one thread now calls the flood at the first pit met, as before.

TRIED AND DROPPED: a four-way heap (no gain), a 16-byte layer record (within noise), the points renumbered in Z order (2 % slower).
NOT APPLICABLE: the rivers' laws memoised across rounds (they run once a tile after the rounds; no two channel points share a flow and
slope); the buffer's links skipped (the raw tile's river list, which the finish reads, holds every link of the domain).

THE LIMIT NOW: the least-height walk stays on one thread (its order at quarter-millimetre ties by point index); at ten threads a tile it
is about half a mountain tile's time; then the tree's donor order and the triangulation (~6 % each). OWED: the shard's pool still solves
a tile on one thread (`fine_source::solve_game`) — a view's own tiles on more threads when the queue is short is a scheduling change
(the arrival case); the 16 m solve has no within-tile threads yet; the rounds' convergence (a world change) next.

MEASURED AFTER (2026-12-10): THE BUFFER'S RIVER LAWS — of the 53 land tiles' 7.59 million channel points, 1.76 million (23 %; 14–63 % a
tile) lie outside the tile's raster (its square and half its buffer, which the finish reads to stitch) padded by 1 km and are no point's
downstream: skipping their laws would cut ~8 % of a land tile (the laws are 38 %), the finished tiles' bytes kept. Exactness asks more
than the downstream paths: the backwater hold (B342) reads the largest donor's channel upstream, chain by chain, so the needed set grows
upstream at every backwater reach. Not built: its price against ~8 %.
