# The blotches' layout: each node's rock amount placed by the soil law (B253, DEFERRED's player-view defects (f))

**The defect.** On foot and from 120 m the ground shows a second material in hard, blob-shaped patches spread evenly over
whole hillsides: grass with rock islands everywhere, "camouflage". It is the same at every place of a node, crest and hollow
alike.

**The cause (read in the code).** The shader's rock share is `slope_rock + (1 − slope_rock)·exposure`
(`client-render/src/ladder_fade.wesl`, `detail_shade`). `exposure` is the node laws' bare-rock share
(`vd_client::substance`), ONE value over each 8 km node, interpolated between the nodes. Where it is, say, 0.3, every
pixel of the node is 30 % rock, and the coverage-kept height blend (B218) puts that 30 % wherever the rock scan's own height
pattern stands highest. The patches are the scan's pattern, laid evenly over the node: nothing in the ground decides where
they stand.

**What decides it on Earth.** Bare rock stands where soil cannot keep up with its removal: on sharp crests, convex spurs and
steep ground; hollows gather soil. The game already computes exactly that per 16 m cell on both hosts: the steady soil law
(`vd_terrain::soil`, Heimsath et al. 1997's production against the divergence of Roering et al. 1999's creep flux; the
Oregon Coast Range's constants, B227). Its potential `s` ranks every cell from first-to-be-bare (lowest) to deepest soil.

**Why not the soil law's own amount.** The soil law's bare share and the node laws' exposure disagree (B229: the closure
failed at 57 % of nodes). Taking the soil law's amount near the eye would change the rock amount at the 16 m level's last
rung — a change between rungs (B16, B227). The bench's soil switch (`VD_BENCH_ECOTONE=soil`) does exactly that, and it
stays a control.

## The cure benched: the node's amount, the soil law's place (`VD_BENCH_ECOTONE=placed`)

Client-only, a drawing change behind a bench switch (`vd_client::ecotone`, `Mode::Placed`); no wire, no store, no world
change.

1. **Each node's threshold** from its own 16 m tile (one tile is one node, so the threshold is the same bytes wherever the
   tile is held; its edge ring is left out so it never waits on a neighbour): the potential under which its hillslope cells,
   weighted by their ground off the slope's own rock (`1 − (S/S_c)²`), hold the node's exposure of all its cells' ground
   off that rock (`ecotone::threshold`). So the node's rock beyond the slope's is its exposure's, as the flat share drew it;
   the river's ground (the meander belt, B228) takes none; where the hillslope cannot hold the amount, all of it is bare.
2. **Each material texel** (3.9 m at rung 0, 248 m at rung 6) samples its 16 m cells as the soil switch does (4–8 points a
   side, each the four cells about it, bilinear): its share under each of its nodes' thresholds, the nodes' shares blended
   by the texels' own node weights. No border follows the 8 km lattice (B233); the boundary between rock and soil follows
   the potential's contours, the ground's own field.
3. **The pixel** keeps today's composition: the texel shares filtered between texels, the slope's rock joined, the height
   blend shaping the last metre of each edge.

**What it keeps.** The rock amount per node (exactly in the cells' measure, to one cell; the test
`a_nodes_placing_threshold_bares_its_lowest_potentials_to_its_amount`); today's picture byte for byte with the switch off;
today's flat share past rung 6 and wherever the 16 m tiles are not held.

**Stated limits.** (a) The amount is fitted over the node's own square while the texels blend the nodes' shares by tent
weights: where neighbouring nodes' exposures differ, the blended mean drifts a little from the flat share's (second order).
(b) At rung 7 a texel's share returns to its nodes' flat mean: the local layout is gone from 248 m texels up (the mean is
the same); the renders at 2 km judge the hand-over. (c) The rock scan's grain and repetition (the other half of (f)) are
not touched. (d) The world move's outcrop rule (each point's rock from its own place, C14) remains the lawful whole; this
cure places today's amount until then.

**Price.** Each held 16 m tile's soil potentials once (the ecotone bench already computes them: 262 144 cells, ~3 MB kept,
32 tiles), one sort per node for its threshold, and four cell reads per sample per texel; measured at the renders.

**Renders** (`front_renders/chain16.sh`, today's world, one client two ways): on foot at m1030, m1032, m1036, m1044 and
newland 2; m1032 and m1036 at 120 m; m1034 at 2 km.

## Rendered (2026-11-16, `chain16.sh` and `chain18.sh`; the owner's page 1794819273-d628)

- **Where a node's exposure is partial the cure moves the rock** (the spaceport basin on foot, m1034: 3 % of the pixels past
  eight levels; soil patches open on the slope).
- **On the grassy hills nothing changes** (platform 1 and 2, newland 1 and 3 on foot: mean differences 0.08–0.10 levels):
  their nodes' exposure is about nought, and the flecks are THE SLOPE'S OWN ROCK — the shader's per-pixel
  `slope_rock = (S/S_c)²` (`vd_terrain::surface::rock_share`, B75's first surface look; 6 % at 17°, 25 % at 32°), which the
  coverage-kept height blend (B218) scatters wherever the rock scan's height stands highest. The mountain stands (m1030,
  m1032, m1036, m1044) are near-whole rock or snow and show nothing either.
- **The owner's question** (the slope rule is B75's): (a) recommended — the slope's rock placed by the same soil law (bare
  where soil cannot stand: past the creep's critical slope, or sharply convex), the gentle hills grass, the rock on crests
  and steep ground; it lowers the rock on gentle slopes (the hills greener from afar); (b) the slope rule's amount kept but
  gathered onto the steepest spots of each small area (the far look unchanged); (c) today's.

## Option (a) rendered (2026-11-16, `chain23.sh`; the owner's page 1794832655-bc85)

`VD_BENCH_SOIL_ROCK=1` with `VD_BENCH_ECOTONE=placed` and the shader's switch 1048576 (no rock by the pixel's own slope; each
node's bare cells the soil law's own — a potential at or under nought — together with its exposure placed by the potential's
rank, one threshold a node). Platform 1 on foot: the flecks gone, no rock class left on the gentle hills (the class paint,
switch 524288); the spaceport basin on foot: soil streaks on the snowy rock slope where the slope lets soil hold; at 120 m and
2 km under 1.5 % of the pixels moved past eight levels. The owner's call on the default; built properly, the far rungs read
the same soil law (past rung 6 today's node share stands, without the slope's rock under the switch).
