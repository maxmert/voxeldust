# S0's column faults: causes and cures on the bench (2026-11-12)

The world move's first bench, S0 (`world_move_outcrop_design.md` §7; ruling B232), solved the home planet in the solve copy
with every accommodation law, the sink and the stratigraphic column on (`substance_bench cover-solve … column`, 12 491 s,
26.7 GB). Its report found five faults; the world move waits for them. This study finds their causes from S0's stored outputs,
the code and two readings added to the bench, cures them by law in the solve copy (bench only: nothing the game reads
changes), and solves the home planet again with the cures, then the dry moon.

Marks: [M] measured here; [C] read in this repository's code; [S] read at source; [2] second-hand; [A] arithmetic.

Pictures (support only; the column is not drawn by the game's client yet, so no in-game render is possible):
`~/Downloads/voxeldust_s0_faults_2026-11-12/` — `close_<node>_PAIR.png` (S0 above, the cured world below; each three panels:
the rock node by node, the rock at each point on the drawn ground's kernel, the point's sand and evaporite fields as colour),
`map_<cover|packages|surface|base>_PAIR.png` (S0 above, cured below). The bench's outputs: the scratchpad's `s0f/`.

---

## 0. In brief

- **Fault 1, columns hundreds of km thick — CURED.** Two bookkeeping defects in the bench's law 4, no missing law. (a) Law 4
  kept its own ledger of the rock it had laid; the rivers, the talus and the peak law cut that rock without telling it, so the
  sea floor's sink carried down rock that was no longer there and dug pits to −32 km and below, which the fills then filled.
  (b) Law 4 had no bound at the sea's level: a river's mouth in a block with few wet neighbours stood hundreds of km over the
  sea after its pass, and the peak law spread it as one-node walls at the relief cap. Cures: law 4 and the sink read the cover
  that stands; the sea's level bounds the sea floor's fill and what does not fit moves on to the nearest room. The cover now
  peaks at 9.8 km (S0 570 km), the 99.9th percentile 5.8 km; no node over 10 km.
- **Fault 2, 6.4 packages a node — CURED.** A package is now a FORMATION (one depositional system's conformable succession
  between unconformities) with its setting carried as fields: 0.70 a node, 72 MB raw, 22–30 MB coded. The SL6 ask holds.
- **Fault 3, settings switching on the lattice — CURED for its three causes** (per-node setting classes, a package a pass,
  law 4's 32.8 km block steps). The contacts now follow the drainage and the shelves; what still leans on the lattice is the
  node's own resolution and three things outside the column (§3.3).
- **Fault 4** (granite against basalt on the plates' edges) — B238's, untouched.
- **Fault 5, bare basement at all eight stands — LAWFUL, not a column defect.** All eight stands are belt nodes worn down
  1–9 km; zero inherited cover leaves nothing there. The renders need stands chosen by rule that hold cover.
- **Readings changed by the cures**: the sea holds (+75 m over the history, S0 +102 m), the land 29.3 % of the globe (S0 34.4 %),
  bare land 68 % (S0 66 %), the highest land 4.5 km (S0's 8.8 km was the walls).
- **New defect found**: the sea-level bound fills platforms exactly to the sea (1.4 % of the globe within a metre of it); the
  drawn coast on them leans on the lattice. Its cure (a graded front and topset) is the next bench step (§9 item 1).

---

## 1. Fault 1 — columns hundreds of kilometres thick

### 1.1 What S0 holds [M]

`column_bench thick` on S0's `column.bin`: the cover over the 5 372 051 covered nodes is 44 m at the median, 1 046 m at the
90th percentile, 9 798 m at the 99th, **56 437 m at the 99.9th and 569 933 m at most**. 52 441 nodes hold more than 10 km,
6 225 more than 50 km, in 6 081 places; the largest, 2 901 nodes at 74.8° N 146.0° W under the sea, holds up to 570 km. The
thickest columns are a few enormous packages: at node 6 512 116 one "talus" package of 313 657 m laid in pass 310, four
"shelf" packages of 227 126 m in passes 400–403; its base `B` at −572 569 m, its first ground −125 m, its ground now −2 636 m.

The heights through the history (`column_bench spikes`, R1's every-16th-node sample): no sampled node stood more than 12 km
under the running sea before pass 176 (2.2 Gyr: the rivers start to cut on this planet then); from pass 177 such pits appear
and grow, 2 → 1 115 sampled nodes by pass 309 (about 18 000 nodes), down past −32 km (the sample's clamp); they shrink only at
the talus passes and grow again. At the end 17 259 nodes stand more than 12 km under the sea, many of them BARE BASEMENT at the
i16 row's floor. Something dug pits into the basement under the sea, and the fills then filled them; a fill re-bases `B` at the
pit's floor, so the base sank with every pit. Over all of it, S0's highest sampled node stood at the relief cap (8 845 m over
the sea) at every pass from 176 on.

### 1.2 Cause (a): law 4's own ledger [C]

Law 4 (`Shelf`) kept its OWN record of the rock it had laid on each 8 km node, `sed`, and only law 4 and the sink ever lowered
it. The rivers' sweep, the talus, the peak law and the ice cut rock from those nodes without telling it; where the shelf's rock
rose over the sea and was cut back into it, the same rock was laid again and `sed` grew by every cycle while the ground stood
still. Two steps took what the ledger said, not what stood:

- **the sea floor's sink** (Parsons' recycling) took `sed·(1 − e^{−kφΔt})` from the ground each pass, about 15 % of a stale
  ledger a pass (k = 1.33 × 10⁻⁸ /yr, 12.5 Myr), through the cover and into the basement;
- **law 4's taking back** took up to `sed` from each node, and the block's floor under which nothing moves was the ground less
  the stale ledger, kilometres too deep.

Mass created and destroyed by bookkeeping, not a law. No compaction law would have helped (compaction shortens a column by its
porosity, tens of per cent, never by hundreds of km).

**Cure (a) [C]:** the rock law 4 moves and the sink carries down is THE COVER THAT STANDS, `max(0, z − B)`, with `B` the cover's
base riding every rock step and re-based where rock is laid on bare basement — the column's own `B` (B222's marker, zero
inherited cover, B232 Q2), kept by the shelf itself so it holds with the column off (`Shelf::base`, `surface`, `rock`, hooked at
every step the column reads). The sink carries down the whole cover of the floor's oceanic share, whatever law laid it (the
floor takes all its sediment with it), and the column's sink thins every package in proportion. The run checks the shelf's `B`
against the column's: 0 nodes apart in every run.

### 1.3 Cause (b): law 4 had no bound at the sea's level [M][C]

With cure (a) alone the home planet's cover still reached 16.7 km (166 nodes over 10 km), as one-node walls at exactly the relief
cap running from river channels down the sea floor, laid as "talus" mostly in the schedule's short last passes. A reading added
to the copy (`Spikes`, `VD_BENCH_SPIKES=1`, stderr only, the solve unchanged) prints after every stage of a pass the nodes that
rose over a kilometre and the most. Solved with it to pass 184:

- nothing before pass 176;
- **every pass from 176, law 4 raised 5 593–13 258 sea nodes by over a kilometre, the most by 360–665 km** (pass 181: node
  3 295 615 to 664 756 m over the sea);
- the peak law then cut them to the cap and handed each excess whole to its lowest neighbour round after round (1 969–4 755
  nodes a pass to exactly 8 845 m over the sea): the walls;
- the rivers' sweep then filled the hollows the walls closed (6–70 nodes a pass, 4–11 km).

Law 4 is an implicit diffusion on 32.8 km blocks. A river's mouth in a block whose wet neighbours are few or none (a narrow
coast, a pocket of sea joined to the ocean only through a corner) kept its whole supply on its own few wet nodes, and nothing
bounded the floor it solved at the sea's level.

**Cure (b) [C] — THE SEA'S LEVEL BOUNDS THE SEA FLOOR'S FILL (`Shelf::pass`, step 3b):** marine rock fills the room under the
sea's level, its accommodation (a delta's top stands at the sea: the boundary of Kenyon & Turcotte 1985's delta model [2]);
what a block cannot hold there goes on to the nearest room through the wet blocks around it (the coarse lattice's eight
neighbours), ring by ring, each ring filled in proportion to its room — the delta's front advancing. Each node then fills toward
the smooth floor only up to the sea (step 4). Rock no wet block within reach can hold waits in its mouth's book for the next pass
(counted: none did). No cap and no knob: the bound is the law's own boundary, and the rock is conserved.

### 1.4 What bounds a column by law [A]

Once no step takes rock that is not there and the fill stops at the sea, a column is bounded by its accommodation. Filling a
basin of water depth `D` to the sea under Airy isostasy lays `T = D·(ρm − ρw)/(ρm − ρs) = 2.5·D` (ρs 2 400, ρw 1 030, ρm
3 300 kg/m³); the solve's rebound, which divides every load by the mantle's density alone (its air-loaded form, also under
water), lays `T = D/(1 − (ρs − ρw)/ρm) = 1.7·D`. A 5–6 km ocean basin then holds 9–15 km; the sag and the foredeep add their own
room times the same factor: 15–20 km at most, Earth's thickest basins' order (about 20 km [M]). The cured world's 9.8 km is
inside it.

### 1.5 After [M]

The home planet solved with both cures (`s0f/home_cured2`, 7 418 s on 12 cores, 26.0 GB at its peak): the cover 62 m at the
median, 948 m at the 90th percentile, 3 015 m at the 99th, **5 777 m at the 99.9th and 9 778 m at most; no node over 10 km**.
The stage reading through the whole history: 238 law-4 events, each a fill to exactly the sea's level (the largest rise
8.5–9.9 km, deep sea filled up to the sea beside a mouth), 22 of the belts' uplift; **none from the peak law, the sweep or any
other stage**. The talus and peak law laid 3.0 × 10⁵ km³ over the history (S0 2.3 × 10⁸). The highest land stands 4 493 m over
the sea. The 144 nodes more than 12 km under the sea at the end are one impact basin on the sea floor (a 4.8 km drop over
~90 km at pass 390, the same in every run): the crater law's, not the column's.

---

## 2. Fault 2 — 6.39 packages a node, not 0.6–2.5

### 2.1 The cause [M][C]

S0 began a package wherever a law laid rock in a pass with another setting than the top's, or in another pass ("a package is
the rock one law laid in one pass", the design's §2.2 read literally). A node the sea floor's diffusion reaches receives a little
rock almost every pass, so it gathered a package a pass while it stayed under water: S0's record held 56.7 million packages,
38.4 million of them deep-sea packages (35 m on average), 13.2 million closed-basin packages (27 m), 39.4 million under 10 m.
The design's 0.6–2.5 a node had assumed a package where the SETTING changes.

### 2.2 The cure: the package is a FORMATION [C]

A package is now the conformable succession one DEPOSITIONAL SYSTEM laid — land (the sweep's rivers, lakes and closed bodies),
marine (law 4 and anything laid under the connected sea), the craters' ejecta, the talus and the peak law's debris, the ice's
till (`solve_copy::LAW_LAND`, `LAW_MARINE`). It grows while the same system lays on it. A new one begins only where:

- another system lays (a coast moving over a delta, a talus apron over a river plain);
- the fold bit differs (rock laid after its belt's window opened);
- rock is laid over an UNCONFORMITY: a cut since the last lay took a whole package away. A cut that stays inside the top
  formation is a scour inside it (Kolmogorov's preserved increments [2, via Straub et al. 2012]).

This is the formation as geologists map it: one system's rock between unconformities or facies changes. Each formation records
its first and last pass; a cut takes its youngest rock, so its last pass falls with its thickness at the formation's own even
rate (its age model). Inside it the setting is not a class but the law's own FIELDS, the thickness-weighted means of what was
laid: the coarse member's share (the channel belt's or the shoreface's sand) and the evaporite's share (a closed body whose
air's demand passes its rain).

The record: `B` i16 m, a count byte with the belt flag, and SEVEN bytes a formation (thickness u16 m; last pass 9 bits, span 9
bits, system 3 bits, fold bit; sand share u8; evaporite share u8), four bytes a belt node.

### 2.3 After [M]

0.761 packages a node in the solve, 0.696 in the record (whole metres); 5.03 million nodes hold any (56.7 %); at most 22 a node
(the 90th percentile 1; 2 over the nodes that hold any). 0.97 million land formations (149 m on average), 5.19 million marine
(308 m), 6 647 talus, 10 543 ejecta. No node over 127 packages, none over 65 535 m, no base more than 32 km off its ground.

---

## 3. Fault 3 — settings switching on the 8 km lattice

### 3.1 The causes [M][C]

Read on S0's close-ups (`column_bench close`, 160 km squares at 333 m a pixel, at the seven nodes S0's close-ups used) with a
reading of where the drawn rock changes: of the pixel pairs whose rock differs, the share on a line through the nodes (where the
drawn ground's kernel switches its sixteen nodes), on a node cell's edge, and on a law-4 block's edge, each against chance.

1. **The setting was a class decided node by node.** Neighbouring nodes held different packages of the same pass; each pinches
   out on the lines through the next nodes, where the kernel gives its node no weight: squares bounded by the lattice's lines.
   **16.8 % of S0's hard contacts lie on a line through the nodes, against 5.1 % by chance.**
2. **A package a pass** (fault 2) made that mosaic wherever the sea or a river touched.
3. **Law 4 laid each 32.8 km block's change on its own floor at one flat level, lowest first**: every marine package stepped
   on the blocks' straight edges.

### 3.2 The cures [C]

1. **The setting is carried as fields** (§2.2). The rock at a point is chosen from them after they are interpolated with the
   drawn ground's own kernel, so a river's sand, a lake's mud, an evaporite pan, the shelf's sand and the deep sea's mud meet
   where the fields cross (interfingering, Walther's law [M]), never on a node's edge.
2. **The outcrop rule reads the formations' age model** (the bench's `rock_at_point`): each node's isochron at a time `t` rises
   through each formation at its own rate over its span and stands at its top through a gap; the point's time is where the
   interpolated isochron reaches it; its rock is the system most of the stencil's weight holds at that time, with that system's
   interpolated fields. One sea floor's formation reads as one body even where its passes differ node to node.
3. **Law 4 lays toward a smooth floor** (`Shelf::pass`, step 4): its reach in a pass is about 350 km (√(D·Δt)), so the floor it
   leaves has no shorter waves. Each node fills toward the surface the solved block floors make, read bilinearly between the
   blocks' centres (the rebound's smooth read, B37 item 3), each block shifting that surface by one level so it lays or takes
   exactly its change, never over the sea and never under the cover's base.

### 3.3 After [M] (`close_<node>_PAIR.png`)

- The node squares and the law-4 rectangles are gone. The contacts follow the drainage and the shelves: the plain's alluvium
  lies along its valleys; a coastal plain of marine mud with a sandy shoreface along the old coast (168 007); the shelf's sand
  fades to the deep sea's mud with depth.
- THE READING, hard contacts only (basement, land cover, sea cover, ejecta, talus; sand against mud inside a formation is the
  units' interfingering, never a line): on a line through the nodes 16.8 % → 11.1 % (chance 5.1 %), on a node's edge
  3.8 % → 7.3 % (chance 5.0 %).
- What still leans on the lattice, by the pair of kinds:
  - **the cover against the basement** (granite against land cover 21.6 % on a node line): a cover one node wide outcrops as a
    rounded blob of the kernel's footprint, its base over a bare neighbour standing kilometres over that ground;
  - **one system against another** (land against sea 9.9 % on a node's edge, sea against talus 17.8 %): the point takes the
    system most of the stencil's weight holds, which switches halfway between two differing nodes (Q3 proposes the cure);
  - **the platforms filled exactly to the sea** (§9 item 1): the drawn coast on them (the control) now reads 17.1 % on a node
    line (S0 6.6 %), and their edges lean on law 4's blocks (2.9 % against 1.2 %);
  - the 8 km world's own straight rivers and coasts (B82) and the plates' straight edges (fault 4).
- The close-ups dim the sea node by node (the bench's drawing): that staircase is not a contact.

---

## 4. Fault 4 — granite against basalt on the plates' straight edges

Out of this study's scope (B238's plate-boundary work, joining generator 30 only if benched by S1). S0's map reading puts 17.0 %
of the granite–basalt contact edges in straight lattice runs of 64 km or more, against 5.3 % for the coast: the crust share's
half follows the plates' great-circle bisectors. Visible in the cured maps too (the long straight band through the south-east
continent).

---

## 5. Fault 5 — bare basement at all eight stands

### 5.1 The stands [M]

`column_bench stands`: **all eight stands are belt nodes** (six of a collision belt, two Andean), chosen by the earlier benches
for mountains and for B229's province seam. In the cured world each has been worn down 2.3, 2.8, 4.1, 1.1, 1.2, 5.1, 8.9 and
3.7 km since the first ground (`first ground + rock risen − ground`; in S0 3.5–15.1 km), carried up by the belts' uplift
(2.1–8.4 km) and the rebound as it was cut. Five began on land and never stood under the sea. Over the land: belt nodes are 20.7 %
of it and 85.2 % bare; land that rose and is no belt 50.3 %, 76.2 % bare; land that sank 29.0 %, 41.5 % bare; in all 68.0 % bare
(S0 66.3 %).

### 5.2 Lawful, not a column defect

Lawful under the laws and rulings in force. Every stand is a belt node the belts' uplift and the rebound carried up kilometres
while the rivers cut it; its cover could only be rock laid after its last rise and not yet cut, and zero inherited cover (B232 Q2)
leaves nothing older. Earth's orogens show the same where they are exhumed this deep (their crystalline cores) [M]; their
fold-and-thrust belts keep sediment because a passive margin's prism, 5–15 km thick, stood there before the collision [M] — five
of the eight stands began on land and never held one. The planet-wide bareness (68 % against Earth's ~20 % crystalline; a
reading, never a target, B223) has causes already registered: no inherited platform cover (ruled zero), no sea-level history to
drown the platforms (R1: the bare platforms' median stood 1.7 km over the sea through the history), the belts on land.

What follows: **the eight stands show nothing of the column.** The S4 renders need stands chosen by rule that hold cover (Q4).

---

## 6. The runs against S0 [M]

| Reading | S0 | Cure (a) and the formations | Both cures (final) |
|---|---|---|---|
| A home solve (12 cores) / its peak | 12 491 s / 26.7 GB | 6 777 s / 25.4 GB | 7 418 s / 26.0 GB |
| The cover: 50th / 99th / 99.9th / max (m) | 44 / 9 798 / 56 437 / 569 933 | 102 / 3 047 / 4 642 / 16 723 | 62 / 3 015 / 5 777 / 9 778 |
| Nodes with over 10 km of cover | 52 441 | 166 (the cap walls) | 0 |
| Nodes over 12 km under the sea at the end | 17 259 (bare pits) | 161 (an impact basin) | 144 (the same basin) |
| Laid by the talus and peak law (km³) | 2.3 × 10⁸ | 2.9 × 10⁸ | 3.0 × 10⁵ |
| The highest land over the sea | 8 839 m (the cap) | 8 845 m (the cap) | 4 493 m |
| Packages a node, the record (max) | 6.39 (196) | 0.78 (51) | 0.70 (22) |
| Over 127 packages / over 65 535 m / bases over 32 km off the ground | 18 717 / 2 468 / 11 225 | 0 / 0 / 0 | 0 / 0 / 0 |
| The record raw / Rice / deflate (MB) | 312 / 112 / 54 | 77 / 41 / 26.5 | 72 / 29.6 / 22.4 |
| Hard contacts on a node line / a node's edge (chance 5.1 / 5.0 %) | 16.8 / 3.8 % | 10.1 / 9.0 % | 11.1 / 7.3 % |
| The drawn coast (control) on a node line | 6.6 % | 8.0 % | 17.1 % (the platforms at the sea) |
| The sea, first → last pass (over the ladder radius) | 2 862 → 2 964 m (+102) | 2 862 → 3 501 m (+639) | 2 862 → 2 937 m (+75) |
| The land's share of the globe at the end | 34.4 % | 34.6 % | 29.3 % |
| The land: mean / median height over the sea; over 1 km | 472 / 297 m; 11.5 % | 417 / 242 m; 10.2 % | 402 / 220 m; 10.5 % |
| Ground within 1 m of the sea's level | 0.03 % of the globe | 0.25 % | 1.37 % |
| The land bare of cover | 66.3 % | 55.2 % | 68.0 % |
| The rock to the sea / the sink's take (km³) | 1.33 × 10⁹ / 9.6 × 10⁸ | 1.43 × 10⁹ / 3.6 × 10⁸ | 6.7 × 10⁸ / 5.3 × 10⁸ |
| Law 4 laid / its new land (node-passes) | 1.49 × 10⁹ km³ / 2.6 M | 1.16 × 10⁹ / 5.5 M | 7.8 × 10⁸ / 0 (5.4 × 10⁸ moved on to room) |
| R1: the bare platforms' median over the sea, end / time-mean | 372 / 1 793 m | 327 / 1 695 m | 305 / 1 734 m |

What the readings say:
- **S0's sea held for the wrong reason.** Its sink carried down 9.6 × 10⁸ km³, most of it rock that was not there: it deepened
  the ocean by digging into its floor. Cure (a) alone let the sea rise 639 m (B225's problem back). With the bound too, the sea
  holds (+75 m): law 4 no longer raises new land at the mouths that the rivers cut and hand back to the sea pass after pass
  (S0 2.6 million node-passes of new land, cure (a) 5.5 million, now none), so half as much rock reaches the sea and the sink
  takes 5.3 × 10⁸ km³ of real cover.
- **The land is smaller** (29.3 % of the globe against 34.4 %), its heights a little lower; the walls are gone from the top of
  the hypsometry (4.5 km is the belts' own height).
- The dry moon (the test's `VD_COLUMN_DRY=1`, the moon's own words, 414 passes, 18 s): 0.74 formations a node, almost all one
  ejecta formation (1 225 m on average, 7.4 km at most next to the large basins), the talus a few hundred; 73 % of the nodes
  covered; 0.2 MB raw. The desert world was not solved (27.7 GB on this 24 GB Mac).

---

## 7. The SL6 ask's size

B232 Q1: "Full column, yes on measured size" — the design's estimate 55–140 MB raw and 19–90 MB coded planet-wide, 9–42 KB coded
a tile against the rows' 41 KB. MEASURED on the cured home planet [M] (`column_bench size`; deflate and xz on the same blocks):

| | Raw | The artifact's Rice coder | Deflate-6 | xz-6 |
|---|---|---|---|---|
| Planet-wide | 72.1 MB (B 17.7, counts 8.9, formations 43.2, belt words 2.3) | 29.6 MB | 22.4 MB | ~18.1 MB |
| Per 64 × 64 tile, 50th / 90th / 99th / max | 35.3 / 43.4 / 109.8 / 213 KB | 8.6 / 25.9 / — / 164 KB | 8.0 / 22.1 / 42.2 / 71 KB | — |

**The ask holds** planet-wide on any coder, and per tile to the 99th percentile on deflate. The largest tiles hold places where
the sea came and went many times (up to 22 formations a node, land and sea alternating: a real cyclic succession).

**What the record carries beyond the ask's words** ("top, age, setting, sand share, fold bit"): seven bytes a formation against
the design's five — the span to its first pass and the evaporite's share added; the setting is now the system and its fields:
the same facts, carried so that they interpolate.

---

## 8. Decisions for the owner (recommendation first)

1. **Q1 — THE PACKAGE IS A FORMATION** (one depositional system's conformable succession between unconformities; the setting as
   its fields; seven bytes) in place of the design's "a package a pass and setting". **Recommended: yes.** It brings the count
   from 6.4 to 0.70 a node and the size inside the ask, and removes the mosaic. The other choice keeps S0's form.
2. **Q2 — THE SL6 SIZE (B232 Q1's condition):** 72 MB raw, 22–30 MB coded planet-wide, 8–9 KB a tile at the median, 22–26 KB at
   the 90th percentile. **Recommended: the ask stands as ruled; the formations' coder chosen in S2** (deflate gives three
   quarters of the Rice coder's size on these streams).
3. **Q3 — TWO SYSTEMS MEET BY INTERFINGERING, NOT A LINE:** the outcrop rule draws each unit's system (land, sea, talus) against
   the systems' interpolated weights at its time, as the design already draws sand against mud (§4.1 step 5), so where the land's
   formations give way to the sea's the units interleave over a node's width. **Recommended: yes, in S2/S4**, benched first
   with the close-ups. The other choice keeps the switch halfway between two nodes.
4. **Q4 — THE RENDER STANDS:** all eight of today's stands are belt nodes worn down kilometres; none shows the column.
   **Recommended: S4 adds stands chosen by rule that hold cover** (the thickest land cover, the most formations a node, an
   evaporite basin, a shelf coast), beside today's eight.
5. **Q5 — THE BENCH'S LAW 4 AS NOW CURED GOES INTO S1** (the standing cover, the smooth lay, the sea's level bound with the
   front moving on to the nearest room) with the land at 29.3 % and the sea +75 m as readings. **Recommended: yes, after the
   graded front (§9 item 1) is benched**; the other choice keeps S0's law 4, whose numbers rest on the two defects.

---

## 9. Remaining defects

1. **THE PLATFORMS AT THE SEA** (new, from cure (b)): rock that does not fit under the sea fills whole rings of blocks exactly to
   the sea's level — 1.37 % of the globe within a metre of it (S0 0.03 %). On such flat ground the drawn coast is degenerate and
   leans on the lattice (17.1 % on a node line), and the platforms' edges on law 4's blocks. The cure to bench next: the bound as
   law 4's own obstacle problem (the blocks at the sea held there and the solve repeated, so the front below the sea is graded
   by the same diffusion) with the topset above it graded by the rivers' deposit, in place of the ring fill. ★ BENCHED
   2026-11-13: `docs/investigation/2026-11-13/graded_front.md` §1.
2. **THE NODE'S FOOTPRINT** (§3.3): a cover one node wide outcrops as a rounded blob; two systems switch halfway between nodes
   (Q3); the 8 km world's own straight rivers and coasts (B82) and the plates' straight edges (fault 4, B238).
3. **THE REBOUND UNDER WATER** divides every load by the mantle's density (air-loaded); under water the subsidence is the load
   over `ρm − ρw` (a basin fills to 1.7 × its depth, Airy's 2.5 ×). The game's rebound; registered, not touched.
4. **NO COMPACTION**: the laid rock stands at a bulk 2 400 kg/m³ at every depth (Athy's law not applied). Registered.
5. **A FORMATION SPANS A PAUSE**: a pass with no deposition and no cut stays inside the formation; its age model spreads its
   time evenly across the pause.
6. **THE OVER-SPILL VOLUME**: the deposit's walk reports 8.4 × 10¹⁰ km³ passed over closed bodies' saddles over the history
   (S0 9.1 × 10¹⁰), over a hundred times the rock that reached the sea — a count of the same rock crossing many saddles, or a book
   that grows; not read.
7. **THE BENCH'S KERNEL AT A FACE EDGE**: the close-up at node 783 (on a cube face's edge) shows a straight contact along the edge
   in every run; the bench's stencil is to be checked against the game's `vd_recipe::macro_field::catmull_rom_16` in S2.
8. **NOT DONE**: the desert world's run, the units of the design's §4.2, the 16 → 128 m rock closure; HR5 for the new bench code
   (B74).
9. **THE COPY'S CONTROL FAILS, NOT BY THIS WORK**: `the_control_is_the_games_own_solve` (run by name, 85 min) finds the copy's
   ground, water, receivers, discharge, facies and report equal to the game's, but the artifact's digest different
   (`solve_copy.rs`, the digest assertion) — the climate the artifact carries. Every path this study added is inert with the
   default laws (the shelf, the column and the stage reading are off); the suspect is the uncommitted climate-chain work in
   `vd_terrain::seasons` that the copy's climate does not mirror. Owed: the control at HEAD to place it. The column test
   (`the_column_holds_its_ground_on_the_wet_moon`, with both cures) passes: the column sums to its ground, the shelf's base is the
   column's at every node, and 3.6 × 10⁵ km³ found no room within reach on the wet moon and waited for the next pass.
   ★ CAUSE FOUND 2026-11-13 (`docs/investigation/2026-11-13/graded_front.md` §2): not the climate — the failing words were the
   wet ones, and the copy kept no lakes' record (ruling B121's `mark_lakes` / `lake_records_at`), which the artifact's digest
   folds in. Cured in the copy.

---

## 10. Files

Changed (bench only; the game's solve untouched):
- `crates/bins/src/solve_copy.rs` — law 4 and the sink read the standing cover (`Shelf::base`, `surface`, `rock`); law 4's smooth
  lay toward the bilinear floor (step 4) and the sea's level bound with the front moving on to the nearest room (step 3b; the
  readings `spilled`, `held`); the column's formations (`LAW_LAND`, `LAW_MARINE`, `Package::{first, evap}`, the unconformity flag,
  a cut's age model, `COLUMN_FORMATIONS_MAGIC`, the sink thinning the whole cover); the shelf–column base check; the stage reading
  (`Spikes`, `VD_BENCH_SPIKES=1`); the column test's `VD_COLUMN_AXIS=standard`, `VD_COLUMN_LAWS=all`, `VD_COLUMN_DRY=1`.
- `crates/bins/examples/column_bench.rs` — both column forms read; the formations' record; new modes `thick`, `spikes`,
  `history`, `pits`, `stands`, `r1`, `close`, `bypass`, `hyps`, `node`, `window`, `stack`.

Outputs (outside the repo): the scratchpad's `s0f/` — `home_cured2/` the final run (both cures), `home_cured/` cure (a) with the
formations, `moon_dry/`; readings `readings_after2.log`, `readings_after.log`, `thick_s0.log`, `spikes_s0.log`, `pits_s0.log`,
`stands_s0.log`, `r1_s0.log`, `close_before.log`; pictures `~/Downloads/voxeldust_s0_faults_2026-11-12/`.

Commands: `substance_bench cover-solve 4030111653607004909 DIR 12 0 sag,margin,foredeep,deposit,shelf,freeboard,sink,column`
(`VD_BENCH_TIMES=1`, `VD_BENCH_SPIKES=1`); `column_bench <mode> 4030111653607004909 DIR …` (planet 0 the moon).
