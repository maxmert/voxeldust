# The ground materials' sources — the first picks (B178 Q7; the surface design §6.1, §9)

The owner (2026-11-03): *"All textures there are high quality, so please pick yourself. I will judge the final view in window,
so later we might change some of the textures if doesn't look well."* The picks below were made from the CC0 photo-scans of
natural surfaces on Poly Haven and ambientCG (the candidates page of 167 scans; procedural and man-made materials left out),
for STRUCTURE and SCALE — the import tool normalises every scan's mean colour to its substance's law colour (§6.1), so the
scan's own hue is not the choice. Every pick is CC0 1.0; each is listed in THIRD_PARTY_NOTICES when it ships (packed, never
as raw files). The window's look decides; a pick that does not read well is replaced.

| Material (§6.1) | Pick | Source | Real size | Why this scan |
|---|---|---|---|---|
| Basalt / gabbro | Dark Rock | Poly Haven `dark_rock` | 2.42 m | a black, jagged volcanic face |
| Granite / andesite / quartzite | Rock Boulder Dry | Poly Haven `rock_boulder_dry` | 1.8 m | pale, granular, jointed |
| Sandstone | Cliff Side | Poly Haven `cliff_side` | 1.83 m | bedded sedimentary layers |
| Limestone / marble | Marble Cliff 05 | Poly Haven `marble_cliff_05` | 20.0 m | a grey cracked cliff at a large scale |
| Shale / slate | Dark Rock 02 | Poly Haven `dark_rock_02` | 2.0 m | dark, layered, fissile |
| Weathered rock face | Rock Face 03 | Poly Haven `rock_face_03` | 2.7 m | general mountain rock |
| Soil — young, stony | Ground 109 | ambientCG `Ground109` | 2.8 m | a thin soil with stones |
| Soil — moderate | Dirt Aerial 02 | Poly Haven `dirt_aerial_02` | 20 m | a large area, ~2.4 mm a pixel at 8K |
| Soil — developed | Brown Mud Dry | Poly Haven `brown_mud_dry` | 1.3 m | a dark brown soil |
| Soil — strongly weathered | Red Dirt Mud 01 | Poly Haven `red_dirt_mud_01` | 1.5 m | a red, iron-rich soil |
| Gravel / scree | Gray Rocks | Poly Haven `gray_rocks` | 1.8 m | angular fragments |
| Alluvium / mud | Brown Mud 02 | Poly Haven `brown_mud_02` | 1.3 m | wet river mud |
| Sand | Aerial Beach 01 | Poly Haven `aerial_beach_01` | 30 m | a rippled beach at a large scale |
| Salt crust | Mud Cracked Dry 03 — A STAND-IN | Poly Haven `mud_cracked_dry_03` | 1.5 m | the salt pan's polygon pattern; replaced by a salt-flat scan if it does not read as salt |
| Snow (the season layer) | Snow 02 | Poly Haven `snow_02` | 2 m | fresh, powdery |
| Regolith (airless bodies) | Moon 01 | Poly Haven `moon_01` | 3.1 m | the lunar surface |
| Glacier ice | — TO BUY | — | — | CC0 holds only procedural ice |

**The first textured step (M1)** draws today's three paints — rock, soil, snow — with Rock Face 03, Dirt Aerial 02 and
Snow 02; the others enter as the substance laws give their shares (L1–L2).

**The second scale (built 2026-11-04, ruling B182):** each class's large-period aerial scan, imported as a variation at a
neutral mean (`macro_rock` = Poly Haven `rocky_terrain`, 90 m; `macro_soil` = `dirt_aerial_03`, 25 m; `macro_snow` =
`snow_field_aerial`, 80 m; all CC0, MD5-checked into the library), read as a LUMINANCE ratio so the law colours' hues stay the
laws'. Still noted: `rocky_terrain_02` and `_03` (variants).

**The buy list now:** glacier ice; salt crust if its stand-in fails the window's look. Each bought scan: a natural surface,
seamless, 4K or more, the full PBR set, a licence for use outside its home engine (Fab Standard, the Unity Asset Store's EULA).

**The library** (outside git): `/Users/maxim/Projects/my/voxeldust-assets/` — `cc0/<source>/<id>/` holds each scan's maps at
4K as downloaded (colour, OpenGL-convention normal, roughness, ambient occlusion, displacement); the import tool reads it and
writes the packed arrays the client ships.
