# The sand's kinds: CC0 scans by type (2026-11-09)

The owner: *"Also find good sand textures if you haven't yet. Sand can and probably should be different types."* A
read-only search of Poly Haven (its API, 869 textures), ambientCG (its API), cgbookcase, TextureCan and ShareTextures; previews
only, nothing imported. Every listed Poly Haven and ambientCG scan carries colour, normal, roughness, AO (ambientCG's
Ground057 none) and displacement at 8K or more. ambientCG often states no tile size (`?`): an estimate from the grains or
ripples, to be measured at import. The import normalises each scan's mean colour to its substance's law colour, so a cast
matters less than the structure and the contrast inside the scan.

## The types the laws can tell apart

Sand is what its source rock and its waves make it: (1) pale quartz-feldspar sand from granite and sandstone, fine to medium;
(2) black sand from basalt; (3) white carbonate shell and coral sand in warm seas; (4) coarse sand and shingle on steep,
high-energy coasts; (5) wind-rippled dune sand; (6) wet sand, swash and tidal flats.

## Candidates

| Type | Candidate | Size | Look | Defects |
|---|---|---|---|---|
| 1 | PH `aerial_beach_01` (today's) | 30 m | wind ripples | none |
| 1 | PH `coast_sand_01` (today's) | 15 m | gritty sand with pebbles | none |
| 1 | **ACG `Ground055S`** | 1.5 m, 16K | clean pale dry sand, ripples | the ripples directional |
| 1 | PH `aerial_beach_02` | 20 m | smooth, moist patches | low height detail, grey-violet cast |
| 1 | PH `coast_sand_02` | 15 m | coarse, stony | none |
| 1 | PH `dense_sand` | 1.8 m | crusted, compact | faint prints |
| 1 | ACG `Ground058` | ? | gritty, pinkish | busy |
| 1 | PH `sand_03`; ACG `Ground054`, `Ground080`, `Ground027`, `Ground052` | — | — | REJECTED: trampled, footprints |
| 2 | PH `coast_sand_05` (stand-in) | 25 m | dark grey compacted sand | not black sand: no glossy grains or mineral streaks |
| 2 | PH `low_tide_rocks` | 2.17 m | dark wet grit with pebbles | — |
| 2 | PH `sand_02` | 2.14 m | dark gritty sand | REJECTED: footprints |
| 3 | **ACG `Ground060`** | ? (~1.5–2 m) | white sand with shell grit | low relief |
| 3 | **ACG `Ground056`** | 1.6 m | wet, razor-clam shells and fragments | small sticks |
| 3 | ACG `Shells001` | ? (~1 m) | shell bank | — |
| 3 | PH `shell_floor_01` | 3 m | grey broken shells | — |
| 3 | PH `coast_sand_03` | 3 m, 16K | coarse coral grit with pebbles | — |
| 3 | PH `coral_mud_01`, `coral_ground_02` | 2 m | reef-flat rock and rubble, not sand | — |
| 4 | **PH `ganges_river_pebbles`** | 2.16 m, 16K | rounded mixed pebbles: a shingle beach | slight damp sheen |
| 4 | **ACG `Gravel041`** | ? (~1 m) | fine rounded beach shingle | — |
| 4 | PH `clean_pebbles` | 2 m | pea gravel | — |
| 4 | PH `dry_river_pebbles` | 2 m | river cobbles, too angular for a beach | — |
| 4 | ACG `Gravel036S` | 16K | riverbed grit | — |
| 4 | ACG `Ground062S` | 1.6 m | sand with pebbles | — |
| 4 | cgbookcase `beach-gravel-01` | — | — | REJECTED: 2K at most |
| 5 | **ACG `Ground055L`** | 3 m, 16K | wind ripples | the same scan family as `Ground055S` |
| 5 | PH `gravelly_sand`, `sandy_gravel_02` | ~2.5 m, 16K | stony desert floor, not dune | — |
| 5 | PH `red_sand` | 3 m | — | REJECTED: scuffs, tyre marks |
| 5 | ACG `Ground089` | ? | — | flat, low detail |
| 5 | ACG `Ground093B/C`, TextureCan `ground_0043` | — | — | REJECTED: procedural |
| 6 | PH `damp_beach_sand`, `damp_beach_sand_02` (today's) | ~2 m | damp compact sand | smooth, low height detail |
| 6 | **ACG `Ground061`** | ? (~2 m), 16K | wet ripples | — |
| 6 | **ACG `Ground059`** | 1.8 m | tidal-flat ripples | — |
| 6 | ACG `Ground057` | ? | wet, smooth | no AO |
| 6 | PH `damp_sand` | 2.04 m | — | REJECTED: footprints |
| 6 | PH `coast_sand_04` | 3.94 m | damp, with debris | — |
| 6 | ACG `Ground083`, `Ground029` | ? | algal tidal mud; grey beach mud | green cast; clumpy |

## Recommended picks

1. Pale beach: keep `coast_sand_01` and `aerial_beach_01`; add `Ground055S` as the near-eye dry sand (the cleanest dry
   sand with no prints).
2. Black sand: no CC0 scan; `coast_sand_05` a stand-in under the dark law colour until bought.
3. Carbonate: `Ground060` (dry white), `Ground056` (the wet shell strandline), `Shells001` (a shell bank); `coast_sand_03`
   coarse coral sand.
4. Shingle: `ganges_river_pebbles` (cobble) and `Gravel041` (fine).
5. Dune: `Ground055L` near the eye with `aerial_beach_01` at the large scale (one scan family with type 1's pick: beach
   and dune differ near the eye mostly by colour and form).
6. Wet: today's two, with `Ground061` (swash ripples) and `Ground059` (tidal flats); `aerial_beach_02` a 20 m wet
   second scale.

## The buy list (B178 Q7)

Black volcanic sand, dry and wet (candidates: CGAxis Black Beach Sand 6086 and Wet Black Sand 6088; Fab Iceland scans,
colour unconfirmed). Optional: a seaweed strandline (no CC0 scan), a close-range dune scan outside the 055 family (Fab
Megascans Thai Rippled Sand, Windswept Sand; unverified).

## Two things that bind the use

- THE RIPPLES' DIRECTION: the ripple scans (`Ground055S/L`, `Ground059`, `Ground061`, `aerial_beach_01`) are strongly
  directional; on the chart-free mapping they lie every way unless the wind law turns them.
- FOOTPRINTS: most close-range beach scans carry them, which an unvisited world cannot.
