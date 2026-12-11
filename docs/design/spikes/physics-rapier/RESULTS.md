# The spike's results files

The bench for step 0 of the physics track (ruling PH8). The design that reads these numbers:
`docs/investigation/2026-12-11/physics_design.md` (§15). All runs: 2026-12-11, one machine (Apple M4 Pro,
14 cores, with other work on it). Each time in these files is a reading, not a bound.

## How to build and run

```text
cargo build --release --locked --offline                               # WITHOUT the engine's determinism feature (the default)
cargo build --release --locked --offline --features engine-determinism # WITH it
SPIKE_CLUSTERING=off ./target/release/spike-physics-rapier all         # every question, contact clustering off
./target/release/spike-physics-rapier all                              # the same, with the engine's default clustering
```

The program's own first line says which build made a file and which clustering it ran with. The first two
files carry a hand-written header above that line, and their program line says only "enhanced-determinism".

## The files

| File | Build | Command | What it holds |
|---|---|---|---|
| `results_clustering_off.txt` | WITH the feature | `SPIKE_CLUSTERING=off … all` | The first full run. The three reviews of the design's Revision 2 cite its line numbers. |
| `results_clustering_on.txt` | WITH the feature | `… all` | The same, with the engine's default clustering. |
| `results_nofeature_clustering_off.txt` | without | `SPIKE_CLUSTERING=off … all` | The full run in the build that the design proposes since the reviews. |
| `results_nofeature_clustering_on.txt` | without | `… all` | The same, with the engine's default clustering. |
| `results_friction_variants.txt` | without | `SPIKE_CLUSTERING=off [variant] … k4m`, nine times | K4 on a mesh under nine solver settings (`SPIKE_PGS`, `SPIKE_STAB`, `SPIKE_FRICTION_BIAS`, `SPIKE_SUBSTEPS`, `SPIKE_RECYCLING`, `SPIKE_COULOMB`). None removes the low friction. |
| `results_k7f.txt` | without | `… k7f` | K7f: the face's size (6 × 4 m to 30 × 20 m) and a hull of pieces on a flat mesh; clustering on, then off, in one run. |
| `results_k7f_shift.txt` | without | `SPIKE_SHIFT_Y=… SPIKE_SHIFT_Z=… … k7f`, three times | The control for K7f: the same bodies at three other places on the mesh lines. |
| `results_x4_clustering_off.txt`, `results_x4_clustering_on.txt` | without | `[SPIKE_CLUSTERING=off] … x4` | The numerics reviewer's friction runs: the grid turned, other cell sizes, the box turned, more solver work. |
| `results_x4_slab_clustering_off.txt`, `results_x4_slab_clustering_on.txt` | without | `[SPIKE_CLUSTERING=off] X4_ONLY="slab" … x4` | The reviewer's control on ONE flat collider: a box whose footprint is not square, turned to its motion, drifts sideways. |
| `results_x4_coulomb_clustering_off.txt` | without | `SPIKE_CLUSTERING=off X4_ONLY="Coulomb" … x4` | The same rows with the engine's "Coulomb" friction model. |
| `results_x7_clustering_off.txt` | without | `SPIKE_CLUSTERING=off … x7` | The reviewer's depth measure for a fast body: how deep a body is under the ground at a tick's end. |
| `results_x7t_clustering_off.txt` | without | `SPIKE_CLUSTERING=off … x7t` | The reviewer's trace of one hull's dive, tick by tick. |

## What the two builds show

- K2 (the same inputs give the same record bytes): PASS in both builds, and the hashes are EQUAL between the
  builds.
- Every verdict and every PHYSICS reading of `all` is equal between the two builds, except ONE reading in each
  clustering setting: a hull's 10 s slide at 40.8° on a mesh, a slope at the friction's threshold
  (clustering off: 9 637.791 mm with the feature, 9 576.886 mm without; clustering on: 6 417.482 mm and
  5 862.631 mm). So the feature is not bit-neutral on this machine, and no verdict depends on it.
- The TIMES are not equal. The machine carried other work: its load average was 12 to 61 at the ends of the
  four full runs, and a mesh build took up to 1.7 times as long in the two runs with the feature. The design
  states each time as the range over the four full runs.
- The numerics reviewer made the x4 and x7 runs first in a copy that had the feature. The runs here, without
  it, give the same digits in the slab, "Coulomb" and x7 files.

## What changed in the program after the first two files

Only additions: the solver variables, the sub-commands `k4m`, `k7f`, `x4`, `x7`, `x7t`, the cargo feature
`engine-determinism` (off by default), and the first line's text. No bench case of the first two files changed.
