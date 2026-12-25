# Grain Tracking and Remapping

## Context

Marlin runs fixed-grid phase-field simulations with libtorch tensors (spatial
dimensions leading, in x, y, z order). Polycrystalline models represent grains by
order parameters (OPs); to keep the number of OPs small, multiple grains share an
OP as long as they are spaced sufficiently far apart. The grain tracker

1. detects grains (connected components where one OP is maximal and above a
   threshold),
2. tracks their identity across time steps (persistent ids, by overlap with the
   previous grain id field),
3. detects when two grains sharing an OP approach each other closer than an
   exclusion distance, and
4. moves one of them to a free OP without perturbing the solution.

The design follows MOOSE's `GrainTracker`, recast for dense-grid tensor data with
GPU-resident field operations and host-side graph/bookkeeping operations.

## User interface

The `GrainTracker` compute runs in the `[TensorComputes/Postprocess]` group:

```
[TensorComputes]
  [Postprocess]
    [tracker]
      type = GrainTracker
      op_buffers = 'eta0 eta1 eta2'  # one buffer per order parameter
      threshold = 0.1                # detection threshold
      halo_width = 4                 # exclusion distance in cells
      connectivity = minimal         # face neighbors (or 'full' incl. corners)
      interval = 5                   # run every 5 steps
      grain_id_buffer = grain_id     # optional: per-cell persistent grain id
      initial_grain_id_buffer = ic_id # optional: user grain ids for the first step
      on_conflict = error            # or 'warn'
      id_stack_type = int32          # (default) or 'int64': type of the per-OP id stacks
    []
  []
[]
```

The order parameter buffers are remapped **in place**, including old states (time
integrator history, `remap_old_states = true`). Scalar diagnostics are available
through `GrainTrackerPostprocessor` (`value_type = count | remapped | conflicts`
and the cumulative identity event counts).

`halo_width` is the remap halo in cells. A remap moves the field of a grain
within its footprint dilated by `halo_width`, so it should span the diffuse
interface (a few interface widths). Grains whose dilated footprints touch, i.e.
grains separated by a gap of at most `2*halo_width` cells, are considered
conflicting and may not share an OP. The gap is measured through whatever lies
in between (empty matrix or other grains).

### When the tracker runs

The `Postprocess` group is executed once on the initial condition and once at
the end of every MOOSE time step (every `interval`-th of these executions for
the tracker). It is **not** executed between the substeps of the tensor solver:
all `substeps` of a time step run with a fixed assignment of grains to order
parameters. Detection, identity tracking, remapping and the property fields
therefore see the state once per time step.

This sets the time step: between two tracker executions a grain boundary must
move less than the margins the tracker works with. Two grains on the same OP
are at least `2*halo_width` cells apart after a tracker execution, and they
merge if they close that gap before the next one; a per-OP property field
covers a grain's footprint dilated by `halo_width`. Choose `dt` (= `substeps`
times the solver substep) such that boundaries move at most about `halo_width`
cells per time step, and reduce `dt`, not `substeps`, to track more often.

### Parallelism and periodicity

The tracker treats exactly the directions listed in `Domain/periodic_directions`
as periodic. Spectral (FFT) solves are periodic by construction, so list the
directions there; otherwise grains crossing the boundary are tracked as
separate grains and are not kept apart across it (the tracker prints a notice).

- **Serial (any parallel mode):** periodicity (from `Domain/periodic_directions`)
  is handled by in-tensor wrap in all stages.
- **Distributed modes (REAL_SPACE, FFT_SLAB, FFT_PENCIL):** the tracker
  assembles its own work tensor (the owned region plus a `2*halo_width+1` cells
  wide ring, which must not exceed the owned extent of a rank)
  and fills the ring with a ghost exchange
  (`HaloCommunication::exchangeGhostTensor`, which derives the neighbor topology
  generically from the per-rank owned boxes and is also what
  `TensorProblem::exchangeGhostLayers` delegates to). Grains are stitched across
  rank boundaries (and periodic boundaries), and only the owned region is written
  back. The ring on a non-periodic physical face is left at zero, so the tracker
  requests no ghost layers from the problem and needs no boundary conditions on
  the order parameters; REAL_SPACE runs may be non-periodic. Every rank computes
  the identical global grain list deterministically (no coordinator rank), and
  the results match serial runs.
- **Replicated layouts** (every rank owns the full domain) fall back to the
  serial path on each rank.

## Algorithm

All stages operate on the stacked field `eta` ([*spatial*, n_op]) assembled from
the op buffers, cropped to the owned region plus the ghost ring.

1. **Masks (device):** per OP `c`: `argmax(eta) == c & max(eta) > threshold`.
   The ring on non-periodic physical faces is zero (below the strictly positive
   threshold), so no grain extends into it.
2. **Connected component labeling (device):** one pass for all OPs
   (`labelColoredComponents`). Every foreground cell starts with its flat
   index as label; each sweep pulls the smallest label from the neighbors *of
   the same color* (optional periodic wrap via `torch::roll`) and then follows
   the labels as pointers to the cells they name (pointer jumping), so the
   number of sweeps grows far slower than the component diameter. The labels
   are compacted to contiguous ids grouped by color.
3. **Global numbering:** per-rank per-OP component counts are allgathered;
   prefix sums give globally unique label ids without communication of the grids.
4. **Moments (device):** per-label volume and coordinate sums over *owned* cells
   in global coordinates. For periodic dimensions, circular sums
   (sin/cos of the angle-mapped coordinate) are accumulated; all moments are
   additive and are combined with a single `MPI_Allreduce`. Volume-weighted
   circular means give exact centroids for wrap-spanning grains.
5. **Seam stitching:** the label grid is ghost-exchanged
   (`HaloCommunication::exchangeGhostTensor`, which also wrap-copies periodic
   single-partition dimensions and leaves non-periodic faces untouched). Cells in the halo where the pre- and
   post-exchange labels differ yield equivalence pairs; pairs are allgathered and
   merged with a union-find into dense grain ids (deterministic: ordered by
   smallest label).
6. **Canonical numbering and persistence:** grains are renumbered by their
   smallest global cell index (an `MPI_MIN` reduction) and matched to the
   previous step by overlap; see *Grain identity across steps* below.
7. **Proximity graph (device):** the grain id grid is distributed over one
   channel per OP (`stackColorLabels`) and every channel is expanded by
   `halo_width` with breadth-first label fronts (first-arrival ownership, never
   overwritten). Channel `c` of this **per-OP id stack** holds, for each cell
   within `halo_width` of a grain of color `c`, the id of that grain. Because
   every color is dilated in its own channel, grains are dilated *through* the
   grains of other colors; a single id grid cannot do this in a dense
   polycrystal, where there is no background to expand into. Two kinds of pairs
   form the graph (`proximityPairs`), both with the same reach of a gap of
   `2*halo_width` cells:
   - same color: neighboring cells of a channel hold different ids (the
     dilated footprints touch);
   - any color: the stack expanded further to `2*halo_width+1` reaches a cell
     owned by another grain.

   Pairs are evaluated on owned cells only (the local expansion is exact there
   given the `2*halo_width+1` ring) and allgathered into the global graph.
8. **Recoloring (host):** deterministic greedy coloring that keeps the current OP
   where possible and otherwise assigns the smallest OP not used by any neighbor;
   grains are visited largest-first. Unresolvable conflicts (more mutually close
   grains than OPs) are reported via `on_conflict = error | warn`.
9. **Remap (device):** only grains whose OP changed are touched. The footprint
   of a moved grain is where its id appears in its channel of the per-OP id
   stack, i.e. the grain dilated by `halo_width` *including its diffuse
   interface tail inside neighboring grains*. There the old channel value is
   zeroed and max-combined into the new channel; all moves are simultaneous.
   Since values only change channel, the sum over all OPs is unchanged in every
   cell. Cells outside moved footprints are bit-identical untouched. Old states
   are remapped with the same mapping, and the id stack itself is permuted the
   same way. When nothing changed the field is not written at all.

## Grain identity across steps

Within one tracking step grains carry dense ids 0..N-1, numbered in ascending
order of each grain's smallest global cell index (`sortGrainsByMinIndex`). This
numbering depends on the field only, not on the labeling order or the domain
decomposition, so all tie breaks downstream and the order in which new ids are
issued are identical in serial and parallel runs.

Stable identity is the `persistent_id`, maintained by `matchByOverlap`. The
tracker keeps the persistent id of the grain owning each cell from the previous
tracking step (`GrainTracker::getGrainIds()`, owned region, on the device).

1. **Overlap counts (device):** `computeOverlaps` counts the cells shared by
   every (current grain, previous id) pair. Only owned cells are involved, so
   no ghost exchange is needed; the counts are summed over the ranks.
2. **Candidates:** every current grain is a candidate for the previous id it
   shares most cells with.
3. **Keeper:** a previous id is kept by its candidate with the largest overlap.
   The other candidates **split** off it: they receive a new id and record the
   previous id as `parent_id`.
4. **No overlap:** a current grain that overlaps nothing is matched by centroid
   (mutually nearest, within `tracking_tolerance` cells and
   `tracking_volume_ratio`) against the previous grains that overlap nothing
   either. This covers small grains that moved further than their own size
   between tracking steps. Without such a match the grain is **nucleated**.
5. **Lost ids:** a previous id that no current grain keeps was **absorbed** (it
   overlaps a current grain; the event names the grain holding most of its
   former cells) or **vanished** (no overlap).

New ids come from a monotone counter, so ids are never reused. The events of
the last tracking step are available through `GrainTracker::getEvents()`, the
cumulative counts through `GrainTrackerPostprocessor`
(`value_type = nucleated | split | absorbed | vanished`).

Overlap tracking is robust as long as a grain still overlaps its own previous
footprint more than any other grain does; choose `interval` such that boundary
migration per tracking interval stays below the size of the smallest grains of
interest. Unlike centroid matching it is not disturbed by shape changes, by
neighbors disappearing, or by grains that span a periodic direction.

### Seeding ids from a grain id map

`initial_grain_id_buffer` names a buffer with one grain id per cell
(non-negative integers, negative where there is no grain), typically written by
the initial condition or read from a microstructure file. It takes the place of
the previous id grid in the first tracking step, so grains receive the ids of
the map through the same overlap rules: if several detected grains share an id
of the map, the largest keeps it and the others become split children; grains
outside the map are nucleated with ids above the largest id of the map.
Without the map, ids are issued in the canonical grain order.

There is intentionally no remap-coupling in identity bookkeeping: the OP a
grain occupies is always re-detected from the field (argmax), never inferred
from the previous step's color assignment, so a tracking mismatch can never
read a grain from the wrong channel during remapping.

Tracker state is not checkpointed (Marlin tensor buffers are not restartable
either); after a restart ids are re-seeded.

### Memory of the id stacks

The per-OP id stacks hold one id per OP and cell and dominate the memory of a
tracking step: the stack expanded by `halo_width` and the persistent per-OP
stack kept between steps. The stacks are built, expanded and searched for
pairs one channel at a time, so the temporaries of these operations have the
size of a single channel; in particular the stack expanded to `2*halo_width+1`
for the cross-colour pairs never exists as a whole. By default (`id_stack_type = int32`) they are stored as 32 bit integers,
half the memory of `int64`; the results are identical as long as all grain ids
are below 2^31, which the tracker checks (use `int64` beyond that). Index operations convert one channel at a time, so
an int32 stack never exists as a whole in int64. The dominant grain id grids
and the labels stay int64.

## Per-grain properties

Besides the dominant grain id per cell, the tracker keeps the **per-OP
persistent id stack** (`GrainTracker::getOpGrainIds()`, `[*owned, n_op]`):
channel `c` holds the persistent id of the grain occupying OP `c` within
`halo_width` of each cell, after remapping. It is the per-OP id stack of the
remap step, which is permuted together with the order parameters. Inside a
grain boundary it identifies both adjacent grains, each through its own OP.

`GrainProperty` (Postprocess group, runs after the tracker) attaches a
`k`-component property to the persistent ids and writes it as fields:

```
[TensorComputes]
  [Postprocess]
    [tracker]
      type = GrainTracker
      op_buffers = 'eta0 eta1 eta2'
      initial_grain_id_buffer = ic_id
    []
    [orientation]
      type = GrainProperty
      grain_tracker = tracker
      source = random_quaternion        # or constant | random | file
      op_buffers = 'q0 q1 q2'           # per-OP fields
      grain_buffer = q                  # dominant grain field (optional)
    []
    [theta01]
      type = GrainMisorientation
      buffer = theta01
      quaternion_a = q0
      quaternion_b = q1
      symmetry = cubic
    []
  []
[]
```

- A grain gets its value once, when its id first appears. Split children
  inherit from their parent; other grains draw from the source. `file` reads
  rows `id v1 ... vk` and pairs with `initial_grain_id_buffer`; the random
  sources hash (seed, id, component), so they are independent of the domain
  decomposition and of the order in which grains appear.
- Per-OP fields are `table[op_ids[..., c]]`, the dominant grain field is
  `table[grain_ids]` (device gathers); cells without a grain hold
  `background_value`.
- The fields are refreshed in every tracking step, after the remap, so a
  property follows its grain to its new OP in the same step. A property
  weighted field `sum_c eta_c * p_c` is therefore independent of the OP
  assignment (tested in `grain_tracker_properties.i`).
- `GrainMisorientation` turns two quaternion fields into a (cubic
  disorientation) angle field for misorientation dependent models.
- `GrainTrackerData` (VectorPostprocessor) outputs the per-grain table: id,
  parent, OP, volume, centroid, property values.

The per-OP fields cover a grain's footprint dilated by `halo_width`. With
`interval > 1` a boundary may migrate by `halo_width` minus the interface half
width between tracking steps before the fields no longer cover the interface.

## Output fields

Writing one field per order parameter is rarely affordable in large runs.
Three scalar fields describe the polycrystal instead:

- the persistent id of the dominant grain: the tracker's `grain_id_buffer`
  with `grain_id_buffer_type = int32` (or `int64`; the default `float` is
  usable in parsed expressions),
- the index of the dominant order parameter (`DominantOrderParameter`,
  integer),
- the order parameter overlap `sum_{i != j} eta_i eta_j`
  (`GrainBoundaryOverlap`), which is zero inside the grains and positive in
  the grain boundaries.

Both computes take the order parameter buffers and an optional
`grain_tracker`, which makes them run after the tracker has remapped grains.
Put them in `TensorComputes/Postprocess` and list the three buffers in an
`XDMFTensorOutput`; `polycrystal_3d.py --xdmf` generates such an input.

## Library layer

`GrainRemap` (in `include/utils/GrainRemap.h`) provides the building blocks as
free functions operating on plain tensors plus a `Geometry` descriptor
(owned extents, global extents, global offset, halo padding, periodicity):

- `computeCellColors`, `labelColoredComponents` (`computeColorMasks`,
  `labelConnectedComponents`, `buildGlobalContiguousLabels` for single masks)
- `expandLabels` (breadth-first, portable shift-max implementation — no pooling
  ops, works for int64 on CPU/CUDA/MPS), `stackColorLabels`, `proximityPairs`
- `computeComponentMoments`, `detectSeamEquivalences`, `mergeLabels`,
  `finalizeGrains` (circular-mean centroids)
- `computeComponentMinIndex`, `sortGrainsByMinIndex`, `computeOverlaps`,
  `mergeOverlaps`, `matchByOverlap`, `mutualNearestMatches`, `buildAdjacencyLists`,
  `greedyRecolor`, `applyLabelMap`, `remapOrderParameterStack`, `remapIdStack`
- `runRemapStep`: complete serial pipeline (used by unit tests and useful for
  scripting); the distributed pipeline lives in the `GrainTracker` compute.

`ComponentMoments` is `pack()`/`unpack()`-able for MPI reductions.

## Example

`examples/grain_tracker/polycrystal.py` generates an isotropic grain growth
input with fewer order parameters than grains (`polycrystal.i`: 24 grains on 8
OPs, 128^2 cells), with tracker, a random orientation per grain, and the
per-grain table. Against a reference run with one OP per grain the tracked run
gives the same grain count at every step, per-grain volumes within one cell
and centroids within 0.07 cells after 16000 solver substeps (24 -> 16 grains).

`examples/grain_tracker/polycrystal_3d.py` generates the three dimensional
counterpart for a large GPU: by default 1200 grains on 24 OPs in 256^3 cells
(`polycrystal_3d.i`), initialized on the device by `PolycrystalVoronoi`, whose
grain ids seed the tracker. On the initial condition the tracker moves about a
fifth of the grains to resolve the proximity conflicts the initial coloring
leaves. Options scale the case (`--grains 5000 --nx 400 --ops 26`).

`--solver explicit_fd` and `--solver implicit_fd` write the same problem for
the finite difference solvers (`RealSpaceForwardEuler`, and `ImplicitFDSolver`
with a lagged or, with `--nonlinear`, iterated bulk term), which run in
`REAL_SPACE` parallel mode with halo exchange instead of distributed FFTs.
`--time-order 2` selects the second order spectral predictor/corrector or BDF2.
The explicit scheme is stable up to a solver step of about 0.033 for the
default model parameters (`--dt 2.5 --substeps 80`).

`polycrystal_3d.py --grains 9600 --nx 512` writes `polycrystal_3d_512.i`
(9600 grains, 512^3 cells), which needs more than one large GPU: one MPI rank
per GPU, `Domain/parallel_mode=FFT_SLAB` and `Domain/gpu_aware_mpi=true`.
Measured on NVIDIA H200 GPUs (141 GB) in single precision with 24 OPs, for 50
time steps of 200 substeps:

| Case | GPUs | Memory per GPU | Time per substep | Wall time | Grains |
| - | - | - | - | - | - |
| 256^3, 1200 grains | 1 | 24 GB | 0.040 s | 7 min | 1200 -> 435 |
| 256^3, 1200 grains | 2 | 18 GB | 0.064 s | 11 min | 1200 -> 435 |
| 512^3, 9600 grains | 2 | 134 GB | 0.45 s | 76 min | 9600 -> 3476 |

All three runs finish without conflicts, spurious nucleations or a rising grain
count, and conserve the total volume. On the initial condition the tracker
moves about a fifth of the grains (1814 of 9600). The memory is what
`nvidia-smi` reports and includes memory cached by the allocator; plan for
about 2 GB per million cells of a rank.

The results do not depend on the number of ranks beyond round-off: the 256^3
case on two GPUs matches the single GPU run to 1e-6 in the integral of the
sum of squares and ends with the same 435 grains (single precision; one extra
single-cell split event late in the run). One GPU is faster while the case
fits. Without GPU-aware MPI every transform copies the fields through the
host, which made the 512^3 case 45 times slower (20 s per substep).

The remap moves the order parameter buffers and their old states. History that
a time integrator keeps of *derived* buffers (e.g. nonlinear terms in
reciprocal space for multi-step predictors of order > 1) is not remapped; it
is inconsistent for the first substep after a remap.

## Testing

- Unit tests (`unit/src/GrainRemapTest.C`) cover each building block: wrap-aware
  labeling, first-arrival expansion, exact moments (incl. owned-region cropping,
  global offsets, and periodic centroids), seam equivalence detection and
  merging, deterministic recoloring with conflict reporting, non-destructive
  remapping, persistence matching (periodic, volume guard), and end-to-end
  scenarios: close same-OP grains are separated (incl. across periodic
  boundaries and in 3D), far grains share OPs with a bit-identical field.
- Regression tests (`test/tests/grain_tracker/`) exercise the input-file
  interface in 2D, 3D, with periodic boundaries, and in REAL_SPACE and FFT
  parallel runs: isolated grains, a dense polycrystal (remap through a thin
  grain, sum of OPs conserved), identity tracking with a user grain id map
  (ids identical in serial and parallel), and per-grain properties (fields
  following the grains through remaps, per-grain table), a solver coupled
  grain growth run with fewer OPs than grains, and the `PolycrystalVoronoi`
  initial condition in 3D (same grains in serial and parallel).
- `unit/src/VoronoiTessellationTest.C` checks the tiled nearest/second nearest
  seed search against a brute force search (2D/3D, periodic or not, blocks
  reaching outside the box), the seed generator and the balanced coloring.

## Future work

- Coarse-grid tracking for large domains (see `grain_remap_coarsening.md`):
  run labeling/tracking on a block-reduced grid and upsample the grain id map.
- Checkpointing of the tracker state together with the tensor buffers.
