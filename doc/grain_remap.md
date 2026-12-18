# Grain Tracking and Remapping

## Context

Marlin runs fixed-grid phase-field simulations with libtorch tensors (spatial
dimensions leading, in x, y, z order). Polycrystalline models represent grains by
order parameters (OPs); to keep the number of OPs small, multiple grains share an
OP as long as they are spaced sufficiently far apart. The grain tracker

1. detects grains (connected components where one OP is maximal and above a
   threshold),
2. tracks their identity across time steps (persistent ids),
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
      on_conflict = error            # or 'warn'
    []
  []
[]
```

The order parameter buffers are remapped **in place**, including old states (time
integrator history, `remap_old_states = true`). Scalar diagnostics are available
through `GrainTrackerPostprocessor` (`value_type = count | remapped | conflicts`).

`halo_width` is the remap halo in cells. A remap moves the field of a grain
within its footprint dilated by `halo_width`, so it should span the diffuse
interface (a few interface widths). Grains whose dilated footprints touch, i.e.
grains separated by a gap of at most `2*halo_width` cells, are considered
conflicting and may not share an OP. The gap is measured through whatever lies
in between (empty matrix or other grains).

### Parallelism and periodicity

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
2. **Connected component labeling (device):** iterative minimum-label propagation
   (Bellman-Ford style) per OP with optional periodic wrap (`torch::roll`),
   followed by compaction to contiguous ids.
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
6. **Persistence:** see *Grain identity across steps* below.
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

Within one tracking step grains carry dense ids 0..N-1 (an artifact of the
labeling order, not stable). Stable identity is provided by the
`persistent_id`, maintained by `matchPersistentGrains`:

1. Every grain is characterized by its volume-weighted centroid (in global cell
   coordinates, exact even for grains spanning periodic boundaries via the
   circular-mean moments) and its volume.
2. The full distance matrix between the current grain list and the previous
   step's list is evaluated with **minimum-image distances** on periodic
   dimensions, giving for each current grain its nearest previous grain and
   vice versa.
3. A pair is matched only if it is **mutually nearest** (each is the other's
   closest), the distance is within `tracking_tolerance` (cells), and the
   volume ratio is within `tracking_volume_ratio`. Mutual nearestness makes the
   matching one-to-one without a global assignment solve; the guards reject
   coincidental proximity of a nucleated or drastically changed grain.
4. Matched grains inherit the previous grain's `persistent_id`. Unmatched
   grains receive fresh ids from a **monotone counter** held by the
   `GrainTracker` (`_next_persistent_id`), so ids of vanished grains are never
   reused for later nucleations.

Since the grain list (volumes, centroids) is reduced identically on all ranks,
the matching is deterministic and needs no communication; the previous list is
simply each rank's stored copy.

Event semantics:

- **Vanished grain:** its previous entry finds no mutual partner; the id simply
  drops out of the list (and is never reassigned).
- **Nucleated grain:** no partner within tolerance; gets a fresh id.
- **Merging grains:** the merged grain is mutually nearest to (usually) the
  larger parent and inherits that id; the other parent's id ends.
- **Splitting grain:** one fragment (usually the larger) keeps the id, other
  fragments are treated as new grains.
- A fast-moving grain that travels more than `tracking_tolerance` cells between
  tracking steps loses its identity — choose `interval` and the tolerance so
  expected boundary migration per tracking interval stays well below it.

There is intentionally no remap-coupling in identity bookkeeping: the OP a
grain occupies is always re-detected from the field (argmax), never inferred
from the previous step's color assignment, so a tracking mismatch can never
read a grain from the wrong channel during remapping.

Possible future refinement (as in MOOSE's GrainTracker): halo-overlap based
matching, which handles fast motion and merge/split events more explicitly than
centroid proximity.

## Library layer

`GrainRemap` (in `include/utils/GrainRemap.h`) provides the building blocks as
free functions operating on plain tensors plus a `Geometry` descriptor
(owned extents, global extents, global offset, halo padding, periodicity):

- `computeColorMasks`, `labelConnectedComponents`, `buildGlobalContiguousLabels`
- `expandLabels` (breadth-first, portable shift-max implementation — no pooling
  ops, works for int64 on CPU/CUDA/MPS), `stackColorLabels`, `proximityPairs`
- `computeComponentMoments`, `detectSeamEquivalences`, `mergeLabels`,
  `finalizeGrains` (circular-mean centroids)
- `matchPersistentGrains`, `buildAdjacencyLists`,
  `greedyRecolor`, `applyLabelMap`, `remapOrderParameterStack`, `remapIdStack`
- `runRemapStep`: complete serial pipeline (used by unit tests and useful for
  scripting); the distributed pipeline lives in the `GrainTracker` compute.

`ComponentMoments` is `pack()`/`unpack()`-able for MPI reductions.

## Testing

- Unit tests (`unit/src/GrainRemapTest.C`) cover each building block: wrap-aware
  labeling, first-arrival expansion, exact moments (incl. owned-region cropping,
  global offsets, and periodic centroids), seam equivalence detection and
  merging, deterministic recoloring with conflict reporting, non-destructive
  remapping, persistence matching (periodic, volume guard), and end-to-end
  scenarios: close same-OP grains are separated (incl. across periodic
  boundaries and in 3D), far grains share OPs with a bit-identical field.
- Regression tests (`test/tests/grain_tracker/`) exercise the input-file
  interface in 2D, 3D, with periodic boundaries, and in REAL_SPACE parallel runs.

## Future work

- Coarse-grid tracking for large domains (see `grain_remap_coarsening.md`):
  run labeling/tracking on a block-reduced grid and upsample the grain id map.
- Faster CCL via pointer jumping if grain diameters grow large (the current
  propagation needs O(diameter) device passes).
- Halo-overlap based tracking (instead of centroid matching) for very fast moving
  or splitting/merging grains.
