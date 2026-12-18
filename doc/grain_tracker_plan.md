# Grain Tracker: Identity Tracking and Per-Grain Properties — Plan

Status of this document: implementation plan (December 2026), all phases
implemented. `grain_remap.md` describes the implemented behavior.

## Starting point

Implemented and sound:

- `GrainRemap` library (free functions on plain tensors) + `GrainTracker` compute
  (distributed driver, deterministic on all ranks, no coordinator rank).
- GPU flood fill (min-label propagation), seam stitching, additive moments,
  greedy recoloring, in-place remap including time integrator history.
- The order parameter (OP) a grain occupies is always re-detected from the field.

Gaps found in the review:

1. **The exclusion distance does not work in a dense polycrystal.**
   `expandLabels` only claims background cells. In a dense polycrystal there is
   no background, so the expanded grid equals the grain id grid: same-OP grains
   separated by a thin grain are never flagged (they coalesce once it vanishes),
   and the remap footprint is the argmax region only, leaving the interface
   tail inside neighboring grains on the old OP. Verified: two `eta0` grains
   4 cells apart with `halo_width = 6` are remapped across an empty gap but not
   across a thin `eta1` grain.
2. **Identity tracking is centroid based** (mutual nearest, absolute tolerance).
   Centroids jump for non-convex grains and when neighbors vanish, are
   ill-defined for domain-spanning grains, a missed match silently issues a
   fresh id, split fragments have no parent link, initial ids depend on the
   domain decomposition, and nothing is restartable.
3. **No per-grain properties** (orientation etc.) and no way to consume them.

## Phase 0 — per-color dilation (dense polycrystal fix)

Central data structure: the **per-OP grain id stack** `E[*spatial, n_op]`
(int64, -1 background). `E_c(x)` is the id of the nearest grain of color `c`
within the exclusion distance of `x`. Each color is dilated in its own channel,
so the dilation passes *through* grains of other colors.

- `stackColorLabels(grain_ids, grain_color, n_colors)`: channel `c` holds the
  grain id where the cell's owner has color `c`.
- `expandLabels` works unchanged on the stack if it only shifts the spatial
  dimensions (vectorized over the trailing channel).
- Adjacency (who may not share an OP): `extractProximityPairs(grain_ids, E)`
  = unique pairs `(owner(x), E_c(x))` over all cells and channels. Two grains
  conflict when one's dilation by `halo_width` reaches the other's own cells,
  i.e. when their gap is at most `halo_width` cells, regardless of what lies in
  between. In distributed runs the stack is ghost exchanged after dilation
  (needs `halo_width <= owned extent`, already checked).
- Remap footprint of a moved grain `g` (old color `c`): cells with
  `E_c(x) == g`. This includes the tail inside neighbors. The kernel becomes
  `remapOrderParameterStack(eta, E, old_colors, new_colors)`; the same kernel
  permutes `E` itself so it stays consistent after the remap.
- Same-color dilations that collide are partitioned by first arrival (as
  before); such grains are adjacent and one of them is moved.
- Tests: dense stripes (thin separating grain), dense Voronoi-like 2D case,
  tail conservation (sum of all OPs unchanged by a remap), parallel variants.

## Phase 1 — overlap-based identity

- The tracker keeps the previous tracking step's persistent id grid
  (owned region, device).
- `computeOverlaps(current_ids, previous_ids)`: unique (current grain,
  previous persistent id) pairs with cell counts on the device; summed over
  ranks. Owned cells only, so no ghost exchange is involved.
- `matchByOverlap`:
  - every current grain's candidate is the previous id it overlaps most;
  - if several current grains claim one previous id, the largest overlap keeps
    it; the others are **split children** (new id, `parent_id` set);
  - previous ids nobody keeps are **absorbed** (they overlap a current grain
    that kept another id) or **vanished**;
  - current grains without any overlap fall back to the centroid matcher
    against the still unclaimed previous grains, otherwise they are
    **nucleated** (new id, no parent).
- New ids are issued in a canonical order (minimum global cell index of the
  grain, an additive-reducible `min`), making ids independent of the domain
  decomposition. Ids are monotone and never reused.
- `initial_grain_id_buffer`: an IC-provided per-cell id map (Voronoi IC, EBSD)
  used as the "previous" grid of the first tracking step, through the same
  matcher. Grains then carry the user's numbering.
- Event log (`born`, `split`, `absorbed`, `vanished`) kept per tracking step
  and exposed through the tracker API.
- Restart: not implemented. Marlin does not checkpoint tensor buffers, so the
  order parameters themselves cannot be restarted; tracker checkpointing is
  deferred until they can.

## Phase 2 — grain registry and property table

- `GrainRegistry` (host): records by persistent id — parent, birth step,
  alive flag, last known OP/volume/centroid — and named properties with `k`
  components each.
- Property sources (`GrainProperty*` objects or tracker sub-blocks, decided at
  implementation time; a single `GrainProperties` user object style compute is
  preferred):
  - `file`: rows indexed by grain id (pairs with `initial_grain_id_buffer`);
  - `random`: counter-based hash of (seed, persistent id, component) — needs no
    storage, independent of decomposition and restart; variants: uniform range
    and uniform random unit quaternion;
  - `constant`.
- Inheritance: split children copy the parent's row; a surviving grain keeps
  its own values when it absorbs another; nucleated grains draw from the source
  (file rows beyond the table fall back to a default).
- Device table `[n_ids, k]` rebuilt when ids are issued.

## Phase 3 — consumers

- `GrainPropertyField` compute: `mode = per_op` writes `table[E_c(x)]` for a
  chosen OP (or all OPs into one buffer per OP); `mode = dominant` writes
  `table[grain_id(x)]`. Cells without a grain get `default_value`.
- Tracker exposes `getGrainIdStack()` (per-OP ids, persistent) and the
  dominant persistent id grid; both are refreshed in the same execution after
  a remap.
- `GrainMisorientation` compute: misorientation angle field between the
  quaternions of two OPs (cubic symmetry optional), usable as input for
  `gamma_ij` expressions.
- `GrainTrackerVectorPostprocessor`: per-grain table (id, parent, OP, volume,
  centroid, properties) for CSV output.

## Phase 4 — performance

- Single-pass labeling over all colors: one label grid, propagation only
  between cells of equal argmax color (cuts the labeling cost by `n_op`).
- Pointer jumping: after each sweep every label is replaced by the label of
  the cell it names.
- Measured (Apple silicon, MPS, 60 periodic Voronoi grains on 8 OPs): 1024^2
  6.9 s -> 1.0 s, 128^3 8.7 s -> 0.8 s, with bit-identical labels.
- `id_stack_type = int32 (default) | int64` selects the integer type of the
  per-OP id stacks at runtime (int32 halves their memory, identical results).
- Not done: less frequent convergence checks (no clear gain once pointer
  jumping bounds the sweep count).

## Status

All phases are implemented and tested; see `grain_remap.md` for the resulting
design.

## Testing strategy

Unit tests per building block (`unit/src/GrainRemapTest.C`), regression tests
with dense polycrystals in serial and parallel (`test/tests/grain_tracker`),
ids and properties compared between serial and parallel runs.
