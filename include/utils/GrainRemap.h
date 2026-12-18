/**********************************************************************/
/*                     DO NOT MODIFY THIS HEADER                      */
/*            Marlin, a Fourier spectral solver for MOOSE             */
/*                                                                    */
/*            Copyright 2024 Battelle Energy Alliance, LLC            */
/*                        ALL RIGHTS RESERVED                         */
/**********************************************************************/

#pragma once

#include <torch/torch.h>
#include <array>
#include <cstdint>
#include <utility>
#include <vector>

namespace GrainRemap
{

/**
 * Geometry of the local tensor slab within the global domain. All extents are in
 * cells and given in tensor dimension order (i.e. [d0, d1(, d2)] matching the
 * leading spatial dimensions of the field tensors).
 *
 * Local tensors may carry a symmetric halo padding of `pad` cells on every spatial
 * dimension (Marlin REAL_SPACE mode); the owned region is
 * tensor.narrow(d, pad, owned[d]) per dimension.
 */
struct Geometry
{
  int spatial_dim = 2;
  /// owned (un-padded) local extent per spatial dimension
  std::array<int64_t, 3> owned{{0, 0, 0}};
  /// global domain extent per spatial dimension
  std::array<int64_t, 3> global{{0, 0, 0}};
  /// global index of the first owned cell per spatial dimension
  std::array<int64_t, 3> global_begin{{0, 0, 0}};
  /// allocated symmetric halo padding of the local tensors
  int64_t pad = 0;
  /// physical periodicity of the global domain per spatial dimension
  std::array<bool, 3> periodic{{false, false, false}};

  /// geometry for a serial, un-padded tensor covering the whole domain
  static Geometry serial(const torch::Tensor & spatial_field,
                         const std::array<bool, 3> & periodic = {{false, false, false}});
};

/// Options controlling grain detection and remapping.
struct GrainRemapOptions
{
  /// phase-field threshold for grain detection
  double threshold = 0.1;
  /// neighbor connectivity: 4/8 in 2D, 6/26 in 3D (0 = automatic face connectivity)
  int connectivity = 0;
  /// remap halo distance in cells: a remap moves the values within the grain
  /// dilated by halo_width, and grains separated by a gap of at most
  /// 2*halo_width cells (their dilated footprints touch) are considered
  /// neighbors that must not share an order parameter
  int halo_width = 2;
  /// max centroid distance (cells) for matching grains between remap steps
  double tracking_tolerance = 3.0;
  /// max relative volume change for accepting a persistence match (0 disables the check)
  double tracking_volume_ratio = 4.0;
  /// in-tensor periodic wrap per spatial dimension. Use for dimensions where the
  /// local tensor spans the full periodic domain *and* no ghost-based stitching
  /// is performed (serial / un-partitioned dimensions without halo exchange).
  std::array<bool, 3> wrap{{false, false, false}};

  /// integer type of the per-color id stacks (torch::kInt64 or torch::kInt32).
  /// The stacks hold n_colors ids per cell and dominate the memory of a
  /// tracking step; int32 needs half the memory of int64 and suffices for ids
  /// below 2^31.
  torch::Dtype stack_dtype = torch::kInt32;

  /// default connectivity (face neighbors) for a given spatial dimension
  static int defaultConnectivity(int spatial_dim) { return spatial_dim == 2 ? 4 : 6; }
};

/**
 * Additive per-component moments. Sums are accumulated in global cell coordinates;
 * for periodic dimensions the circular sums (sin/cos of the angle-mapped coordinate)
 * allow exact volume-weighted centroids of wrap-spanning grains. All fields are
 * additive under component merging and MPI reduction.
 */
struct ComponentMoments
{
  double volume = 0.0;
  std::array<double, 3> sum{{0.0, 0.0, 0.0}};
  std::array<double, 3> sum_sin{{0.0, 0.0, 0.0}};
  std::array<double, 3> sum_cos{{0.0, 0.0, 0.0}};

  /// number of doubles in the packed representation
  static constexpr int packed_size = 10;
  void pack(double * out) const;
  void unpack(const double * in);
  ComponentMoments & operator+=(const ComponentMoments & other);
};

/// Aggregated (global) grain metadata.
struct GrainMeta
{
  int64_t grain_id = -1;      ///< grain id for this remap step (dense 0..N-1)
  int64_t persistent_id = -1; ///< stable id across remap steps
  int color = -1;             ///< order parameter the grain currently occupies (detected)
  int new_color = -1;         ///< order parameter after recoloring
  int64_t volume = 0;         ///< volume in cells
  std::array<double, 3> centroid{{0.0, 0.0, 0.0}}; ///< global cell coordinates
  int64_t parent_id = -1;     ///< persistent id of the grain this one split off from (-1: none)
  int64_t min_index = -1;     ///< smallest global (row-major) cell index of the grain
};

/// Number of cells shared by a grain of the current step and a grain id of the previous step.
struct Overlap
{
  int64_t current;  ///< dense grain id of the current step
  int64_t previous; ///< persistent grain id of the previous step
  int64_t count;    ///< number of shared cells

  /// number of int64 values in the flattened representation
  static constexpr int packed_size = 3;
};

/// Identity event detected between two tracking steps.
struct GrainEvent
{
  enum Type
  {
    NUCLEATED = 0, ///< a grain appeared (id: its new persistent id)
    SPLIT,         ///< a grain split off another one (id: new id, other: parent id)
    ABSORBED,      ///< a grain disappeared into another one (id: lost id, other: absorber id)
    VANISHED,      ///< a grain disappeared without a successor (id: lost id)
    n_types
  };
  Type type;
  int64_t id;
  int64_t other = -1;
};

/// Standard disjoint set with path compression and union by rank.
class UnionFind
{
public:
  explicit UnionFind(std::size_t n);
  std::size_t find(std::size_t i);
  void unite(std::size_t a, std::size_t b);
  std::size_t size() const { return _parent.size(); }

private:
  std::vector<std::size_t> _parent;
  std::vector<std::size_t> _rank;
};

/// Per-color mask: true where eta[..., c] is maximal and above the threshold.
std::vector<torch::Tensor> computeColorMasks(const torch::Tensor & eta, double threshold);

/// Order parameter index that is maximal and above the threshold in each cell (-1: none).
torch::Tensor computeCellColors(const torch::Tensor & eta, double threshold);

/**
 * Label connected components of a boolean mask with minimum-label propagation
 * and pointer jumping. Dimensions flagged in `wrap` are treated as periodic
 * (the first and last layer are neighbors). Returns compact labels 0..N-1 with
 * background -1, numbered in ascending order of each component's first cell.
 */
torch::Tensor labelConnectedComponents(const torch::Tensor & mask,
                                       int connectivity,
                                       const std::array<bool, 3> & wrap = {{false, false, false}});

/**
 * Label the connected components of equal cell color (computeCellColors) for
 * all colors in a single pass. Returns labels with background -1 that are
 * contiguous across colors: offsets[c] is the id base of color c, counts[c]
 * the number of components of color c; within a color the components are
 * numbered in ascending order of their first cell. The result is identical to
 * labeling the mask of each color separately and combining the labels with
 * buildGlobalContiguousLabels, at the cost of one labeling instead of n_colors.
 */
torch::Tensor labelColoredComponents(const torch::Tensor & cell_color,
                                     int n_colors,
                                     int connectivity,
                                     const std::array<bool, 3> & wrap,
                                     std::vector<int64_t> & offsets,
                                     std::vector<int64_t> & counts);

/**
 * Combine per-color compact labels (background -1, ids 0..Nc-1) into a single grid
 * with contiguous ids across colors (background -1). offsets[c] gives the id base
 * of color c; counts[c] the number of components of color c.
 */
torch::Tensor buildGlobalContiguousLabels(const std::vector<torch::Tensor> & per_color_labels,
                                          std::vector<int64_t> & offsets,
                                          std::vector<int64_t> & counts);

/**
 * Expand non-negative integer labels outward by `steps` cells (Chebyshev distance)
 * using breadth-first label fronts: cells are claimed by the first front that
 * reaches them (ties towards the larger id) and are never overwritten, so the
 * expanded regions form a nearest-grain partition. Background must be -1.
 * Portable to CPU/CUDA/MPS (no pooling ops). Dimensions flagged in `wrap` expand
 * periodically. Only the leading `spatial_dim` dimensions are expanded (default:
 * all); trailing dimensions are independent channels (see stackColorLabels).
 * int32 labels stay int32, all other types are expanded as int64.
 */
torch::Tensor expandLabels(const torch::Tensor & labels,
                           int steps,
                           const std::array<bool, 3> & wrap = {{false, false, false}},
                           int spatial_dim = -1);

/**
 * Distribute a grain id grid (background -1) over one channel per order
 * parameter: channel c of the result ([*spatial, n_colors]) holds the grain id
 * where the cell's grain has color c and -1 elsewhere. Expanding this stack
 * dilates every grain through the grains of all other colors, which a single
 * id grid cannot represent in a dense polycrystal (no background to expand into).
 * The stack has the integer type `stack_dtype` (int64 or int32), which
 * expandLabels, proximityPairs, remapIdStack and applyLabelMapStack preserve.
 */
torch::Tensor stackColorLabels(const torch::Tensor & grain_ids,
                               const std::vector<int> & grain_colors,
                               int n_colors,
                               torch::Dtype stack_dtype = torch::kInt32);

/// Error unless stack_dtype is int64 or int32 and can hold ids up to max_id.
void checkStackType(torch::Dtype stack_dtype, int64_t max_id);

/**
 * applyLabelMap for a per-color id stack: the result keeps the integer type of
 * the stack (map values must fit), and an int32 stack is never converted to
 * int64 as a whole.
 */
torch::Tensor applyLabelMapStack(const torch::Tensor & id_stack, const std::vector<int64_t> & map);

/**
 * Unique pairs (a < b) of grains of the same color whose expanded footprints
 * touch: neighboring cells (full connectivity) holding different ids in the
 * same channel of the per-color id stack ([*spatial, n_colors]).
 */
std::vector<std::pair<int64_t, int64_t>>
extractStackAdjacencyPairs(const torch::Tensor & id_stack,
                           int spatial_dim,
                           const std::array<bool, 3> & wrap = {{false, false, false}});

/**
 * Unique pairs (a < b) of grains closer than the expansion distance of
 * `far_stack`: grain a owns a cell (grain_ids) that the expanded footprint of
 * grain b reaches in the per-color id stack ([*spatial, n_colors]).
 */
std::vector<std::pair<int64_t, int64_t>> extractProximityPairs(const torch::Tensor & grain_ids,
                                                               const torch::Tensor & far_stack);

/**
 * Compute additive moments for each label id in [0, n_labels). Only cells inside
 * the owned region (geometry pad / owned extents) are counted; coordinates are
 * global (local index - pad + global_begin). Labels must be a spatial integer
 * tensor with background -1.
 */
std::vector<ComponentMoments>
computeComponentMoments(const torch::Tensor & labels, int64_t n_labels, const Geometry & geom);

/**
 * Detect label equivalences along the halo seams after a ghost exchange.
 * `pre` is the local label grid before the exchange (labels extend into the halo
 * region by local labeling), `post` the grid after the exchange (halo cells hold
 * the neighbor's labels for the same physical cells). Both must hold globally
 * unique ids with background -1. Returns unique (a, b) pairs with a < b.
 */
std::vector<std::pair<int64_t, int64_t>> detectSeamEquivalences(const torch::Tensor & pre,
                                                                const torch::Tensor & post,
                                                                const Geometry & geom);

/**
 * Merge labels into dense grain ids using the given equivalence pairs.
 * Returns the label -> grain id map (size n_labels) and sets n_grains.
 * Grain ids are assigned in order of the smallest label in each set, making the
 * result deterministic and identical on all ranks for identical inputs.
 */
std::vector<int64_t> mergeLabels(int64_t n_labels,
                                 const std::vector<std::pair<int64_t, int64_t>> & equivalences,
                                 int64_t & n_grains);

/**
 * Aggregate per-label moments into per-grain metadata. label_color[l] gives the
 * order parameter each label was detected on; merged labels must share a color.
 * Centroids are finalized from the (possibly circular) moment sums.
 */
std::vector<GrainMeta> finalizeGrains(const std::vector<ComponentMoments> & label_moments,
                                      const std::vector<int64_t> & label_to_grain,
                                      const std::vector<int> & label_color,
                                      int64_t n_grains,
                                      const Geometry & geom);

/**
 * Smallest global row-major cell index of each label in [0, n_labels) over the
 * owned region (std::numeric_limits<int64_t>::max() for labels without owned
 * cells). Reducible across ranks with a minimum.
 */
std::vector<int64_t>
computeComponentMinIndex(const torch::Tensor & labels, int64_t n_labels, const Geometry & geom);

/**
 * Renumber the dense grain ids in label_to_grain in ascending order of the
 * smallest global cell index of each grain. The numbering is then a property
 * of the field alone, independent of the domain decomposition and the labeling
 * order. Returns the smallest cell index per (renumbered) grain.
 */
std::vector<int64_t> sortGrainsByMinIndex(std::vector<int64_t> & label_to_grain,
                                          const std::vector<int64_t> & label_min_index,
                                          int64_t n_grains);

/**
 * Count the cells shared between the grains of the current step (dense ids)
 * and the grain ids of the previous step (persistent ids). Both grids must
 * have the same shape (owned region) with background -1. Counts are additive
 * across ranks (see mergeOverlaps).
 */
std::vector<Overlap> computeOverlaps(const torch::Tensor & current_ids,
                                     const torch::Tensor & previous_ids);

/// Sum the counts of identical (current, previous) entries; the result is sorted.
std::vector<Overlap> mergeOverlaps(std::vector<Overlap> overlaps);

/**
 * Mutual-nearest centroid matching with minimum-image distances for periodic
 * dimensions, a distance tolerance, and a relative volume guard. Returns for
 * each current grain the index of its match in `previous` or -1.
 */
std::vector<int64_t> mutualNearestMatches(const std::vector<GrainMeta> & previous,
                                          const std::vector<GrainMeta> & current,
                                          const GrainRemapOptions & options,
                                          const Geometry & geom);

/**
 * Track grains across remap steps by centroid matching alone (see
 * mutualNearestMatches). Sets persistent_id on `current`; colors are not
 * modified (the detected color is authoritative). Unmatched grains receive
 * fresh ids starting at max(first_new_id, max persistent id in `previous` + 1);
 * pass a monotone counter as first_new_id to prevent ids of vanished grains
 * from being reused. Returns the persistent ids.
 */
std::vector<int64_t> matchPersistentGrains(const std::vector<GrainMeta> & previous,
                                           std::vector<GrainMeta> & current,
                                           const GrainRemapOptions & options,
                                           const Geometry & geom,
                                           int64_t first_new_id = 0);

/**
 * Track grains across tracking steps by spatial overlap with the previous
 * step's persistent id grid. Sets persistent_id and parent_id on `current`.
 *
 * - Every current grain is a candidate for the previous id it shares most
 *   cells with. A previous id is kept by its candidate with the largest
 *   overlap; the other candidates split off it (new id, parent_id set).
 * - Current grains without any overlap are matched by centroid
 *   (mutualNearestMatches) against the previous grains that overlap nothing;
 *   otherwise they are nucleated (new id).
 * - Previous ids that no current grain keeps were absorbed (they overlap a
 *   current grain) or vanished.
 *
 * `previous` is the previous grain list (may be empty when the previous ids
 * come from a user supplied grain id map). New ids are issued from `next_id`
 * in ascending order of the current grain index; `next_id` is advanced and
 * always exceeds every id seen, so ids are never reused.
 */
void matchByOverlap(const std::vector<GrainMeta> & previous,
                    std::vector<GrainMeta> & current,
                    const std::vector<Overlap> & overlaps,
                    const GrainRemapOptions & options,
                    const Geometry & geom,
                    int64_t & next_id,
                    std::vector<GrainEvent> & events);

/**
 * Proximity graph of the grains: unique pairs (a < b) of grains separated by a
 * gap of at most 2*halo_width cells, regardless of the grains in between.
 * `id_stack` is the per-color id stack expanded by halo_width. With pad > 0 the
 * tensors carry a ghost ring of `pad` >= 2*halo_width+1 cells filled with the
 * neighbors' grain ids; only pairs seen from the owned region are returned, so
 * the union over all ranks is the global graph. Same-color pairs are detected
 * through touching expanded footprints, pairs of different colors through the
 * footprint (expanded by 2*halo_width+1) of one reaching the cells of the other.
 */
std::vector<std::pair<int64_t, int64_t>>
proximityPairs(const torch::Tensor & grain_ids,
               const torch::Tensor & id_stack,
               int halo_width,
               int spatial_dim,
               const std::array<bool, 3> & wrap = {{false, false, false}},
               int64_t pad = 0);

/// Build adjacency lists from unique pairs.
std::vector<std::vector<int64_t>>
buildAdjacencyLists(int64_t n_grains, const std::vector<std::pair<int64_t, int64_t>> & pairs);

/**
 * Apply a host-side label map to a label grid: cells with label l >= 0 become
 * map[l], background (-1) is preserved. Out-of-range labels are an error in the
 * caller's bookkeeping; labels are clamped to 0 for the gather, so the map must
 * cover [0, max_label].
 */
torch::Tensor applyLabelMap(const torch::Tensor & labels, const std::vector<int64_t> & map);

/**
 * Greedy graph recoloring that keeps the initial color where possible and otherwise
 * assigns the smallest color in [0, n_colors) not used by any neighbor. Vertices
 * are visited in the given order (pass e.g. descending volume). Deterministic.
 * Grains for which no conflict-free color exists keep their color and are appended
 * to `conflicts`.
 */
std::vector<int> greedyRecolor(const std::vector<std::vector<int64_t>> & adjacency,
                               const std::vector<int> & initial_colors,
                               int n_colors,
                               const std::vector<int64_t> & order,
                               std::vector<int64_t> & conflicts,
                               unsigned int max_passes = 8);

/**
 * Move grains to their new order parameters. `id_stack` ([*spatial, n_colors],
 * background -1) is the per-color id stack expanded by halo_width: channel c
 * holds, for every cell within halo_width of a grain of color c, the id of
 * that grain. For every grain g with new_colors[g] != c found in channel c the
 * value of channel c is zeroed and combined into channel new_colors[g] via max
 * over the grain's expanded footprint, which includes its diffuse interface
 * tail inside neighboring grains. All moves are simultaneous. Cells outside
 * the footprints of moved grains are left untouched.
 */
void remapOrderParameterStack(torch::Tensor & eta,
                              const torch::Tensor & id_stack,
                              const std::vector<int> & new_colors);

/// Apply the same channel moves to the id stack itself (returns the updated stack).
torch::Tensor remapIdStack(const torch::Tensor & id_stack, const std::vector<int> & new_colors);

/// Result of a complete remap step.
struct RemapResult
{
  /// device tensor with the spatial shape of eta, int64, -1 background
  torch::Tensor grain_ids;
  /// per-color grain ids expanded by halo_width ([*spatial, n_colors], after the remap)
  torch::Tensor id_stack;
  /// aggregated grain metadata (with final colors)
  std::vector<GrainMeta> grains;
  /// grains whose order parameter changed in this step
  std::vector<int64_t> remapped_grains;
  /// grains that could not be assigned a conflict-free order parameter
  std::vector<int64_t> conflicts;
  /// persistent grain id per cell (int64, -1 background); pass it to the next step
  torch::Tensor persistent_ids;
  /// identity events relative to the previous step
  std::vector<GrainEvent> events;
};

/**
 * Convenience driver for the complete serial (single-tensor) remap step:
 * detection, labeling, moments, persistence tracking, proximity graph,
 * recoloring, and in-place remap of eta. Periodicity is handled through
 * options.wrap. Identities are tracked by overlap with `previous_ids` (the
 * persistent_ids of the previous result, or a user supplied grain id map); if
 * it is undefined only centroid matching against `previous_grains` is used.
 * `next_id` (optional) is the monotone id counter carried between steps. For
 * distributed operation use the individual building blocks (see GrainTracker).
 */
RemapResult runRemapStep(torch::Tensor & eta,
                         const GrainRemapOptions & options,
                         const std::vector<GrainMeta> & previous_grains,
                         const torch::Tensor & previous_ids = {},
                         int64_t * next_id = nullptr);

} // namespace GrainRemap
