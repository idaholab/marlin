/**********************************************************************/
/*                     DO NOT MODIFY THIS HEADER                      */
/*            Marlin, a Fourier spectral solver for MOOSE             */
/*                                                                    */
/*            Copyright 2024 Battelle Energy Alliance, LLC            */
/*                        ALL RIGHTS RESERVED                         */
/**********************************************************************/

#pragma once

#include "TensorOperatorBase.h"
#include "GrainRemap.h"

template <typename T>
class TensorBuffer;

/**
 * Tracks grains (connected components of multi-order-parameter phase fields),
 * maintains persistent grain identities across timesteps, and remaps grains to
 * different order parameters when grains sharing an order parameter approach
 * each other closer than the exclusion distance (2*halo_width).
 *
 * Identities are tracked by spatial overlap with the persistent grain id grid
 * of the previous tracking step (optionally seeded by a user supplied grain id
 * map). In distributed runs grains are stitched across rank boundaries (and
 * periodic boundaries) using ghost layer exchange; every rank computes the
 * identical global grain list.
 */
class GrainTracker : public TensorOperatorBase
{
public:
  static InputParameters validParams();

  GrainTracker(const InputParameters & parameters);

  virtual void computeBuffer() override;
  virtual void check() override;
  virtual bool supportsJIT() const override { return false; }

  /// number of grains found in the last tracking step
  std::size_t getGrainCount() const { return _grains.size(); }
  /// cumulative number of grain->order parameter moves performed
  std::size_t getRemapCount() const { return _total_remaps; }
  /// number of unresolvable color conflicts in the last tracking step
  std::size_t getConflictCount() const { return _last_conflicts; }
  /// grain metadata of the last tracking step
  const std::vector<GrainRemap::GrainMeta> & getGrains() const { return _grains; }
  /// identity events (nucleation, split, absorption, vanishing) of the last tracking step
  const std::vector<GrainRemap::GrainEvent> & getEvents() const { return _events; }
  /// cumulative number of identity events of a type
  std::size_t getEventCount(GrainRemap::GrainEvent::Type type) const { return _event_counts[type]; }
  /// one past the largest persistent grain id issued so far
  int64_t getPersistentIdEnd() const { return _next_persistent_id; }
  /// number of tracking steps performed (changes whenever the grain data is updated)
  unsigned int getTrackingStep() const { return _tracking_step; }

  /**
   * Persistent id of the grain owning each cell of the owned region (int64, -1
   * where no grain is detected); undefined before the first tracking step.
   */
  const torch::Tensor & getGrainIds() const { return _persistent_ids; }
  /**
   * Per order parameter persistent grain ids ([*owned, n_op], int64 or int32
   * according to id_stack_type, -1 background): channel c holds the id of the
   * grain occupying order parameter c within halo_width of each cell, after
   * remapping.
   */
  const torch::Tensor & getOpGrainIds() const { return _op_persistent_ids; }
  /// number of order parameters
  std::size_t getNumOps() const { return _op_names.size(); }

  /**
   * Convert a field on the owned region ([*owned, ...]) to the layout of the
   * problem's buffers (padded by the ghost layers in REAL_SPACE mode). Ghost
   * cells are set to `fill` (one value per trailing component).
   */
  torch::Tensor toBufferLayout(const torch::Tensor & owned_values,
                               const std::vector<Real> & fill) const;
  /// as above, with the tensor options (data type) of the result
  torch::Tensor toBufferLayout(const torch::Tensor & owned_values,
                               const std::vector<Real> & fill,
                               const torch::TensorOptions & options) const;

  /// pseudo dependency item supplied by a tracker; request it to run after the tracker
  static std::string dependencyItem(const std::string & tracker_name)
  {
    return "GrainTracker:" + tracker_name;
  }

protected:
  void trackAndRemap();

  /// store and count the identity events of a tracking step
  void recordEvents(std::vector<GrainRemap::GrainEvent> events);

  /// owned-region views of the order parameter buffers (padded by buffer_pad)
  std::vector<torch::Tensor> cropOpBuffers(int64_t buffer_pad);

  /// view of the owned region of a tensor padded by pad cells on each side of every spatial axis
  torch::Tensor ownedRegion(const torch::Tensor & t, int64_t pad) const;

  /// names of the per-order-parameter buffers
  const std::vector<TensorInputBufferName> _op_names;
  /// phase field threshold for grain detection
  const Real _threshold;
  /// exclusion / remap halo distance in cells
  const unsigned int _halo_width;
  /// face-only or full (corner) connectivity
  const MooseEnum _connectivity;
  /// centroid matching tolerance in cells
  const Real _tracking_tolerance;
  /// volume ratio guard for persistence matching
  const Real _tracking_volume_ratio;
  /// run the tracker every `interval` executions
  const unsigned int _interval;
  /// remap old states (time integrator history) along with the current state
  const bool _remap_old_states;
  /// error or warn when grains cannot be assigned conflict-free order parameters
  const MooseEnum _on_conflict;
  /// integer type of the per order parameter id stacks
  const torch::Dtype _stack_dtype;
  /// optional output buffer holding the persistent grain id per cell
  torch::Tensor * _grain_id_buffer;
  /// data type of the grain id buffer (float, int32 or int64)
  const MooseEnum _grain_id_buffer_type;
  /// tensor options of the grain id buffer
  torch::TensorOptions grainIdBufferOptions() const;
  /// optional user supplied grain id map seeding the persistent ids at the first tracking step
  const torch::Tensor * _initial_grain_ids;

  /// non-const references to the order parameter buffer tensors (remapped in place)
  std::vector<torch::Tensor *> _op_tensors;
  /// buffer objects, used for old-state (history) access
  std::vector<TensorBuffer<torch::Tensor> *> _op_buffers;

  /// grain metadata of the last tracking step (identical on all ranks)
  std::vector<GrainRemap::GrainMeta> _grains;
  /// monotone persistent id counter (ids of vanished grains are never reused)
  int64_t _next_persistent_id;
  /// identity events of the last tracking step
  std::vector<GrainRemap::GrainEvent> _events;
  /// cumulative identity event counts by type
  std::array<std::size_t, GrainRemap::GrainEvent::n_types> _event_counts;
  /// persistent grain id per owned cell after the last tracking step
  torch::Tensor _persistent_ids;
  /// per order parameter persistent grain ids of the owned region
  torch::Tensor _op_persistent_ids;
  /// number of tracking steps performed
  unsigned int _tracking_step;
  /// number of executions
  unsigned int _execution_count;
  /// cumulative remap moves
  std::size_t _total_remaps;
  /// conflicts in last step
  std::size_t _last_conflicts;
};
