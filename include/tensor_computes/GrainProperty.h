/**********************************************************************/
/*                     DO NOT MODIFY THIS HEADER                      */
/*            Marlin, a Fourier spectral solver for MOOSE             */
/*                                                                    */
/*            Copyright 2024 Battelle Energy Alliance, LLC            */
/*                        ALL RIGHTS RESERVED                         */
/**********************************************************************/

#pragma once

#include "TensorOperatorBase.h"

#include <map>

class GrainTracker;

/**
 * Per-grain property (e.g. a crystal orientation) attached to the persistent
 * grain ids of a GrainTracker. Every grain receives its value once, when its id
 * is first seen: split children inherit the value of their parent, all other
 * grains draw from the source (file, id-hashed random numbers, or a constant).
 * The property is written as fields: one buffer per order parameter (the value
 * of the grain occupying that order parameter near each cell) and/or one buffer
 * with the value of the grain owning each cell.
 */
class GrainProperty : public TensorOperatorBase
{
public:
  static InputParameters validParams();

  GrainProperty(const InputParameters & parameters);

  virtual void computeBuffer() override;
  virtual bool supportsJIT() const override { return false; }

  /// number of components of the property
  unsigned int getNumComponents() const { return _n_components; }

  /// value of the property for a persistent grain id (assigned from the source if not yet known)
  const std::vector<Real> & getValue(int64_t persistent_id, int64_t parent_id = -1);

protected:
  /// value drawn from the source for an id
  std::vector<Real> sourceValue(int64_t persistent_id) const;

  /// gather table rows for a grid of persistent ids and convert to the buffer layout
  torch::Tensor makeField(const torch::Tensor & table, const torch::Tensor & ids) const;

  const TensorComputeName _tracker_name;
  GrainTracker * _tracker;

  const MooseEnum _source;
  const unsigned int _n_components;
  const unsigned int _seed;
  const std::vector<Real> _range;
  const std::vector<Real> _default_value;
  const std::vector<Real> _background_value;
  const bool _inherit;

  /// rows of the property file by grain id
  std::map<int64_t, std::vector<Real>> _file_values;

  /// assigned values by persistent grain id
  std::map<int64_t, std::vector<Real>> _values;

  /// per order parameter output buffers
  std::vector<torch::Tensor *> _op_outputs;
  /// dominant grain output buffer
  torch::Tensor * _grain_output;

  /// tracking step of the tracker the outputs were last computed for
  unsigned int _last_tracking_step;
};
