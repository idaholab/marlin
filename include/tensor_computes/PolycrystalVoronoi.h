/**********************************************************************/
/*                     DO NOT MODIFY THIS HEADER                      */
/*            Marlin, a Fourier spectral solver for MOOSE             */
/*                                                                    */
/*            Copyright 2024 Battelle Energy Alliance, LLC            */
/*                        ALL RIGHTS RESERVED                         */
/**********************************************************************/

#pragma once

#include "TensorOperatorBase.h"

/**
 * Polycrystal initial condition: a diffuse Voronoi tessellation of random seed
 * points, distributed over a limited number of order parameters such that
 * grains whose fields overlap never share one. Optionally writes the grain id
 * (seed index) of every cell, e.g. for GrainTracker/initial_grain_id_buffer.
 */
class PolycrystalVoronoi : public TensorOperatorBase
{
public:
  static InputParameters validParams();

  PolycrystalVoronoi(const InputParameters & parameters);

  virtual void computeBuffer() override;
  virtual bool supportsJIT() const override { return false; }

protected:
  /// convert a field on the owned region to the layout of the problem's buffers
  torch::Tensor toBufferLayout(const torch::Tensor & owned_values) const;

  const unsigned int _n_grains;
  const unsigned int _seed;
  const Real _min_seed_distance;
  const Real _interface_width;

  std::vector<torch::Tensor *> _op_outputs;
  torch::Tensor * _grain_id_output;
};
