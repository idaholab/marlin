/**********************************************************************/
/*                     DO NOT MODIFY THIS HEADER                      */
/*            Marlin, a Fourier spectral solver for MOOSE             */
/*                                                                    */
/*            Copyright 2024 Battelle Energy Alliance, LLC            */
/*                        ALL RIGHTS RESERVED                         */
/**********************************************************************/

#pragma once

#include "TensorBuffer.h"

/**
 * Tensor buffer over the local grid (with its halo), with optional trailing value dimensions,
 * an integer or floating point dtype, and an optional HDF5 file to read a scalar field from
 */
class PlainTensorBuffer : public TensorBuffer<torch::Tensor>
{
public:
  static InputParameters validParams();

  PlainTensorBuffer(const InputParameters & parameters);

  virtual void init() override;
  virtual void makeCPUCopy() override;

protected:
  /// the trailing value dimensions, with Q (lattice size) and dim (domain dimension) resolved
  std::vector<int64_t> valueDimensions() const;

  /// read the owned cells of a scalar field from the HDF5 file (MPI-IO, one hyperslab per rank)
  void readTensorFromHdf5();

  /// integer dtype
  const bool _is_integer;
};

registerTensorType(PlainTensorBuffer, torch::Tensor);
