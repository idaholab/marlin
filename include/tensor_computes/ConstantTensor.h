/**********************************************************************/
/*                     DO NOT MODIFY THIS HEADER                      */
/*            Marlin, a Fourier spectral solver for MOOSE             */
/*                                                                    */
/*            Copyright 2024 Battelle Energy Alliance, LLC            */
/*                        ALL RIGHTS RESERVED                         */
/**********************************************************************/

#pragma once

#include "TensorOperator.h"

/**
 * Constant tensor in real space (ghost layers included) or reciprocal space
 */
template <bool reciprocal>
class ConstantTensorTempl : public TensorOperator<>
{
public:
  static InputParameters validParams();

  ConstantTensorTempl(const InputParameters & parameters);

  virtual void computeBuffer() override;

protected:
  /// real space: the value, or one per component; reciprocal space: the real and imaginary parts
  std::vector<const Real *> _values;

  using TensorOperator<>::_domain;
  using TensorOperator<>::_u;
};

typedef ConstantTensorTempl<false> ConstantTensor;
typedef ConstantTensorTempl<true> ConstantReciprocalTensor;
