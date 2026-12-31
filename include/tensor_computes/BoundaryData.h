/**********************************************************************/
/*                     DO NOT MODIFY THIS HEADER                      */
/*            Marlin, a Fourier spectral solver for MOOSE             */
/*                                                                    */
/*            Copyright 2024 Battelle Energy Alliance, LLC            */
/*                        ALL RIGHTS RESERVED                         */
/**********************************************************************/

#pragma once

#include "GridHelpers.h"
#include "MarlinTypes.h"
#include "InputParameters.h"

class TensorOperatorBase;
class FunctionInterface;
class Function;

/**
 * The data of a boundary condition on one domain face: a constant, a function evaluated on the
 * face at TensorProblem::boundaryTime(), or a buffer whose first owned cell layer next to the face
 * holds the data. Zero while TensorProblem::homogeneousBoundaryData() is set. Its three parameters
 * are named by the boundary condition (e.g. c, c_function, c_buffer), so a class deriving from it
 * can rename them.
 */
class BoundaryData
{
public:
  /// the names of the constant, function and buffer parameters
  struct Names
  {
    std::string value;
    std::string function;
    std::string buffer;
  };

  /// add the three parameters to params, the constant with the default value
  static void addParams(InputParameters & params,
                        const Names & names,
                        Real value,
                        const std::string & value_doc,
                        const std::string & function_doc,
                        const std::string & buffer_doc);

  /// data on the face of bc; requests the buffer (if any) from bc, so the dependency sort runs its
  /// writer first
  BoundaryData(TensorOperatorBase & bc,
               FunctionInterface & functions,
               DomainFace face,
               const Names & names);

  /// the data on this rank's face, shaped like a ghost slice (size 1 along the face axis, the
  /// whole padded extent along the other axes), or a scalar tensor for a constant
  torch::Tensor value() const;

  /// exchange the halo of the buffer along the face, to ghost_layers layers (no-op otherwise)
  void prepare(unsigned int ghost_layers) const;

private:
  /// the function on the face, at the face position and the tangential cell centers
  torch::Tensor functionFaceValue(Real t) const;

  const TensorOperatorBase & _bc;
  const DomainFace _face;

  /// the constant as a scalar tensor
  const torch::Tensor _scalar;

  /// the data varying along the face, from a function or from a buffer
  const Function * const _function;
  const TensorInputBufferName _buffer_name;
  const torch::Tensor * const _buffer;

  /// the function on the face, cached for the time it was evaluated at
  mutable torch::Tensor _function_face;
  mutable Real _function_time;
};
