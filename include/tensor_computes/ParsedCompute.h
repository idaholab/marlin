/**********************************************************************/
/*                     DO NOT MODIFY THIS HEADER                      */
/*            Marlin, a Fourier spectral solver for MOOSE             */
/*                                                                    */
/*            Copyright 2024 Battelle Energy Alliance, LLC            */
/*                        ALL RIGHTS RESERVED                         */
/**********************************************************************/

#pragma once

#include "TensorOperator.h"
#include "ParsedJITTensor.h"
#include <array>

/**
 * ParsedCompute - JIT-compiled mathematical expression evaluator
 *
 * This tensor operator parses mathematical expressions and evaluates them
 * using a JIT-compiled PyTorch compute graph for optimal performance.
 * Supports symbolic differentiation, algebraic simplification, and
 * all standard mathematical operations.
 */
class ParsedCompute : public TensorOperator<>
{
public:
  static InputParameters validParams();

  ParsedCompute(const InputParameters & parameters);

  void computeBuffer() override;
  void realSpaceComputeBuffer() override;

  /// Block this for now, because time is not properly updated
  virtual bool supportsJIT() const override { return false; }

protected:
  const bool _extra_symbols;

  ParsedJITTensor _parser;

  torch::Tensor _time_tensor;
  std::vector<const torch::Tensor *> _params;
  std::size_t _axis_params_offset;
  std::array<const torch::Tensor *, 3> _axis_params;
  std::array<torch::Tensor, 3> _axis_padded;
  /// space whose cell shape the result is expanded to (INFER: from the inputs on the first
  /// evaluation, after which it holds the inferred space)
  enum class ExpandEnum
  {
    REAL,
    RECIPROCAL,
    INFER
  } _expand;

  /// number of input buffers (the leading entries of _params)
  std::size_t _n_inputs;

  /// cell shape (leading dimensions) of a buffer in the given space on this rank
  std::vector<int64_t> cellShape(ExpandEnum space) const;

  /// whether the leading dimensions of t broadcast to the cell shape
  bool fitsCellShape(const torch::Tensor & t, const std::vector<int64_t> & cell) const;

  /// space of the result inferred from the inputs' cell dimensions
  ExpandEnum inferSpace() const;

  /// bring _u to the full cell shape of its space, keeping trailing value dimensions
  void fixShape();

  const bool _is_integer;
};
