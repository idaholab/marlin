/**********************************************************************/
/*                     DO NOT MODIFY THIS HEADER                      */
/*            Marlin, a Fourier spectral solver for MOOSE             */
/*                                                                    */
/*            Copyright 2024 Battelle Energy Alliance, LLC            */
/*                        ALL RIGHTS RESERVED                         */
/**********************************************************************/

#include "ParsedCompute.h"

#include "MooseUtils.h"
#include "MarlinUtils.h"
#include "MultiMooseEnum.h"
#include "DomainAction.h"
#include "libmesh/fparser_ad.hh"

registerMooseObject("MarlinApp", ParsedCompute);

InputParameters
ParsedCompute::validParams()
{
  InputParameters params = TensorOperator<>::validParams();
  params.addClassDescription(
      "Evaluates a parsed expression of input buffers, constants and optional coordinates, or its "
      "derivative.");
  params.addRequiredParam<std::string>("expression", "Parsed expression");
  params.addParam<std::vector<TensorInputBufferName>>(
      "inputs", {}, "Buffer names used in the expression");
  params.addParam<std::vector<TensorInputBufferName>>(
      "derivatives", {}, "List of inputs to take the derivative w.r.t. (or none)");
  params.addParam<bool>("enable_fpoptimizer", true, "Use algebraic optimizer");
  params.addParam<bool>("extra_symbols",
                        false,
                        "Provide i (imaginary unit), kx,ky,kz (reciprocal space frequency), k2 "
                        "(square of the k-vector), x,y,z "
                        "(real space coordinates), time t, pi, and e.");
  // Constants and their values
  params.addParam<std::vector<std::string>>(
      "constant_names",
      std::vector<std::string>(),
      "Vector of constants used in the parsed function (use this for kB etc.)");
  params.addParam<std::vector<std::string>>(
      "constant_expressions",
      std::vector<std::string>(),
      "Vector of values for the constants in constant_names (can be an FParser expression)");
  MooseEnum expandEnum("REAL RECIPROCAL NONE", "NONE");
  params.addParam<MooseEnum>(
      "expand", expandEnum, "Expand the tensor to full size (not used in REAL_SPACE mode).");
  params.addParam<bool>("is_integer", false, "Turn the function result into an integer tensor");
  return params;
}

ParsedCompute::ParsedCompute(const InputParameters & parameters)
  : TensorOperator<>(parameters),
    _extra_symbols(getParam<bool>("extra_symbols")),
    _expand(getParam<MooseEnum>("expand").getEnum<ExpandEnum>()),
    _is_integer(getParam<bool>("is_integer"))
{
  const auto & expression = getParam<std::string>("expression");
  const auto & names = getParam<std::vector<TensorInputBufferName>>("inputs");

  // check for duplicates
  auto hasDuplicates = [](const std::vector<std::string> & values)
  {
    std::set<std::string> s(values.begin(), values.end());
    return values.size() != s.size();
  };

  if (hasDuplicates(names))
    paramError("inputs", "Duplicate buffer name.");

  // get all input buffers
  for (const auto & name : names)
    _params.push_back(&getInputBufferByName(name));

  static const std::vector<std::string> reserved_symbols = {
      "i", "x", "kx", "y", "ky", "z", "kz", "k2", "t", "pi", "e"};

  // helper function to check if the name given is one of the reserved_names
  auto isReservedName = [this](const auto & name)
  { return _extra_symbols && std::count(reserved_symbols.begin(), reserved_symbols.end(), name); };

  const auto & constant_names = getParam<std::vector<std::string>>("constant_names");
  const auto & constant_expressions = getParam<std::vector<std::string>>("constant_expressions");

  if (hasDuplicates(constant_names))
    paramError("constant_names", "Duplicate constant name.");

  for (const auto & name : constant_names)
    if (isReservedName(name))
      paramError("constant_names", "Cannot use reserved name '", name, "' for constant.");
  for (const auto & name : names)
    if (isReservedName(name))
      paramError("inputs", "Cannot use reserved name '", name, "' for coupled fields.");

  // check constant vectors
  unsigned int nconst = constant_expressions.size();
  if (nconst != constant_names.size())
    paramError("constant_names",
               "The parameter vectors constant_names (size ",
               constant_names.size(),
               ") and constant_values (size ",
               nconst,
               ") must have equal length.");

  // Evaluate user-provided constants
  std::vector<Real> constant_values(nconst);
  for (unsigned int i = 0; i < nconst; ++i)
  {
    // no need to use dual numbers for the constant expressions
    auto expr = std::make_shared<FunctionParserADBase<Real>>();

    // add previously evaluated constants
    for (unsigned int j = 0; j < i; ++j)
      if (!expr->AddConstant(constant_names[j], constant_values[j]))
        paramError("constant_names", "Invalid constant name '", constant_names[j], "'");

    // build the temporary constant expression function
    if (expr->Parse(constant_expressions[i], "") >= 0)
      mooseError("Invalid constant expression\n",
                 constant_expressions[i],
                 "\n in parsed function object.\n",
                 expr->ErrorMsg());

    constant_values[i] = expr->Eval(nullptr);
  }

  // Build list of variables
  std::vector<std::string> variables_vec = names;

  // Build constants map for mathematical constants and user constants
  std::unordered_map<std::string, torch::Tensor> constants_map;

  // Add user-provided constants as scalar tensors
  for (unsigned int i = 0; i < nconst; ++i)
    constants_map[constant_names[i]] =
        torch::tensor(constant_values[i], MooseTensor::floatTensorOptions());

  // Add extra symbols if requested
  if (_extra_symbols)
  {
    // Add mathematical constants (pi, e, i) to the constants map
    constants_map["pi"] = torch::tensor(libMesh::pi, MooseTensor::floatTensorOptions());
    constants_map["e"] = torch::tensor(std::exp(Real(1.0)), MooseTensor::floatTensorOptions());
    constants_map["i"] =
        torch::tensor(c10::complex<double>(0.0, 1.0), MooseTensor::complexFloatTensorOptions());

    // Add tensor variables (x, kx, y, ky, z, kz, k2, t) to variables list
    static const std::vector<std::string> tensor_symbols = {
        "x", "kx", "y", "ky", "z", "kz", "k2", "t"};
    variables_vec.insert(variables_vec.end(), tensor_symbols.begin(), tensor_symbols.end());

    // Add tensor variable parameters
    _axis_params_offset = _params.size();
    for (const auto dim : make_range(3u))
    {
      auto & axis = _domain.getAxis(dim);
      _axis_params[dim] = &axis;
      _params.push_back(_axis_params[dim]);
      _params.push_back(&_domain.getReciprocalAxis(dim));
    }
    _params.push_back(&_domain.getKSquare());
    _params.push_back(&_time_tensor);
  }

  // Parse the expression with variables and constants
  if (!_parser.parse(expression, variables_vec, constants_map))
    paramError("expression", "Invalid function: ", _parser.errorMessage());

  // Take derivatives
  for (const auto & d : getParam<std::vector<TensorInputBufferName>>("derivatives"))
  {
    if (std::find(names.begin(), names.end(), d) != names.end())
      _parser.differentiate(d);
    else
      paramError("derivatives",
                 "Derivative w.r.t `",
                 d,
                 "` was requested, but it is not listed in `inputs`.");
  }

  // Compile (optimization is done during compilation if enable_fpoptimizer is true)
  // The compile step performs AST simplification and JIT graph optimization
  _parser.compile();
}

void
ParsedCompute::computeBuffer()
{
  if (_extra_symbols)
    _time_tensor = torch::tensor(_time, MooseTensor::floatTensorOptions());

  // Pad coordinate tensors with ghosts in real-space mode so expressions involving x,y,z
  // produce fully padded outputs.
  if (_extra_symbols && _domain.isRealSpaceMode())
  {
    const auto g = _tensor_problem.getMaxGhostLayer();
    for (const auto d : make_range(_dim))
    {
      if (g == 0)
      {
        _params[_axis_params_offset + 2 * d] = _axis_params[d];
        continue;
      }

      const auto & axis = *_axis_params[d];
      using torch::indexing::Slice;
      std::vector<torch::indexing::TensorIndex> lower_idx(axis.dim(), Slice());
      std::vector<torch::indexing::TensorIndex> upper_idx(axis.dim(), Slice());
      lower_idx[d] = Slice(0, g);
      upper_idx[d] = Slice(axis.size(d) - g, axis.size(d));
      auto lower = axis.index(lower_idx);
      auto upper = axis.index(upper_idx);
      _axis_padded[d] = torch::cat({lower, axis, upper}, d);
      _params[_axis_params_offset + 2 * d] = &_axis_padded[d];
    }
  }

  // Evaluate using JIT-compiled graph
  _u = _parser.eval(_params);

  // a real result of another type (if() with constant branches is a float32 tensor, a comparison
  // a bool one) becomes the buffer's type
  if (_is_integer)
    _u = _u.to(MooseTensor::intTensorOptions());
  else if (!_u.is_complex() && _u.dtype() != MooseTensor::floatTensorOptions().dtype())
    _u = _u.to(MooseTensor::floatTensorOptions());

  // optionally expand the tensor
  if (!_domain.isRealSpaceMode())
  {
    switch (_expand)
    {
      case ExpandEnum::REAL:
        _u = _u.expand(_domain.getShape());
        break;

      case ExpandEnum::RECIPROCAL:
        _u = _u.expand(_domain.getReciprocalShape());
        break;

      case ExpandEnum::NONE:
        break;
    }
  }

  // In real-space mode, pad tensors with ghost layers so all buffers share the same shape
  if (_domain.isRealSpaceMode())
  {
    const auto desired = _tensor_problem.getLocalTensorShape({});
    if (static_cast<std::size_t>(_dim) > _u.sizes().size())
      mooseError("ParsedCompute produced fewer spatial dims than expected.");

    // an expression independent of an axis (e.g. of x only) broadcasts along it: expand it to
    // the padded extent there, rather than zero padding a single slice (contiguous, as the ghost
    // exchange and the boundary conditions write the buffer in place)
    std::vector<int64_t> expanded(_u.sizes().begin(), _u.sizes().end());
    bool broadcast = false;
    for (const auto d : make_range(_dim))
      if (expanded[d] == 1 && desired[d] > 1)
      {
        expanded[d] = desired[d];
        broadcast = true;
      }
    if (broadcast)
      _u = _u.expand(expanded).contiguous();

    const auto cur_sizes = _u.sizes();

    std::vector<int64_t> pad;
    pad.reserve(_dim * 2);
    bool needs_pad = false;
    for (int d = static_cast<int>(_dim) - 1; d >= 0; --d)
    {
      const auto cur = cur_sizes[d];
      const auto target = desired[d];
      if (target < cur)
        mooseError("ParsedCompute output larger than target shape along dim ", d);
      const auto left_p = (target - cur) / 2;
      const auto right_p = target - cur - left_p;
      if (left_p > 0 || right_p > 0)
        needs_pad = true;
      pad.push_back(left_p);
      pad.push_back(right_p);
    }
    if (needs_pad)
      _u = torch::constant_pad_nd(_u, pad, 0.0);
  }
}
