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
  params.addClassDescription("ParsedCompute object.");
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
  MooseEnum expandEnum("REAL RECIPROCAL");
  params.addParam<MooseEnum>(
      "expand",
      expandEnum,
      "Space whose cell shape the result is expanded to: the real space grid (REAL) or the "
      "reciprocal space grid (RECIPROCAL). Only the leading (cell) dimensions are expanded; "
      "trailing value dimensions are kept. Required without inputs; with inputs it is inferred "
      "from their cell dimensions if omitted. In REAL_SPACE parallel mode the result always "
      "has the ghost padded real space shape.");
  params.addParam<bool>("is_integer", false, "Turn the function result into an integer tensor");
  return params;
}

ParsedCompute::ParsedCompute(const InputParameters & parameters)
  : TensorOperator<>(parameters),
    _extra_symbols(getParam<bool>("extra_symbols")),
    _expand(isParamValid("expand") ? getParam<MooseEnum>("expand").getEnum<ExpandEnum>()
                                   : ExpandEnum::INFER),
    _is_integer(getParam<bool>("is_integer"))
{
  const auto & expression = getParam<std::string>("expression");
  const auto & names = getParam<std::vector<TensorInputBufferName>>("inputs");
  _n_inputs = names.size();

  // in REAL_SPACE mode the only cell shape is the ghost padded real space grid
  if (_expand == ExpandEnum::INFER && names.empty() && !_domain.isRealSpaceMode())
    paramError("expand",
               "Without inputs the shape of the result cannot be inferred. Set expand = REAL or "
               "expand = RECIPROCAL.");
  if (_expand == ExpandEnum::RECIPROCAL && _domain.isRealSpaceMode())
    paramError("expand", "Reciprocal space buffers are not available in REAL_SPACE parallel mode.");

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

  // the space of the result, decided (and the inputs checked) before they are combined
  if (_expand == ExpandEnum::INFER)
    _expand = inferSpace();

  // Evaluate using JIT-compiled graph
  _u = _parser.eval(_params);

  if (_is_integer)
    _u = _u.to(MooseTensor::intTensorOptions());

  fixShape();
}

std::vector<int64_t>
ParsedCompute::cellShape(ExpandEnum space) const
{
  if (_domain.isRealSpaceMode())
    return _tensor_problem.getLocalTensorShape({});
  const auto shape = space == ExpandEnum::RECIPROCAL ? _domain.getReciprocalShape()
                                                     : _domain.getShape();
  return std::vector<int64_t>(shape.begin(), shape.end());
}

bool
ParsedCompute::fitsCellShape(const torch::Tensor & t, const std::vector<int64_t> & cell) const
{
  if (t.dim() < static_cast<int64_t>(_dim))
    return false;
  for (const auto d : make_range(_dim))
    if (t.size(d) != 1 && t.size(d) != cell[d])
      return false;
  return true;
}

ParsedCompute::ExpandEnum
ParsedCompute::inferSpace() const
{
  if (_domain.isRealSpaceMode())
    return ExpandEnum::REAL;

  // decide from the cell (leading) dimensions of the inputs; value dimensions are ignored
  const auto & names = getParam<std::vector<TensorInputBufferName>>("inputs");
  const auto real = cellShape(ExpandEnum::REAL);
  const auto reciprocal = cellShape(ExpandEnum::RECIPROCAL);
  std::string real_input, reciprocal_input;
  for (const auto i : make_range(_n_inputs))
  {
    const auto & t = *_params[i];
    // only fields (at least the domain's cell dimensions) decide the space
    if (!t.defined() || t.dim() < static_cast<int64_t>(_dim))
      continue;
    const bool is_real = fitsCellShape(t, real);
    const bool is_reciprocal = fitsCellShape(t, reciprocal);
    if (!is_real && !is_reciprocal)
      paramError("inputs",
                 "The cell dimensions of input '",
                 names[i],
                 "' (shape ",
                 t.sizes(),
                 ") match neither the real space grid ",
                 torch::IntArrayRef(real),
                 " nor the reciprocal space grid ",
                 torch::IntArrayRef(reciprocal),
                 ".");
    // an input whose cell dimensions fit both grids (e.g. broadcast) does not decide
    if (is_real && !is_reciprocal && real_input.empty())
      real_input = names[i];
    if (is_reciprocal && !is_real && reciprocal_input.empty())
      reciprocal_input = names[i];
  }

  if (!real_input.empty() && !reciprocal_input.empty())
    paramError("inputs",
               "Input '",
               real_input,
               "' is a real space field and input '",
               reciprocal_input,
               "' a reciprocal space field. Inputs must all live in the same space.");
  if (!real_input.empty())
    return ExpandEnum::REAL;
  if (!reciprocal_input.empty())
    return ExpandEnum::RECIPROCAL;
  if (real == reciprocal)
    return ExpandEnum::REAL;
  paramError("expand",
             "The inputs do not determine whether the result lives in real or reciprocal space. "
             "Set expand = REAL or expand = RECIPROCAL.");
}

void
ParsedCompute::fixShape()
{
  const auto space = _expand;
  const auto cell = cellShape(space);
  const auto ndim = static_cast<int64_t>(_dim);

  // a scalar (constant expression) has neither cell nor value dimensions
  if (_u.dim() == 0)
    _u = _u.reshape(std::vector<int64_t>(ndim, 1));
  if (_u.dim() < ndim)
    mooseError("ParsedCompute produced a tensor of shape ",
               _u.sizes(),
               ", which has fewer than the ",
               _dim,
               " cell dimensions of the domain.");

  // in REAL_SPACE mode an owned-size cell dimension (e.g. from an unpadded input) is zero padded
  // to the ghost padded extent; constant_pad_nd lists the pads from the last dimension backwards,
  // so the value dimensions come first, unpadded
  if (_domain.isRealSpaceMode())
  {
    const auto & owned = _domain.getLocalGridSize();
    std::vector<int64_t> pad(2 * (_u.dim() - ndim), 0);
    bool needs_pad = false;
    for (int64_t d = ndim - 1; d >= 0; --d)
    {
      const auto cur = _u.size(d);
      const auto p = (cur > 1 && cur == owned[d] && cur < cell[d]) ? (cell[d] - cur) / 2 : 0;
      needs_pad = needs_pad || p > 0;
      pad.push_back(p);
      pad.push_back(p);
    }
    if (needs_pad)
      _u = torch::constant_pad_nd(_u, pad, 0.0);
  }

  if (!fitsCellShape(_u, cell))
    mooseError("ParsedCompute produced a tensor of shape ",
               _u.sizes(),
               ", whose cell dimensions do not match the ",
               space == ExpandEnum::RECIPROCAL ? "reciprocal" : "real",
               " space grid ",
               torch::IntArrayRef(cell),
               ".");

  // expand the cell dimensions, keep the value dimensions
  auto target = cell;
  target.insert(target.end(), _u.sizes().begin() + ndim, _u.sizes().end());
  if (!_u.sizes().equals(target))
  {
    _u = _u.expand(target);
    // ghost exchanges write into REAL_SPACE buffers in place, which needs distinct memory
    if (_domain.isRealSpaceMode())
      _u = _u.contiguous();
  }
}

void
ParsedCompute::realSpaceComputeBuffer()
{
  computeBuffer();
}
