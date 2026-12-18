/**********************************************************************/
/*                     DO NOT MODIFY THIS HEADER                      */
/*            Marlin, a Fourier spectral solver for MOOSE             */
/*                                                                    */
/*            Copyright 2024 Battelle Energy Alliance, LLC            */
/*                        ALL RIGHTS RESERVED                         */
/**********************************************************************/

#include "GrainProperty.h"

#include "DelimitedFileReader.h"
#include "GrainOrientation.h"
#include "GrainTracker.h"
#include "MarlinUtils.h"
#include "TensorProblem.h"

#include <cmath>

registerMooseObject("MarlinApp", GrainProperty);

InputParameters
GrainProperty::validParams()
{
  InputParameters params = TensorOperatorBase::validParams();
  params.addClassDescription(
      "Per-grain property (e.g. an orientation) attached to the persistent grain ids of a "
      "GrainTracker, written as per-order-parameter and/or dominant-grain fields.");
  params.addRequiredParam<TensorComputeName>("grain_tracker", "GrainTracker compute object.");
  MooseEnum source("constant random random_quaternion file", "constant");
  params.addParam<MooseEnum>(
      "source",
      source,
      "Source of the value of a new grain: `constant` (default_value), `random` (uniform in "
      "`range`, per component), `random_quaternion` (uniformly distributed rotation, 4 "
      "components w x y z), or `file` (rows `id v1 ... vk`; ids missing in the file get "
      "default_value). Random values are a hash of the seed and the grain id.");
  params.addRangeCheckedParam<unsigned int>(
      "components", 1, "components > 0", "Number of components of the property.");
  params.addParam<unsigned int>("seed", 0, "Seed of the random sources.");
  params.addParam<std::vector<Real>>("range", {0.0, 1.0}, "Lower and upper bound of `random`.");
  params.addParam<FileName>("file", "Property file for `source = file`.");
  params.addParam<std::vector<Real>>(
      "default_value",
      "Value for `constant` and for grains missing in the file (default: zero), one entry per "
      "component.");
  params.addParam<std::vector<Real>>(
      "background_value",
      "Field value where no grain is present (default: zero), one entry per component.");
  params.addParam<bool>("inherit_from_parent",
                        true,
                        "Grains that split off another grain take the value of their parent.");
  params.addParam<std::vector<TensorOutputBufferName>>(
      "op_buffers",
      {},
      "Output buffers, one per order parameter of the tracker (in the order of its op_buffers). "
      "Buffer c holds the value of the grain occupying order parameter c within halo_width of "
      "each cell; a trailing dimension holds the components if there are more than one.");
  params.addParam<TensorOutputBufferName>(
      "grain_buffer", "Output buffer holding the value of the grain that owns each cell.");
  return params;
}

namespace
{
std::vector<Real>
componentVector(const InputParameters & params,
                const std::string & name,
                unsigned int n,
                const MooseObject & object)
{
  if (!params.isParamValid(name))
    return std::vector<Real>(n, 0.0);
  const auto v = params.get<std::vector<Real>>(name);
  if (v.size() != n)
    object.paramError(name, "Expected ", n, " value(s), one per component.");
  return v;
}
}

GrainProperty::GrainProperty(const InputParameters & parameters)
  : TensorOperatorBase(parameters),
    _tracker_name(getParam<TensorComputeName>("grain_tracker")),
    _tracker(nullptr),
    _source(getParam<MooseEnum>("source")),
    _n_components(_source == "random_quaternion" ? 4 : getParam<unsigned int>("components")),
    _seed(getParam<unsigned int>("seed")),
    _range(getParam<std::vector<Real>>("range")),
    _default_value(componentVector(parameters, "default_value", _n_components, *this)),
    _background_value(componentVector(parameters, "background_value", _n_components, *this)),
    _inherit(getParam<bool>("inherit_from_parent")),
    _grain_output(nullptr),
    _last_tracking_step(0)
{
  if (_source == "random_quaternion" && parameters.isParamSetByUser("components") &&
      getParam<unsigned int>("components") != 4)
    paramError("components", "A quaternion has 4 components.");
  if (_range.size() != 2)
    paramError("range", "Expected a lower and an upper bound.");

  if (_source == "file")
  {
    if (!isParamValid("file"))
      paramError("file", "A property file is required for `source = file`.");
    MooseUtils::DelimitedFileReader reader(getParam<FileName>("file"), &_communicator);
    reader.setFormatFlag(MooseUtils::DelimitedFileReader::FormatFlag::ROWS);
    reader.setHeaderFlag(MooseUtils::DelimitedFileReader::HeaderFlag::OFF);
    reader.setComment("#");
    reader.read();
    for (const auto & row : reader.getData())
    {
      if (row.size() != _n_components + 1)
        paramError("file",
                   "Every row must hold a grain id followed by ",
                   _n_components,
                   " value(s).");
      const auto id = static_cast<int64_t>(std::llround(row[0]));
      if (!_file_values.emplace(id, std::vector<Real>(row.begin() + 1, row.end())).second)
        paramError("file", "Grain id ", id, " appears more than once.");
    }
  }
  else if (isParamValid("file"))
    paramError("file", "A property file is only used with `source = file`.");

  // run after the tracker
  _requested_buffers.insert(GrainTracker::dependencyItem(_tracker_name));

  for (const auto & name : getParam<std::vector<TensorOutputBufferName>>("op_buffers"))
    _op_outputs.push_back(&getOutputBufferByName<torch::Tensor>(name));
  if (isParamValid("grain_buffer"))
    _grain_output =
        &getOutputBufferByName<torch::Tensor>(getParam<TensorOutputBufferName>("grain_buffer"));
}

std::vector<Real>
GrainProperty::sourceValue(int64_t persistent_id) const
{
  if (_source == "random")
  {
    std::vector<Real> v(_n_components);
    for (unsigned int i = 0; i < _n_components; ++i)
      v[i] = _range[0] +
             (_range[1] - _range[0]) * GrainOrientation::uniformHash(_seed, persistent_id, i);
    return v;
  }
  if (_source == "random_quaternion")
  {
    const auto q = GrainOrientation::randomQuaternion(_seed, persistent_id);
    return std::vector<Real>(q.begin(), q.end());
  }
  if (_source == "file")
  {
    const auto it = _file_values.find(persistent_id);
    if (it != _file_values.end())
      return it->second;
  }
  return _default_value;
}

const std::vector<Real> &
GrainProperty::getValue(int64_t persistent_id, int64_t parent_id)
{
  const auto it = _values.find(persistent_id);
  if (it != _values.end())
    return it->second;

  // a split child takes the value of its parent (which may itself be unseen so
  // far if it is an id of the initial grain id map)
  if (_inherit && parent_id >= 0 && parent_id != persistent_id)
    return _values.emplace(persistent_id, getValue(parent_id)).first->second;
  return _values.emplace(persistent_id, sourceValue(persistent_id)).first->second;
}

torch::Tensor
GrainProperty::makeField(const torch::Tensor & table, const torch::Tensor & ids) const
{
  // row 0 of the table is the background
  auto values = table.index({ids.to(torch::kInt64) + 1});
  if (_n_components == 1)
    values = values.squeeze(-1);
  return _tracker->toBufferLayout(values, _background_value);
}

void
GrainProperty::computeBuffer()
{
  if (!_tracker)
  {
    _tracker = &_tensor_problem.getCompute<GrainTracker>(_tracker_name);
    if (!_op_outputs.empty() && _op_outputs.size() != _tracker->getNumOps())
      paramError("op_buffers",
                 "Expected one buffer per order parameter of the grain tracker (",
                 _tracker->getNumOps(),
                 ").");
  }

  // the grain data only changes in tracking steps
  if (_tracker->getTrackingStep() == _last_tracking_step)
    return;
  _last_tracking_step = _tracker->getTrackingStep();

  // assign values to new grains
  const auto & grains = _tracker->getGrains();
  for (const auto & g : grains)
    getValue(g.persistent_id, g.parent_id);

  if (_op_outputs.empty() && !_grain_output)
    return;

  // device table indexed by persistent id + 1 (row 0: background)
  const auto n_rows = _tracker->getPersistentIdEnd() + 1;
  std::vector<double> flat(static_cast<std::size_t>(n_rows) * _n_components);
  for (int64_t r = 0; r < n_rows; ++r)
    std::copy(_background_value.begin(), _background_value.end(), flat.begin() + r * _n_components);
  for (const auto & g : grains)
  {
    const auto & v = _values.at(g.persistent_id);
    std::copy(v.begin(), v.end(), flat.begin() + (g.persistent_id + 1) * _n_components);
  }
  const auto table =
      torch::from_blob(flat.data(),
                       {n_rows, static_cast<int64_t>(_n_components)},
                       torch::TensorOptions().dtype(torch::kFloat64))
          .to(MooseTensor::floatTensorOptions());

  if (_grain_output)
    *_grain_output = makeField(table, _tracker->getGrainIds());

  const auto & op_ids = _tracker->getOpGrainIds();
  for (std::size_t c = 0; c < _op_outputs.size(); ++c)
    *_op_outputs[c] = makeField(table, op_ids.select(-1, static_cast<int64_t>(c)));
}
