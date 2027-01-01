/**********************************************************************/
/*                     DO NOT MODIFY THIS HEADER                      */
/*            Marlin, a Fourier spectral solver for MOOSE             */
/*                                                                    */
/*            Copyright 2024 Battelle Energy Alliance, LLC            */
/*                        ALL RIGHTS RESERVED                         */
/**********************************************************************/

#include "GrainTrackerData.h"

#include "GrainProperty.h"
#include "GrainTracker.h"
#include "TensorProblem.h"

#include <algorithm>
#include <numeric>

registerMooseObject("MarlinApp", GrainTrackerData);

InputParameters
GrainTrackerData::validParams()
{
  InputParameters params = GeneralVectorPostprocessor::validParams();
  params.addClassDescription(
      "Per-grain table of a GrainTracker: persistent id, parent id, order parameter, volume "
      "(cells), centroid (cell coordinates), and GrainProperty values. Rows are sorted by grain "
      "id; when the number of grains decreases the table is padded with rows of grain id -1.");
  params.addRequiredParam<TensorComputeName>("grain_tracker", "GrainTracker compute object.");
  params.addParam<std::vector<TensorComputeName>>(
      "properties", {}, "GrainProperty compute objects to include (one column per component).");
  return params;
}

GrainTrackerData::GrainTrackerData(const InputParameters & parameters)
  : GeneralVectorPostprocessor(parameters),
    _tensor_problem(TensorProblem::cast(this, this->_fe_problem)),
    _grain_tracker(
        _tensor_problem.getCompute<GrainTracker>(getParam<TensorComputeName>("grain_tracker"))),
    _id(declareVector("grain_id")),
    _parent(declareVector("parent_id")),
    _op(declareVector("order_parameter")),
    _volume(declareVector("volume"))
{
  static const std::array<std::string, 3> axis{{"x", "y", "z"}};
  for (unsigned int d = 0; d < _grain_tracker._dim; ++d)
    _centroid.push_back(&declareVector("centroid_" + axis[d]));

  for (const auto & name : getParam<std::vector<TensorComputeName>>("properties"))
  {
    auto & property = _tensor_problem.getCompute<GrainProperty>(name);
    _properties.push_back(&property);
    _property_vectors.emplace_back();
    const auto n = property.getNumComponents();
    for (unsigned int i = 0; i < n; ++i)
      _property_vectors.back().push_back(
          &declareVector(n == 1 ? std::string(name) : name + "_" + std::to_string(i)));
  }
}

void
GrainTrackerData::execute()
{
  const auto & grains = _grain_tracker.getGrains();
  std::vector<std::size_t> order(grains.size());
  std::iota(order.begin(), order.end(), 0);
  std::sort(order.begin(),
            order.end(),
            [&](std::size_t a, std::size_t b)
            { return grains[a].persistent_id < grains[b].persistent_id; });

  // MOOSE's table output keeps the stale trailing rows of a vector that shrinks,
  // so the vectors never shrink: rows beyond the current grain count are padding
  // (grain_id -1, all other columns zero)
  const auto n = grains.size();
  const auto rows = std::max(n, _id.size());
  _id.assign(rows, -1.0);
  _parent.assign(rows, 0.0);
  _op.assign(rows, 0.0);
  _volume.assign(rows, 0.0);
  for (auto * c : _centroid)
    c->assign(rows, 0.0);
  for (auto & vectors : _property_vectors)
    for (auto * v : vectors)
      v->assign(rows, 0.0);

  for (std::size_t i = 0; i < n; ++i)
  {
    const auto & g = grains[order[i]];
    _id[i] = g.persistent_id;
    _parent[i] = g.parent_id;
    _op[i] = g.new_color;
    _volume[i] = g.volume;
    for (std::size_t d = 0; d < _centroid.size(); ++d)
      (*_centroid[d])[i] = g.centroid[d];
    for (std::size_t p = 0; p < _properties.size(); ++p)
    {
      const auto & value = _properties[p]->getValue(g.persistent_id, g.parent_id);
      for (std::size_t k = 0; k < value.size(); ++k)
        (*_property_vectors[p][k])[i] = value[k];
    }
  }
}
