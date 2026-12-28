/**********************************************************************/
/*                     DO NOT MODIFY THIS HEADER                      */
/*            Marlin, a Fourier spectral solver for MOOSE             */
/*                                                                    */
/*            Copyright 2024 Battelle Energy Alliance, LLC            */
/*                        ALL RIGHTS RESERVED                         */
/**********************************************************************/

#include "LBMEquilibriumBC.h"
#include "Lattice.h"

registerMooseObject("MarlinApp", LBMDirichletBC);
registerMooseObject("MarlinApp", LBMNeumannBC);

template <LBMEquilibriumBCKind kind>
InputParameters
LBMEquilibriumBCTempl<kind>::validParams()
{
  InputParameters params = PopulationBC::validParams();
  params.addRequiredParam<TensorInputBufferName>("f_old", "Old state distribution function");
  params.addRequiredParam<TensorInputBufferName>("feq", "Equilibrium distribution function");
  params.addRequiredParam<TensorInputBufferName>("velocity", "Fluid velocity");
  params.addRequiredParam<TensorInputBufferName>("rho", "Fluid density");
  switch (kind)
  {
    case LBMEquilibriumBCKind::VALUE:
      params.addClassDescription("Non-equilibrium boundary condition with a prescribed boundary "
                                 "value of the zeroth moment.");
      params.addParam<Real>("value",
                            "0.0"
                            "Value at the boundary");
      break;
    case LBMEquilibriumBCKind::GRADIENT:
      params.addClassDescription(
          "Non-equilibrium boundary condition with a prescribed boundary gradient of the zeroth "
          "moment.");
      params.addParam<Real>("gradient",
                            "0.0"
                            "Gradient at the boundary");
      break;
  }
  params.addParam<int>("region_id",
                       "0"
                       "Region ID for the region boundary condition");
  return params;
}

template <LBMEquilibriumBCKind kind>
LBMEquilibriumBCTempl<kind>::LBMEquilibriumBCTempl(const InputParameters & parameters)
  : PopulationBC(parameters),
    _f_old(_tensor_problem.getBufferOld(getParam<TensorInputBufferName>("f_old"), 1)),
    _feq(getInputBuffer("feq")),
    _rho(getInputBuffer("rho")),
    _velocity(getInputBuffer("velocity")),
    _boundary_value(getParam<Real>(kind == LBMEquilibriumBCKind::VALUE ? "value" : "gradient"))
{
  if (kind == LBMEquilibriumBCKind::GRADIENT)
    for (const auto f : make_range(6u))
      _face_dirs[f] = _lattice.incoming(static_cast<DomainFace>(f)).dirs;
}

template <LBMEquilibriumBCKind kind>
void
LBMEquilibriumBCTempl<kind>::initBoundary()
{
  if (!_tensor_problem.solidMask().active())
    return;

  // the cells of the boundary: the region of the media, or the wall layer
  if (isParamValid("region_id"))
  {
    _region_id = getParam<int>("region_id");
    if (mediaHas(_region_id))
      _owns_region = true;
  }
  if (isRegion())
    _boundary_index = maskIndex(_region_id);
  else if (isWall())
    _boundary_index = maskIndex(-1);
}

template <LBMEquilibriumBCKind kind>
torch::Tensor
LBMEquilibriumBCTempl<kind>::boundaryEquilibrium(const torch::Tensor & velocity,
                                                 const torch::Tensor & rho)
{
  // equilibrium at the given nodes only (leading dims of velocity), shape [..., Q]
  switch (kind)
  {
    case LBMEquilibriumBCKind::VALUE:
      // at the boundary density
      return _lattice.equilibrium(torch::Tensor(), velocity).mul_(_boundary_value);
    case LBMEquilibriumBCKind::GRADIENT:
      // at the neighbor density plus the gradient
      return _lattice.equilibrium(torch::add(rho, _boundary_value), velocity);
  }
  mooseError("Unknown LBMEquilibriumBCKind");
}

template <LBMEquilibriumBCKind kind>
torch::Tensor
LBMEquilibriumBCTempl<kind>::faceEquilibrium(int64_t dim, int64_t index)
{
  return boundaryEquilibrium(ownedView(_velocity).select(dim, index),
                             kind == LBMEquilibriumBCKind::GRADIENT
                                 ? ownedView(_rho).select(dim, index)
                                 : torch::Tensor());
}

template <LBMEquilibriumBCKind kind>
torch::Tensor
LBMEquilibriumBCTempl<kind>::nodeEquilibrium(
    const std::vector<torch::indexing::TensorIndex> & index)
{
  return boundaryEquilibrium(ownedView(_velocity).index(index),
                             kind == LBMEquilibriumBCKind::GRADIENT ? ownedView(_rho).index(index)
                                                                    : torch::Tensor());
}

template <LBMEquilibriumBCKind kind>
void
LBMEquilibriumBCTempl<kind>::apply(DomainFace face)
{
  const int64_t d = faceAxis(face);
  const int64_t i = isUpperFace(face) ? _shape[d] - 1 : 0;
  auto u_face = _u_owned.select(d, i);

  switch (kind)
  {
    case LBMEquilibriumBCKind::VALUE:
      // every direction: select() applies to all of them at once
      u_face.copy_(faceEquilibrium(d, i) + _f_old_owned.select(d, i) - _feq_owned.select(d, i));
      break;

    case LBMEquilibriumBCKind::GRADIENT:
    {
      // the incoming directions only
      const auto & dirs = _face_dirs[static_cast<unsigned int>(face)];
      if (dirs.numel() == 0)
        return;
      auto update = faceEquilibrium(d, i).index_select(-1, dirs) +
                    _f_old_owned.select(d, i).index_select(-1, dirs) -
                    _feq_owned.select(d, i).index_select(-1, dirs);
      u_face.index_copy_(-1, dirs, update);
      break;
    }
  }
}

template <LBMEquilibriumBCKind kind>
void
LBMEquilibriumBCTempl<kind>::markedBoundary()
{
  // all directions of the marked nodes: gather/scatter whole [K, Q] rows, in a single
  // vectorized pass
  _u_owned.index_put_(_boundary_index,
                      nodeEquilibrium(_boundary_index) + _f_old_owned.index(_boundary_index) -
                          _feq_owned.index(_boundary_index));
}

template <LBMEquilibriumBCKind kind>
void
LBMEquilibriumBCTempl<kind>::applyWall()
{
  markedBoundary();
}

template <LBMEquilibriumBCKind kind>
void
LBMEquilibriumBCTempl<kind>::applyRegion()
{
  markedBoundary();
}

template <LBMEquilibriumBCKind kind>
void
LBMEquilibriumBCTempl<kind>::computeBuffer()
{
  // the stream replaces the storage of f each substep
  _u_owned = ownedView(_u);

  // Prepare f_old for active domain
  _f_old_owned = ownedView(_f_old[0]);

  // Cache owned views for the step to avoid repeated allocations in the loops
  _feq_owned = ownedView(_feq);

  PopulationBC::computeBuffer(); // Executes the boundary assignments
}

template class LBMEquilibriumBCTempl<LBMEquilibriumBCKind::VALUE>;
template class LBMEquilibriumBCTempl<LBMEquilibriumBCKind::GRADIENT>;
