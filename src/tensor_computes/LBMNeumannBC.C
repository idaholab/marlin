
/**********************************************************************/
/*                    DO NOT MODIFY THIS HEADER                       */
/*             Swift, a Fourier spectral solver for MOOSE             */
/*                                                                    */
/*            Copyright 2024 Battelle Energy Alliance, LLC            */
/*                        ALL RIGHTS RESERVED                         */
/**********************************************************************/

#include "LBMNeumannBC.h"
#include "LatticeBoltzmannProblem.h"
#include "Lattice.h"

using namespace torch::indexing;

registerMooseObject("MarlinApp", LBMNeumannBC);

InputParameters
LBMNeumannBC::validParams()
{
  InputParameters params = LBMBoundaryCondition::validParams();
  params.addRequiredParam<TensorInputBufferName>("f_old", "Old state distribution function");
  params.addClassDescription("LBMNeumannBC object");
  params.addRequiredParam<TensorInputBufferName>("feq", "Equilibrium distribution function");
  params.addRequiredParam<TensorInputBufferName>("velocity", "Fluid velocity");
  params.addRequiredParam<TensorInputBufferName>("rho", "Fluid density");
  params.addParam<Real>("gradient",
                        "0.0"
                        "Gradient at the boundary");
  params.addParam<int>("region_id",
                       "0"
                       "Region ID for regional boundary condition");
  return params;
}

LBMNeumannBC::LBMNeumannBC(const InputParameters & parameters)
  : LBMBoundaryCondition(parameters),
    _f_old(_lb_problem.getBufferOld(getParam<TensorInputBufferName>("f_old"), 1)),
    _feq(getInputBuffer("feq")),
    _rho(getInputBuffer("rho")),
    _velocity(getInputBuffer("velocity")),
    _gradient_value(getParam<Real>("gradient"))
{

  if (isParamValid("region_id") && _tensor_problem.solidMask().active())
  {
    _region_id = getParam<int>("region_id");
    if (isBoundaryOwned(_region_id))
      _boundary_rank |= (1 << 7);
  }
  else if (!isParamValid("region_id") && _tensor_problem.solidMask().active())
    maskBoundary();

  // the incoming directions at each face
  _left_dirs = _lattice.incoming(DomainFace::LEFT).dirs;
  _right_dirs = _lattice.incoming(DomainFace::RIGHT).dirs;
  _bottom_dirs = _lattice.incoming(DomainFace::BOTTOM).dirs;
  _top_dirs = _lattice.incoming(DomainFace::TOP).dirs;
  _front_dirs = _lattice.incoming(DomainFace::FRONT).dirs;
  _back_dirs = _lattice.incoming(DomainFace::BACK).dirs;
}

torch::Tensor
LBMNeumannBC::boundaryEquilibrium(const torch::Tensor & velocity, const torch::Tensor & rho)
{
  // equilibrium at the given nodes only (leading dims of velocity), shape [..., Q], at the
  // neighbor density plus the gradient
  return _lattice.equilibrium(torch::add(rho, _gradient_value), velocity);
}

torch::Tensor
LBMNeumannBC::faceEquilibrium(int64_t dim, int64_t index)
{
  return boundaryEquilibrium(ownedView(_velocity).select(dim, index),
                             ownedView(_rho).select(dim, index));
}

torch::Tensor
LBMNeumannBC::nodeEquilibrium(const std::vector<torch::indexing::TensorIndex> & index)
{
  return boundaryEquilibrium(ownedView(_velocity).index(index), ownedView(_rho).index(index));
}

void
LBMNeumannBC::topBoundary()
{
  if (_top_dirs.numel() == 0)
    return;
  auto u_face = _u_owned.select(1, _shape[1] - 1);

  auto update = faceEquilibrium(1, _shape[1] - 1).index_select(-1, _top_dirs) +
                _f_old_owned.select(1, _shape[1] - 1).index_select(-1, _top_dirs) -
                _feq_owned.select(1, _shape[1] - 1).index_select(-1, _top_dirs);

  u_face.index_copy_(-1, _top_dirs, update);
}

void
LBMNeumannBC::bottomBoundary()
{
  if (_bottom_dirs.numel() == 0)
    return;
  auto u_face = _u_owned.select(1, 0);

  auto update = faceEquilibrium(1, 0).index_select(-1, _bottom_dirs) +
                _f_old_owned.select(1, 0).index_select(-1, _bottom_dirs) -
                _feq_owned.select(1, 0).index_select(-1, _bottom_dirs);

  u_face.index_copy_(-1, _bottom_dirs, update);
}

void
LBMNeumannBC::leftBoundary()
{
  if (_left_dirs.numel() == 0)
    return;
  auto u_face = _u_owned.select(0, 0);

  auto update = faceEquilibrium(0, 0).index_select(-1, _left_dirs) +
                _f_old_owned.select(0, 0).index_select(-1, _left_dirs) -
                _feq_owned.select(0, 0).index_select(-1, _left_dirs);

  u_face.index_copy_(-1, _left_dirs, update);
}

void
LBMNeumannBC::rightBoundary()
{
  if (_right_dirs.numel() == 0)
    return;
  auto u_face = _u_owned.select(0, _shape[0] - 1);

  auto update = faceEquilibrium(0, _shape[0] - 1).index_select(-1, _right_dirs) +
                _f_old_owned.select(0, _shape[0] - 1).index_select(-1, _right_dirs) -
                _feq_owned.select(0, _shape[0] - 1).index_select(-1, _right_dirs);

  u_face.index_copy_(-1, _right_dirs, update);
}

void
LBMNeumannBC::frontBoundary()
{
  if (_front_dirs.numel() == 0)
    return;
  auto u_face = _u_owned.select(2, 0);

  auto update = faceEquilibrium(2, 0).index_select(-1, _front_dirs) +
                _f_old_owned.select(2, 0).index_select(-1, _front_dirs) -
                _feq_owned.select(2, 0).index_select(-1, _front_dirs);

  u_face.index_copy_(-1, _front_dirs, update);
}

void
LBMNeumannBC::backBoundary()
{
  if (_back_dirs.numel() == 0)
    return;
  auto u_face = _u_owned.select(2, _shape[2] - 1);

  auto update = faceEquilibrium(2, _shape[2] - 1).index_select(-1, _back_dirs) +
                _f_old_owned.select(2, _shape[2] - 1).index_select(-1, _back_dirs) -
                _feq_owned.select(2, _shape[2] - 1).index_select(-1, _back_dirs);

  u_face.index_copy_(-1, _back_dirs, update);
}

void
LBMNeumannBC::wallBoundary()
{
  // all directions of the marked nodes: gather/scatter whole [K, Q] rows
  if (_lb_problem.getTotalSteps() == 0)
  {
    _boundary_index = nonzeroIndex(ownedView(_binary_mesh) == -1);
    // the media copy is not needed once the boundary entries are indexed
    _binary_mesh = torch::Tensor();
  }

  _u_owned.index_put_(_boundary_index,
                      nodeEquilibrium(_boundary_index) + _f_old_owned.index(_boundary_index) -
                          _feq_owned.index(_boundary_index));
}

void
LBMNeumannBC::regionalBoundary()
{
  // all directions of the marked nodes: gather/scatter whole [K, Q] rows
  if (_lb_problem.getTotalSteps() == 0)
  {
    _boundary_index = nonzeroIndex(ownedView(_binary_mesh) == _region_id);
    // the media copy is not needed once the boundary entries are indexed
    _binary_mesh = torch::Tensor();
  }

  _u_owned.index_put_(_boundary_index,
                      nodeEquilibrium(_boundary_index) + _f_old_owned.index(_boundary_index) -
                          _feq_owned.index(_boundary_index));
}

void
LBMNeumannBC::computeBuffer()
{
  // the stream replaces the storage of f each substep
  _u_owned = ownedView(_u);

  // Prepare f_old for active domain
  _f_old_owned = _f_old[0];
  for (unsigned int d = 0; d < _dim; d++)
    _f_old_owned = _f_old_owned.narrow(d, _radius, _shape[d]);

  // Cache owned views for the step to avoid repeated allocations
  _feq_owned = ownedView(_feq);

  LBMBoundaryCondition::computeBuffer(); // Executes the boundary assignments
}
