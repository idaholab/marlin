/**********************************************************************/
/*                     DO NOT MODIFY THIS HEADER                      */
/*            Marlin, a Fourier spectral solver for MOOSE             */
/*                                                                    */
/*            Copyright 2024 Battelle Energy Alliance, LLC            */
/*                        ALL RIGHTS RESERVED                         */
/**********************************************************************/

#include "PopulationBC.h"
#include "LatticeBoltzmannProblem.h"
#include "Lattice.h"

InputParameters
PopulationBC::validParams()
{
  InputParameters params = LatticeBoltzmannOperator::validParams();
  params += TensorBC::validParams();
  params.addClassDescription("Base class for the lattice Boltzmann boundary conditions.");
  return params;
}

PopulationBC::PopulationBC(const InputParameters & parameters)
  : LatticeBoltzmannOperator(parameters), TensorBC(parameters)
{
}

void
PopulationBC::initialize()
{
  const bool masked = _tensor_problem.solidMask().active();

  // the rank has wall cells if its media (with the ghost layers) has solid cells
  if (masked && (isWall() || isRegion()) && mediaHas(0))
    _owns_wall = true;

  // mark the wall layer now, from the media before the initial conditions run, so every wall BC
  // indexes the same cells, whenever it first applies
  if (masked && isWall())
    wallLayer();

  initBoundary();
}

bool
PopulationBC::mediaHas(int value) const
{
  const auto & media = _tensor_problem.solidMask().media();
  if (media.sum().item<int64_t>() == 0)
    return false;
  return torch::any(media == value).item<bool>();
}

const torch::Tensor &
PopulationBC::wallLayer() const
{
  return _tensor_problem.solidMask().wallLayer(
      _dim, _domain.getPeriodicDirections(), _domain.comm().size() > 1, _radius);
}

const std::vector<torch::indexing::TensorIndex> &
PopulationBC::maskIndex(int node) const
{
  return _tensor_problem.solidMask().index(
      node, _dim, _domain.getPeriodicDirections(), _domain.comm().size() > 1, _radius);
}

int64_t
PopulationBC::faceIndex(DomainFace face) const
{
  return isUpperFace(face) ? _shape[faceAxis(face)] - 1 : 0;
}

int64_t
PopulationBC::inwardIndex(DomainFace face, int64_t layers) const
{
  return isUpperFace(face) ? _shape[faceAxis(face)] - 1 - layers : layers;
}

void
PopulationBC::computeBuffer()
{
  if (isWall())
  {
    if (_owns_wall)
      applyWall();
  }
  else if (isRegion())
  {
    if (_owns_region)
      applyRegion();
  }
  else if (_domain.ownsFace(face()))
    apply(face());
}
