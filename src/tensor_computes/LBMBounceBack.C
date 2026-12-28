/**********************************************************************/
/*                     DO NOT MODIFY THIS HEADER                      */
/*            Marlin, a Fourier spectral solver for MOOSE             */
/*                                                                    */
/*            Copyright 2024 Battelle Energy Alliance, LLC            */
/*                        ALL RIGHTS RESERVED                         */
/**********************************************************************/

#include "LBMBounceBack.h"
#include "Lattice.h"

using namespace torch::indexing;

registerMooseObject("MarlinApp", LBMBounceBack);

InputParameters
LBMBounceBack::validParams()
{
  InputParameters params = PopulationBC::validParams();
  params.addClassDescription(
      "Halfway bounce-back on a domain face or on the solid wall of the binary media.");
  params.addRequiredParam<TensorInputBufferName>("f_old", "Old state distribution function");
  params.addParam<bool>(
      "exclude_corners_x",
      false,
      "Whether or not apply bounceback in the corners of the domain along x axis");
  params.addParam<bool>(
      "exclude_corners_y",
      false,
      "Whether or not apply bounceback in the corners of the domain along y axis");
  params.addParam<bool>(
      "exclude_corners_z",
      false,
      "Whether or not apply bounceback in the corners of the domain along z axis");
  return params;
}

LBMBounceBack::LBMBounceBack(const InputParameters & parameters)
  : PopulationBC(parameters),
    _f_old(_tensor_problem.getBufferOld(getParam<TensorInputBufferName>("f_old"), 1)),
    _exclude_corners_x(getParam<bool>("exclude_corners_x")),
    _exclude_corners_y(getParam<bool>("exclude_corners_y")),
    _exclude_corners_z(getParam<bool>("exclude_corners_z"))
{
  // the cells along each axis that a face boundary bounces back (all of them, or all but the
  // corners)
  const std::array<bool, 3> exclude = {_exclude_corners_x, _exclude_corners_y, _exclude_corners_z};
  for (const auto a : make_range(3))
  {
    _start[a] = exclude[a] ? 1 : 0;
    _end[a] = exclude[a] ? _shape[a] - 1 : _shape[a];
  }

  // the incoming directions at each face, and their opposites
  for (const auto f : make_range(6u))
  {
    const auto in = _lattice.incoming(static_cast<DomainFace>(f));
    _face_dirs[f] = in.dirs;
    _face_opposite[f] = in.opposite;
  }
}

void
LBMBounceBack::apply(DomainFace face)
{
  const auto f = static_cast<unsigned int>(face);
  if (_face_dirs[f].numel() == 0)
    return;

  // the face's owned layer, without the excluded corners of the two axes along it
  const int64_t d = faceAxis(face);
  const int64_t a = d == 0 ? 1 : 0;
  const int64_t b = d == 2 ? 1 : 2;
  const auto i = faceIndex(face);
  auto u_face = _u_owned.select(d, i).slice(0, _start[a], _end[a]).slice(1, _start[b], _end[b]);
  auto f_old_face =
      _f_old_owned.select(d, i).slice(0, _start[a], _end[a]).slice(1, _start[b], _end[b]);

  // u[incoming] = f_old[opposite] for all Q simultaneously
  u_face.index_copy_(-1, _face_dirs[f], f_old_face.index_select(-1, _face_opposite[f]));
}

void
LBMBounceBack::applyWall()
{
  // the entries of the wall layer that streaming left empty (they came from a solid cell),
  // indexed on the first step
  if (_boundary_index.empty())
  {
    const auto wall = ownedView(wallLayer()).unsqueeze(-1).expand_as(_u_owned) == -1;
    const auto idx = torch::nonzero(wall & (_u_owned == 0));
    for (const auto d : make_range(idx.size(1)))
      _boundary_index.emplace_back(idx.select(1, d).contiguous());

    // every bounced-back entry is read from the opposite direction
    _opposite_index = _boundary_index;
    _opposite_index[3] = _lattice._op.to(torch::kLong).index_select(0, _boundary_index[3].tensor());
  }

  // gather/scatter only the boundary entries
  _u_owned.index_put_(_boundary_index, _f_old_owned.index(_opposite_index));
}

void
LBMBounceBack::computeBuffer()
{
  // the stream replaces the storage of f each substep
  _u_owned = ownedView(_u);

  const auto n_old = _f_old.size();
  if (n_old == 0)
    return;

  _f_old_owned = ownedView(_f_old[0]);

  PopulationBC::computeBuffer();

  _tensor_problem.solidMask().fill(_u_owned, _solid_values);
}
