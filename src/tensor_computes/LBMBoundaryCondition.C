/**********************************************************************/
/*                     DO NOT MODIFY THIS HEADER                      */
/*            Marlin, a Fourier spectral solver for MOOSE             */
/*                                                                    */
/*            Copyright 2024 Battelle Energy Alliance, LLC            */
/*                        ALL RIGHTS RESERVED                         */
/**********************************************************************/

#include "LBMBoundaryCondition.h"
#include "LatticeBoltzmannProblem.h"
#include "Lattice.h"

InputParameters
LBMBoundaryCondition::validParams()
{
  InputParameters params = LatticeBoltzmannOperator::validParams();
  MooseEnum boundary("top bottom left right front back wall regional");
  params.addRequiredParam<MooseEnum>(
      "boundary", boundary, "Edges/Faces where boundary condition is applied.");
  params.addClassDescription("LBMBoundaryCondition object.");
  return params;
}

LBMBoundaryCondition::LBMBoundaryCondition(const InputParameters & parameters)
  : LatticeBoltzmannOperator(parameters),
    _boundary(getParam<MooseEnum>("boundary").getEnum<Boundary>())
{

  // bit b is set if this rank owns the face of Boundary value b
  constexpr std::array<DomainFace, 6> faces = {DomainFace::TOP,
                                               DomainFace::BOTTOM,
                                               DomainFace::LEFT,
                                               DomainFace::RIGHT,
                                               DomainFace::FRONT,
                                               DomainFace::BACK};
  for (const auto b : index_range(faces))
    if (_domain.ownsFace(faces[b]))
      _boundary_rank |= (1 << b);

  // for binary media: only wall/regional boundaries need their own (marked) copy of the media,
  // and only until their boundary entries are indexed on the first step
  if (_tensor_problem.solidMask().active() &&
      (_boundary == Boundary::wall || _boundary == Boundary::regional))
  {
    const torch::Tensor & binary_mesh = _tensor_problem.solidMask().media();
    _binary_mesh = binary_mesh.clone();
    // mark 6 (64 in decimal) for wall boundary ownership
    if (isBoundaryOwned(0))
      _boundary_rank |= (1 << 6);
  }
}

void
LBMBoundaryCondition::maskBoundary()
{
  // face boundaries do not keep a copy of the media
  if (!_binary_mesh.defined())
    return;

  // If rank > 0, we have ghost layers, so we use 0 padding (consume the ghosts)
  int p = (_domain.comm().size() > 1) ? 0 : 1;

  // [x, y, z] (a unit z axis in 2D)
  auto mesh = zView(_binary_mesh);
  auto zeros_mask = (mesh == 0).to(MooseTensor::floatTensorOptions());
  zeros_mask = zeros_mask.unsqueeze(0).unsqueeze(0);

  // In serial there are no ghost layers, so wrap the mask around periodic directions. Zero
  // padding would miss solids that neighbor a fluid cell only across a periodic face, leaving
  // those cells without bounce-back while streaming (torch::roll) still wraps around.
  if (p == 1)
  {
    const auto & periodic = _domain.getPeriodicDirections();
    // z_lo, z_hi, y_lo, y_hi, x_lo, x_hi
    std::vector<int64_t> pad(6, 0);
    for (const auto d : make_range(_domain.getDim()))
      if (periodic[d])
        pad[4 - 2 * d] = pad[5 - 2 * d] = 1;
    zeros_mask = torch::nn::functional::pad(
        zeros_mask, torch::nn::functional::PadFuncOptions(pad).mode(torch::kCircular));
    for (const auto d : make_range(_domain.getDim()))
      if (!periodic[d])
      {
        std::vector<int64_t> zpad(6, 0);
        zpad[4 - 2 * d] = zpad[5 - 2 * d] = 1;
        zeros_mask =
            torch::nn::functional::pad(zeros_mask, torch::nn::functional::PadFuncOptions(zpad));
      }
    p = 0;
  }

  torch::Tensor has_zero_neighbor;
  if (_domain.getDim() == 2)
    has_zero_neighbor = torch::max_pool3d(zeros_mask, {3, 3, 1}, {1, 1, 1}, {p, p, 0});

  else if (_domain.getDim() == 3)
    has_zero_neighbor = torch::max_pool3d(zeros_mask, {3, 3, 3}, {1, 1, 1}, {p, p, p});

  else
    mooseError("Domain dimension not supported.");

  has_zero_neighbor = has_zero_neighbor.squeeze(0).squeeze(0);

  // Align the views
  auto owned_mesh = (_domain.comm().size() > 1) ? ownedView(_binary_mesh) : mesh;

  auto boundary_mask = (owned_mesh > 0) & (has_zero_neighbor > 0);
  owned_mesh.copy_(torch::where(boundary_mask, torch::full_like(owned_mesh, -1), owned_mesh));
}

std::vector<torch::indexing::TensorIndex>
LBMBoundaryCondition::nonzeroIndex(const torch::Tensor & mask)
{
  const auto idx = torch::nonzero(mask);
  std::vector<torch::indexing::TensorIndex> columns;
  for (const auto d : make_range(idx.size(1)))
    columns.emplace_back(idx.select(1, d).contiguous());
  return columns;
}

bool
LBMBoundaryCondition::isBoundaryOwned(const int & value)
{
  if (!_tensor_problem.solidMask().active() || !_binary_mesh.defined())
    return false;

  if (_binary_mesh.sum().item<int64_t>() == 0)
    return false;

  return torch::any(_binary_mesh == value).item<bool>();
}

void
LBMBoundaryCondition::computeBuffer()
{
  // Cast the enum to the underlying bit value for the check
  const uint8_t bit = (1 << static_cast<int>(_boundary));

  if (!(_boundary_rank & bit))
    return;

  switch (_boundary)
  {
    case Boundary::left:
      leftBoundary();
      break;
    case Boundary::right:
      rightBoundary();
      break;
    case Boundary::bottom:
      bottomBoundary();
      break;
    case Boundary::top:
      topBoundary();
      break;
    case Boundary::front:
      frontBoundary();
      break;
    case Boundary::back:
      backBoundary();
      break;
    case Boundary::wall:
      wallBoundary();
      break;
    case Boundary::regional:
      regionalBoundary();
      break;
    default:
      mooseError("Undefined boundary names");
  }
}
