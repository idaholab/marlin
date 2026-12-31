/**********************************************************************/
/*                     DO NOT MODIFY THIS HEADER                      */
/*            Marlin, a Fourier spectral solver for MOOSE             */
/*                                                                    */
/*            Copyright 2024 Battelle Energy Alliance, LLC            */
/*                        ALL RIGHTS RESERVED                         */
/**********************************************************************/

#include "TensorRobinBC.h"
#include "DomainAction.h"

registerMooseObject("MarlinApp", TensorRobinBC);

InputParameters
TensorRobinBC::validParams()
{
  InputParameters params = GhostBC::validParams();
  params.addParam<Real>("a", 1, "Robin coefficient on u (a*u + b*du/dn = c).");
  params.addParam<Real>("b", 0, "Robin coefficient on du/dn (a*u + b*du/dn = c).");
  BoundaryData::addParams(
      params,
      {"c", "c_function", "c_buffer"},
      0,
      "Robin right-hand-side value (a*u + b*du/dn = c).",
      "Function giving c along the face, evaluated at the face position at the solve time.",
      "Buffer whose first owned cell layer next to the face holds c along the face. The compute "
      "that writes it must evaluate c at the face position, not at the cell centers.");
  params.addClassDescription(
      "General Robin boundary condition a*u + b*du/dn = c on a non-periodic domain face.");
  return params;
}

TensorRobinBC::TensorRobinBC(const InputParameters & parameters)
  : GhostBC(parameters),
    FunctionInterface(this),
    _a(getParam<Real>("a")),
    _b(getParam<Real>("b")),
    _c(*this, *this, _face, {"c", "c_function", "c_buffer"})
{
  // the ghost value divides by a/2 + b/dx (see RobinGhost::coefficientOnU0); this also rejects a =
  // b = 0
  const auto dx = _domain.getGridSpacing()(faceDim());
  if (std::abs(_a / 2.0 + _b / dx) <= 1e-12 * (std::abs(_a) / 2.0 + std::abs(_b) / dx))
    paramError(
        "a", "a/2 + b/dx must be nonzero (dx = ", dx, " is the grid spacing normal to the face).");
}

void
TensorRobinBC::fillGhostCellsStatic(torch::Tensor & buffer,
                                    bool is_upper_face,
                                    int64_t face_dim,
                                    unsigned int ghost_layers,
                                    int64_t halo,
                                    int64_t owned_extent,
                                    Real a,
                                    Real b,
                                    const torch::Tensor & c,
                                    Real dx)
{
  if (const auto layer = zeroDenominatorLayer(a, b, dx, ghost_layers); layer < ghost_layers)
    ::mooseError("TensorRobinBC with ",
                 ghost_layers,
                 " ghost layers requires a/2 + b/(",
                 2 * layer + 1,
                 "*dx) to be nonzero (dx = ",
                 dx,
                 " is the grid spacing normal to the face).");
  if (int64_t(ghost_layers) > owned_extent)
    ::mooseError("TensorRobinBC fills ghost layer l from owned cell l, but ",
                 ghost_layers,
                 " ghost layers were requested next to ",
                 owned_extent,
                 " owned cells.");

  // Marlin's real-space grid is cell-centered (axis built from min+dx/2 ... max-dx/2), so the
  // face sits midway between owned cell l (counted from the face) and ghost layer l, which are
  // (2l + 1) dx apart. Each layer applies the Robin relation to that pair, with the central
  // difference over the pair for du/dn. This is exact for linear fields and gives the even
  // mirror ghost_l = u_l for zero flux and the odd mirror ghost_l = 2c - u_l for Dirichlet. The
  // lower and upper face reduce to the same formula (RobinGhost::coefficientOnU0 / constantTerm)
  // because the ghost is always the cell on the outward side.
  for (const auto l : make_range(int64_t(ghost_layers)))
  {
    const auto spacing = (2.0 * l + 1.0) * dx;
    const auto u_l = is_upper_face ? buffer.narrow(face_dim, halo + owned_extent - 1 - l, 1)
                                   : buffer.narrow(face_dim, halo + l, 1);
    auto ghost_l = is_upper_face ? buffer.narrow(face_dim, halo + owned_extent + l, 1)
                                 : buffer.narrow(face_dim, halo - 1 - l, 1);
    ghost_l.copy_(RobinGhost::coefficientOnU0(a, b, spacing) * u_l +
                  c * RobinGhost::constantTerm(a, b, 1.0, spacing));
  }
}

unsigned int
TensorRobinBC::zeroDenominatorLayer(Real a, Real b, Real dx, unsigned int ghost_layers)
{
  // layer l divides by a/2 + b/((2l + 1) dx)
  for (const auto l : make_range(ghost_layers))
  {
    const auto spacing = (2.0 * l + 1.0) * dx;
    if (std::abs(a / 2.0 + b / spacing) <= 1e-12 * (std::abs(a) / 2.0 + std::abs(b) / spacing))
      return l;
  }
  return ghost_layers;
}

void
TensorRobinBC::fillGhostCells(torch::Tensor & buffer,
                              unsigned int ghost_layers,
                              int64_t halo,
                              int64_t owned_extent,
                              Real dx) const
{
  fillGhostCellsStatic(buffer,
                       isUpperFace(),
                       static_cast<int64_t>(faceDim()),
                       ghost_layers,
                       halo,
                       owned_extent,
                       _a,
                       _b,
                       _c.value(),
                       dx);
}

void
TensorRobinBC::checkGhostLayers(unsigned int ghost_layers, Real dx) const
{
  if (const auto layer = zeroDenominatorLayer(_a, _b, dx, ghost_layers); layer < ghost_layers)
    paramError("a",
               "Buffer '",
               getBufferName(),
               "' is read with ",
               ghost_layers,
               " ghost layers, and ghost layer ",
               layer + 1,
               " divides by a/2 + b/(",
               2 * layer + 1,
               "*dx), which is zero (dx = ",
               dx,
               " is the grid spacing normal to the face).");
}

void
TensorRobinBC::prepareFaceData()
{
  _c.prepare(_tensor_problem.getBufferGhostLayers(getBufferName()));
}
