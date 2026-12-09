/**********************************************************************/
/*                     DO NOT MODIFY THIS HEADER                      */
/*            Marlin, a Fourier spectral solver for MOOSE             */
/*                                                                    */
/*            Copyright 2024 Battelle Energy Alliance, LLC            */
/*                        ALL RIGHTS RESERVED                         */
/**********************************************************************/

#include "LBMNonEquilibriumExtrapolation.h"
#include "LatticeBoltzmannProblem.h"
#include "Lattice.h"

using namespace torch::indexing;

registerMooseObject("MarlinApp", LBMNonEquilibriumExtrapolation);

InputParameters
LBMNonEquilibriumExtrapolation::validParams()
{
  InputParameters params = LBMBoundaryCondition::validParams();
  params.addClassDescription(
      "Non-equilibrium extrapolation boundary condition (Guo et al., 2002). "
      "Reconstructs the boundary distribution as f = f^eq(prescribed) + f^neq(interior), "
      "where the missing moment is extrapolated from interior nodes. "
      "Density, velocity, and equilibrium are computed on-the-fly from the streamed population.");

  MooseEnum prescribe_type("velocity density", "velocity");
  params.addParam<MooseEnum>("prescribe_type",
                             prescribe_type,
                             "Quantity prescribed at the boundary. "
                             "'velocity': prescribe ux/uy/uz and extrapolate density. "
                             "'density': prescribe rho and extrapolate velocity.");

  MooseEnum order("first second", "first");
  params.addParam<MooseEnum>(
      "order",
      order,
      "Extrapolation order for the non-prescribed quantity. "
      "'first': use one interior neighbor. "
      "'second': use two interior neighbors (requires domain >= 3 nodes per side).");

  params.addParam<std::string>("ux", "0.0", "Prescribed x-velocity (prescribe_type = velocity)");
  params.addParam<std::string>("uy", "0.0", "Prescribed y-velocity (prescribe_type = velocity)");
  params.addParam<std::string>("uz", "0.0", "Prescribed z-velocity (prescribe_type = velocity)");

  params.addParam<std::string>(
      "prescribed_rho", "1.0", "Prescribed density (prescribe_type = density)");

  return params;
}

LBMNonEquilibriumExtrapolation::LBMNonEquilibriumExtrapolation(const InputParameters & parameters)
  : LBMBoundaryCondition(parameters),
    _prescribe_type(getParam<MooseEnum>("prescribe_type")),
    _order(getParam<MooseEnum>("order") == "second" ? 2 : 1),
    _prescribed_u({_lb_problem.getConstant<Real>(getParam<std::string>("ux")),
                   _lb_problem.getConstant<Real>(getParam<std::string>("uy")),
                   _lb_problem.getConstant<Real>(getParam<std::string>("uz"))}),
    _prescribed_rho(_lb_problem.getConstant<Real>(getParam<std::string>("prescribed_rho")))
{
}

torch::Tensor
LBMNonEquilibriumExtrapolation::computeDensitySlice(const torch::Tensor & f_slice) const
{
  return f_slice.sum(-1, /*keepdim=*/true);
}

torch::Tensor
LBMNonEquilibriumExtrapolation::computeVelocitySlice(const torch::Tensor & f_slice,
                                                     const torch::Tensor & rho_slice) const
{
  // u = sum_i f_i e_i / rho, [..., dim]
  return torch::matmul(f_slice, _lattice.velocities()).div_(rho_slice);
}

void
LBMNonEquilibriumExtrapolation::applyNEE(int dim, int64_t b_idx, int64_t n1_idx, int64_t n2_idx)
{
  // density, velocity and non-equilibrium part at the interior neighbor n1 (and n2), each slice
  // keeping a size-1 axis along dim
  const auto f_n1 = _u_owned.narrow(dim, n1_idx, 1);
  const auto rho_n1 = computeDensitySlice(f_n1);
  const auto u_n1 = computeVelocitySlice(f_n1, rho_n1);
  const auto f_neq_n1 = f_n1 - _lattice.equilibrium(rho_n1, u_n1);

  torch::Tensor f_n2, rho_n2, u_n2;
  if (_order == 2)
  {
    f_n2 = _u_owned.narrow(dim, n2_idx, 1);
    rho_n2 = computeDensitySlice(f_n2);
    u_n2 = computeVelocitySlice(f_n2, rho_n2);
  }

  // boundary density and velocity: one prescribed, the other extrapolated from the interior
  torch::Tensor rho_b, u_b;
  if (_prescribe_type == "velocity")
  {
    rho_b = _order == 1 ? rho_n1 : 2.0 * rho_n1 - rho_n2;
    u_b = torch::empty_like(u_n1);
    for (const auto d : make_range(_lattice.dim()))
      u_b.select(-1, d).fill_(_prescribed_u[d]);
  }
  else if (_prescribe_type == "density")
  {
    rho_b = torch::full_like(rho_n1, _prescribed_rho);
    u_b = _order == 1 ? u_n1 : 2.0 * u_n1 - u_n2;
  }
  else
    mooseError("Invalid prescribe_type for NEE boundary condition");

  // equilibrium at the boundary plus the extrapolated non-equilibrium part
  auto result = _lattice.equilibrium(rho_b, u_b);
  if (_order == 1)
    result += f_neq_n1;
  else
    result += 2.0 * f_neq_n1 - (f_n2 - _lattice.equilibrium(rho_n2, u_n2));

  // Write into the boundary plane of the output tensor.
  _u_owned.narrow(dim, b_idx, 1).copy_(result);
}

void
LBMNonEquilibriumExtrapolation::leftBoundary()
{
  // x = 0;  interior neighbors at x = 1 and x = 2
  applyNEE(0, 0, 1, 2);
}

void
LBMNonEquilibriumExtrapolation::rightBoundary()
{
  // x = Nx-1;  interior neighbors at Nx-2 and Nx-3
  applyNEE(0, _shape[0] - 1, _shape[0] - 2, _shape[0] - 3);
}

void
LBMNonEquilibriumExtrapolation::bottomBoundary()
{
  // y = 0;  interior neighbors at y = 1 and y = 2
  applyNEE(1, 0, 1, 2);
}

void
LBMNonEquilibriumExtrapolation::topBoundary()
{
  // y = Ny-1;  interior neighbors at Ny-2 and Ny-3
  applyNEE(1, _shape[1] - 1, _shape[1] - 2, _shape[1] - 3);
}

void
LBMNonEquilibriumExtrapolation::frontBoundary()
{
  // z = 0;  interior neighbors at z = 1 and z = 2
  applyNEE(2, 0, 1, 2);
}

void
LBMNonEquilibriumExtrapolation::backBoundary()
{
  // z = Nz-1;  interior neighbors at Nz-2 and Nz-3
  applyNEE(2, _shape[2] - 1, _shape[2] - 2, _shape[2] - 3);
}

void
LBMNonEquilibriumExtrapolation::computeBuffer()
{
  // the stream replaces the storage of f each substep
  _u_owned = ownedView(_u);

  LBMBoundaryCondition::computeBuffer();
  _tensor_problem.solidMask().fill(_u_owned, _solid_values);
}
