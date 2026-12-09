/**********************************************************************/
/*                     DO NOT MODIFY THIS HEADER                      */
/*            Marlin, a Fourier spectral solver for MOOSE             */
/*                                                                    */
/*            Copyright 2024 Battelle Energy Alliance, LLC            */
/*                        ALL RIGHTS RESERVED                         */
/**********************************************************************/

#include "BiharmonicOperator.h"
#include "TensorProblem.h"
#include "LatticeBoltzmannProblem.h"
#include "TensorRobinBC.h"
#include "DomainAction.h"
#include "IsotropicDiscretization.h"

registerMooseObject("MarlinApp", CentralBiharmonic);
registerMooseObject("MarlinApp", IsotropicBiharmonic);
registerMooseObject("MarlinApp", SpectralBiharmonic);

template <Discretization discretization>
InputParameters
BiharmonicOperatorTempl<discretization>::validParams()
{
  InputParameters params = TensorOperator<torch::Tensor>::validParams();
  params.addRequiredParam<TensorInputBufferName>("input", "The input buffer");
  params.addParam<Real>("factor", 1, "Pre-factor for the biharmonic");
  switch (discretization)
  {
    case Discretization::CENTRAL:
      params.addParam<MooseEnum>("stencil_width",
                                 MooseEnum("3=3 5=5", "3"),
                                 "Stencil width of the Laplacian that is applied twice (3 => "
                                 "3-point, 5 => 5-point)");
      params.addClassDescription("Computes factor * Laplacian(Laplacian(input)) with the 3- or "
                                 "5-point central Laplacian applied twice.");
      break;
    case Discretization::ISOTROPIC:
      params.addClassDescription("Computes factor * Laplacian(Laplacian(input)) with the "
                                 "isotropic Laplacian of the [Lattice] applied twice.");
      break;
    case Discretization::SPECTRAL:
      params.addClassDescription(
          "Computes factor * Laplacian(Laplacian(input)) as k^4 in Fourier space.");
      break;
  }
  return params;
}

template <Discretization discretization>
BiharmonicOperatorTempl<discretization>::BiharmonicOperatorTempl(const InputParameters & parameters)
  : TensorOperator<torch::Tensor>(parameters),
    _laplacian_radius(discretization == Discretization::CENTRAL
                          ? (getParam<MooseEnum>("stencil_width") == 5 ? 2u : 1u)
                          : (discretization == Discretization::ISOTROPIC ? 1u : 0u)),
    _input_name(getParam<TensorInputBufferName>("input")),
    _u_in(getInputBufferByName(_input_name, 2 * _laplacian_radius)),
    _factor(getParam<Real>("factor")),
    _two_stage(false)
{
  switch (discretization)
  {
    case Discretization::CENTRAL:
      gridChanged();
      break;
    case Discretization::ISOTROPIC:
      // the composed stencil reads two cells, a lattice Boltzmann grid has at most one halo layer
      if (dynamic_cast<const LatticeBoltzmannProblem *>(&_tensor_problem))
        mooseError(type(), " reads two cells, which a lattice Boltzmann grid does not provide.");
      gridChanged();
      break;
    case Discretization::SPECTRAL:
      if (_domain.isRealSpaceMode())
        mooseError(type(), " needs an FFT parallel mode.");
      break;
  }
}

template <Discretization discretization>
void
BiharmonicOperatorTempl<discretization>::gridChanged()
{
  switch (discretization)
  {
    case Discretization::ISOTROPIC:
      _laplacian_kernel = StencilKernel(laplacianStencil(gridSpacing()),
                                        StencilKernel::Method::CONVOLUTION,
                                        MooseTensor::floatTensorOptions());
      [[fallthrough]];
    case Discretization::CENTRAL:
      _kernel = StencilKernel(
          stencilAt(), StencilKernel::Method::CONVOLUTION, MooseTensor::floatTensorOptions());
      break;
    case Discretization::SPECTRAL:
      break;
  }
}

template <Discretization discretization>
std::vector<Real>
BiharmonicOperatorTempl<discretization>::gridSpacing() const
{
  const auto & grid_spacing = _domain.getGridSpacing();
  std::vector<Real> dx(_dim);
  for (const auto d : make_range(_dim))
    dx[d] = grid_spacing(d);
  return dx;
}

template <Discretization discretization>
Stencil
BiharmonicOperatorTempl<discretization>::laplacianStencil(
    const std::vector<Real> & grid_spacing) const
{
  switch (discretization)
  {
    case Discretization::CENTRAL:
      return Stencil::centralLaplacianStencil(_dim, 2 * _laplacian_radius + 1, grid_spacing, 1.0);
    case Discretization::ISOTROPIC:
      return IsotropicDiscretization::laplacianStencil(_tensor_problem, _dim, grid_spacing);
    case Discretization::SPECTRAL:
      break;
  }
  mooseError(type(), " has no stencil.");
}

template <Discretization discretization>
void
BiharmonicOperatorTempl<discretization>::setFaceReflections()
{
  // The ghost layers of u from a Dirichlet or Neumann condition give u = c or du/dn = c on the
  // face, but the composed stencil applied to them makes the intermediate Laplacian w's ghost
  // the reflection of w only for face data that is linear along the face (the pair imposed is
  // d2u/dn2 = 0 or d3u/dn3 = 0). Setting w's ghosts to -w0 (Dirichlet) or w0 (Neumann) imposes
  // Laplacian(u) = 0 or dLaplacian(u)/dn = 0 for any face data. With zero face data both give
  // the same operator, so only the boundary-data term changes.
  // Decided on first use rather than in init(), which the Postprocess computes do not get, so
  // that the operator imposes the same face pairs wherever it is used.
  _w_reflection.assign(2 * _dim, 0);
  if (_laplacian_radius != 1 || !_domain.isRealSpaceMode())
    return;
  const auto & periodic = _domain.getPeriodicDirections();
  for (const auto face : make_range(2 * _dim))
  {
    const auto d = face / 2;
    const auto * bc = dynamic_cast<const TensorRobinBC *>(
        _tensor_problem.getBoundaryCondition(_input_name, face));
    if (periodic[d] || !bc || (bc->a() != 0.0 && bc->b() != 0.0))
      continue;
    // the face is a domain face of every rank's problem; the reflection is on its ranks only
    _two_stage = true;
    if (_domain.ownsFace(static_cast<DomainFace>(face)))
      _w_reflection[face] = bc->b() == 0.0 ? -1 : 1;
  }
}

template <Discretization discretization>
void
BiharmonicOperatorTempl<discretization>::realSpaceComputeBuffer()
{
  _tensor_problem.runComputeWithGhosts(*this);
}

template <Discretization discretization>
torch::Tensor
BiharmonicOperatorTempl<discretization>::interiorLaplacian(const torch::Tensor & t) const
{
  switch (discretization)
  {
    case Discretization::CENTRAL:
    {
      // the 3-point Laplacian as shifted views
      const auto & dx = _domain.getGridSpacing();
      const auto interior = [this, &t](unsigned int axis, int64_t shift)
      { return ownedView(t, _dim, 1, axis, shift); };
      const auto center = interior(0, 0);
      auto result = torch::zeros_like(center);
      for (const auto d : make_range(_dim))
        result += (interior(d, 1) - 2.0 * center + interior(d, -1)) / (dx(d) * dx(d));
      return result;
    }
    case Discretization::ISOTROPIC:
      return _laplacian_kernel.apply(t, 1);
    case Discretization::SPECTRAL:
      break;
  }
  mooseError(type(), " has no stencil.");
}

template <Discretization discretization>
void
BiharmonicOperatorTempl<discretization>::computeBuffer()
{
  switch (discretization)
  {
    case Discretization::SPECTRAL:
    {
      const auto & k2 = _domain.getKSquare();
      _u = _domain.ifft(_domain.fft(_u_in) * (_factor * k2 * k2));
      return;
    }

    case Discretization::CENTRAL:
    case Discretization::ISOTROPIC:
    {
      if (_w_reflection.empty())
        setFaceReflections();
      const int64_t halo = _tensor_problem.getMaxGhostLayer();
      if (!_two_stage)
      {
        _kernel.apply(_u_in, halo, ownedView(_u, _dim, halo));
        return;
      }

      // w on the owned cells and one layer around them, from u and its two ghost layers
      const auto & owned = _domain.getLocalGridSize();
      auto u = _u_in;
      for (const auto d : make_range(_dim))
        u = u.narrow(d, halo - 2, owned[d] + 4);
      auto w = interiorLaplacian(u);
      for (const auto face : make_range(2 * _dim))
        if (_w_reflection[face] != 0)
        {
          const auto d = face / 2;
          const bool upper = face % 2 == 1;
          w.narrow(d, upper ? owned[d] + 1 : 0, 1)
              .copy_(_w_reflection[face] * w.narrow(d, upper ? owned[d] : 1, 1));
        }

      auto out = _u;
      for (const auto d : make_range(_dim))
        out = out.narrow(d, halo, owned[d]);
      out.copy_(_factor * interiorLaplacian(w));
      return;
    }
  }
}

template <Discretization discretization>
Stencil
BiharmonicOperatorTempl<discretization>::stencilAt() const
{
  return stencilAt(gridSpacing());
}

template <Discretization discretization>
Stencil
BiharmonicOperatorTempl<discretization>::stencilAt(const std::vector<Real> & grid_spacing) const
{
  const auto laplacian = laplacianStencil(grid_spacing);
  return laplacian.compose(laplacian).scaled(_factor);
}

template <Discretization discretization>
LinearFDOperator::Definiteness
BiharmonicOperatorTempl<discretization>::definiteness() const
{
  // the square of the symmetric periodic Laplacian is positive semidefinite with
  // the constants as its nullspace
  if (discretization == Discretization::SPECTRAL)
    return Definiteness::OTHER;
  return _factor > 0.0 ? Definiteness::POSITIVE_SEMIDEFINITE : Definiteness::OTHER;
}

template <Discretization discretization>
LinearFDOperator::FaceClosure
BiharmonicOperatorTempl<discretization>::faceClosure() const
{
  // the 5-point biharmonic applies its composed stencil to the ghosts of u directly
  return _laplacian_radius == 1 ? FaceClosure::LAPLACIAN_PAIRS : FaceClosure::PERIODIC_ONLY;
}

template class BiharmonicOperatorTempl<Discretization::CENTRAL>;
template class BiharmonicOperatorTempl<Discretization::ISOTROPIC>;
template class BiharmonicOperatorTempl<Discretization::SPECTRAL>;
