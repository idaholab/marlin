/**********************************************************************/
/*                     DO NOT MODIFY THIS HEADER                      */
/*            Marlin, a Fourier spectral solver for MOOSE             */
/*                                                                    */
/*            Copyright 2024 Battelle Energy Alliance, LLC            */
/*                        ALL RIGHTS RESERVED                         */
/**********************************************************************/

#include "LaplacianOperator.h"
#include "TensorProblem.h"
#include "IsotropicDiscretization.h"

registerMooseObject("MarlinApp", CentralLaplacian);
registerMooseObject("MarlinApp", IsotropicLaplacian);
registerMooseObject("MarlinApp", SpectralLaplacian);

template <Discretization discretization>
InputParameters
LaplacianOperatorTempl<discretization>::validParams()
{
  InputParameters params = TensorOperator<torch::Tensor>::validParams();
  params.addRequiredParam<TensorInputBufferName>("input", "The input buffer");
  params.addParam<Real>("factor", 1, "Pre-factor of the Laplacian");
  switch (discretization)
  {
    case Discretization::CENTRAL:
      params.addParam<MooseEnum>("stencil_width",
                                 MooseEnum("3=3 5=5", "3"),
                                 "Width of the central stencil (3 => 3-point, 5 => 5-point)");
      params.addClassDescription(
          "Computes factor * Laplacian(input) with 3- or 5-point central differences.");
      break;
    case Discretization::ISOTROPIC:
      IsotropicDiscretization::addParams(params);
      params.addClassDescription(
          "Computes factor * Laplacian(input) with the isotropic stencil of the [Lattice].");
      break;
    case Discretization::SPECTRAL:
      params.addClassDescription("Computes factor * Laplacian(input) as -k^2 in Fourier space.");
      break;
  }
  return params;
}

template <Discretization discretization>
LaplacianOperatorTempl<discretization>::LaplacianOperatorTempl(const InputParameters & parameters)
  : TensorOperator<torch::Tensor>(parameters),
    _radius(discretization == Discretization::CENTRAL
                ? (getParam<MooseEnum>("stencil_width") == 5 ? 2u : 1u)
                : (discretization == Discretization::ISOTROPIC
                       ? IsotropicDiscretization::ghostLayers(_tensor_problem)
                       : 0u)),
    _input_name(getParam<TensorInputBufferName>("input")),
    _u_in(getInputBufferByName(_input_name, _radius)),
    _factor(getParam<Real>("factor"))
{
  switch (discretization)
  {
    case Discretization::CENTRAL:
      gridChanged();
      break;
    case Discretization::ISOTROPIC:
      _lattice_padding =
          IsotropicDiscretization::latticePadding(*this, _tensor_problem, _domain, _radius);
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
LaplacianOperatorTempl<discretization>::gridChanged()
{
  switch (discretization)
  {
    case Discretization::CENTRAL:
      _kernel = StencilKernel(
          stencilAt(), StencilKernel::Method::CONVOLUTION, MooseTensor::floatTensorOptions());
      break;
    case Discretization::ISOTROPIC:
      _kernel = StencilKernel(stencilAt(),
                              IsotropicDiscretization::kernelMethod(_dim),
                              MooseTensor::floatTensorOptions());
      break;
    case Discretization::SPECTRAL:
      break;
  }
}

template <Discretization discretization>
void
LaplacianOperatorTempl<discretization>::realSpaceComputeBuffer()
{
  _tensor_problem.runComputeWithGhosts(*this);
}

template <Discretization discretization>
void
LaplacianOperatorTempl<discretization>::computeBuffer()
{
  switch (discretization)
  {
    case Discretization::SPECTRAL:
      _u = _domain.ifft(_domain.fft(_u_in) * (-_factor * _domain.getKSquare()));
      return;

    case Discretization::ISOTROPIC:
      if (_lattice_padding)
      {
        // a lattice Boltzmann grid (no halo in serial): pad here, write the owned cells
        _tensor_problem.exchangeGhostLayers(_input_name, _radius);
        auto owned = ::ownedView(_u, _dim, _radius);
        if (_dim == 2 && owned.dim() > 2)
          owned = owned.select(2, 0);
        _kernel.apply(_lattice_padding->pad(_u_in), LatticeFieldPadding::width, owned);
        return;
      }
      [[fallthrough]];

    case Discretization::CENTRAL:
    {
      // the halo exchange and the boundary conditions filled the ghost layers
      const int64_t halo = _tensor_problem.getMaxGhostLayer();
      _kernel.apply(_u_in, halo, ::ownedView(_u, _dim, halo));
      return;
    }
  }
}

template <Discretization discretization>
Stencil
LaplacianOperatorTempl<discretization>::stencilAt() const
{
  const auto & grid_spacing = _domain.getGridSpacing();
  std::vector<Real> dx(_dim);
  for (const auto axis : make_range(_dim))
    dx[axis] = grid_spacing(axis);
  return stencilAt(dx);
}

template <Discretization discretization>
Stencil
LaplacianOperatorTempl<discretization>::stencilAt(const std::vector<Real> & grid_spacing) const
{
  switch (discretization)
  {
    case Discretization::CENTRAL:
      return Stencil::centralLaplacianStencil(_dim, 2 * _radius + 1, grid_spacing, _factor);
    case Discretization::ISOTROPIC:
      return IsotropicDiscretization::laplacianStencil(_tensor_problem, _dim, grid_spacing)
          .scaled(_factor);
    case Discretization::SPECTRAL:
      break;
  }
  mooseError(type(), " has no stencil.");
}

template <Discretization discretization>
LinearFDOperator::Definiteness
LaplacianOperatorTempl<discretization>::definiteness() const
{
  // the discrete periodic Laplacian (central or isotropic) is symmetric negative semidefinite
  // with the constants as its nullspace: factor < 0 flips it to positive semidefinite
  if (discretization == Discretization::SPECTRAL)
    return Definiteness::OTHER;
  return _factor < 0.0 ? Definiteness::POSITIVE_SEMIDEFINITE : Definiteness::OTHER;
}

template class LaplacianOperatorTempl<Discretization::CENTRAL>;
template class LaplacianOperatorTempl<Discretization::ISOTROPIC>;
template class LaplacianOperatorTempl<Discretization::SPECTRAL>;
