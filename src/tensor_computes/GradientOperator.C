/**********************************************************************/
/*                     DO NOT MODIFY THIS HEADER                      */
/*            Marlin, a Fourier spectral solver for MOOSE             */
/*                                                                    */
/*            Copyright 2024 Battelle Energy Alliance, LLC            */
/*                        ALL RIGHTS RESERVED                         */
/**********************************************************************/

#include "GradientOperator.h"
#include "TensorProblem.h"
#include "IsotropicDiscretization.h"

registerMooseObject("MarlinApp", CentralGradient);
registerMooseObject("MarlinApp", IsotropicGradient);
registerMooseObject("MarlinApp", SpectralGradient);

template <Discretization discretization>
InputParameters
GradientOperatorTempl<discretization>::validParams()
{
  InputParameters params = TensorOperator<torch::Tensor>::validParams();
  params.addRequiredParam<TensorInputBufferName>("input", "The input buffer");
  params.addParam<MooseEnum>(
      "component",
      MooseEnum("x=0 y=1 z=2"),
      "Compute only this component of the gradient, into a scalar buffer. By default the output "
      "is a vector buffer with the components along its last axis.");
  params.addParam<MooseEnum>("components",
                             MooseEnum("dim 3", "dim"),
                             "Components of the vector output: one per axis of the domain, or "
                             "always 3 (zeros beyond the domain's dimension).");
  switch (discretization)
  {
    case Discretization::CENTRAL:
      params.addParam<MooseEnum>("stencil_width",
                                 MooseEnum("3=3 5=5", "3"),
                                 "Width of the central stencil (3 => 3-point, 5 => 5-point)");
      params.addClassDescription(
          "Computes the gradient of the input with 3- or 5-point central differences.");
      break;
    case Discretization::ISOTROPIC:
      IsotropicDiscretization::addParams(params);
      params.addParam<std::vector<int>>(
          "solid_values",
          {0},
          "Lattice Boltzmann grid: binary media values where the output is reset to zero.");
      params.addClassDescription(
          "Computes the gradient of the input with the isotropic stencil of the [Lattice].");
      break;
    case Discretization::SPECTRAL:
      params.addParam<bool>(
          "input_is_reciprocal", false, "The input buffer is already in reciprocal space");
      params.addClassDescription("Computes the gradient of the input as i k in Fourier space.");
      break;
  }
  return params;
}

template <Discretization discretization>
GradientOperatorTempl<discretization>::GradientOperatorTempl(const InputParameters & parameters)
  : TensorOperator<torch::Tensor>(parameters),
    _single_component(isParamValid("component")),
    _components(getParam<MooseEnum>("components") == "3" ? 3u : _dim),
    _radius(discretization == Discretization::CENTRAL
                ? (getParam<MooseEnum>("stencil_width") == 5 ? 2u : 1u)
                : (discretization == Discretization::ISOTROPIC
                       ? IsotropicDiscretization::ghostLayers(_tensor_problem)
                       : 0u)),
    _input_name(getParam<TensorInputBufferName>("input")),
    _u_in(getInputBufferByName(_input_name, _radius))
{
  if (_single_component && isParamSetByUser("components"))
    paramError("components", "A single component is a scalar output.");

  if (_single_component)
  {
    const unsigned int axis = getParam<MooseEnum>("component");
    if (axis >= _dim)
      paramError("component", "The ", _dim, "D domain has no ", "xyz"[axis], " component.");
    _axes = {axis};
  }
  else
    for (const auto d : make_range(_dim))
      _axes.push_back(d);

  switch (discretization)
  {
    case Discretization::CENTRAL:
      gridChanged();
      break;
    case Discretization::ISOTROPIC:
      _lattice_padding =
          IsotropicDiscretization::latticePadding(*this, _tensor_problem, _domain, _radius);
      // a lattice Boltzmann vector buffer has one component per axis
      if (_lattice_padding && _components != _dim)
        paramError("components", "A lattice Boltzmann vector buffer has one component per axis.");
      if (!_lattice_padding && isParamSetByUser("solid_values"))
        paramError("solid_values", "Only a lattice Boltzmann grid has solids.");
      gridChanged();
      break;
    case Discretization::SPECTRAL:
      if (_domain.isRealSpaceMode())
        mooseError(type(), " needs an FFT parallel mode.");
      break;
  }
}

template <Discretization discretization>
bool
GradientOperatorTempl<discretization>::supportsJIT() const
{
  return discretization != Discretization::SPECTRAL || !usesParallelFFT();
}

template <Discretization discretization>
void
GradientOperatorTempl<discretization>::gridChanged()
{
  if (discretization == Discretization::SPECTRAL)
    return;

  const auto & grid_spacing = _domain.getGridSpacing();
  std::vector<Real> dx(_dim);
  for (const auto d : make_range(_dim))
    dx[d] = grid_spacing(d);

  std::vector<Stencil> channels;
  for (const auto axis : _axes)
    switch (discretization)
    {
      case Discretization::CENTRAL:
        channels.push_back(Stencil::centralGradientStencil(_dim, axis, 2 * _radius + 1, dx[axis]));
        break;
      case Discretization::ISOTROPIC:
        channels.push_back(
            IsotropicDiscretization::gradientStencil(_tensor_problem, _dim, axis, dx));
        break;
      case Discretization::SPECTRAL:
        break;
    }

  _kernel = StencilKernel(channels,
                          discretization == Discretization::ISOTROPIC
                              ? IsotropicDiscretization::kernelMethod(_dim)
                              : StencilKernel::Method::CONVOLUTION,
                          MooseTensor::floatTensorOptions());
}

template <Discretization discretization>
void
GradientOperatorTempl<discretization>::realSpaceComputeBuffer()
{
  _tensor_problem.runComputeWithGhosts(*this);
}

template <Discretization discretization>
void
GradientOperatorTempl<discretization>::computeBuffer()
{
  switch (discretization)
  {
    case Discretization::SPECTRAL:
    {
      const auto reciprocal = getParam<bool>("input_is_reciprocal") ? _u_in : _domain.fft(_u_in);
      const auto i =
          torch::tensor(c10::complex<double>(0.0, 1.0), MooseTensor::complexFloatTensorOptions());
      std::vector<torch::Tensor> components;
      for (const auto axis : _axes)
        components.push_back(_domain.ifft(reciprocal * _domain.getReciprocalAxis(axis) * i));
      if (_single_component)
      {
        _u = components[0];
        return;
      }
      while (components.size() < _components)
        components.push_back(torch::zeros_like(components[0]));
      _u = torch::stack(components, -1);
      return;
    }

    case Discretization::ISOTROPIC:
      if (_lattice_padding)
      {
        // a lattice Boltzmann grid (no halo in serial): [owned..., (1,) dim] with a unit axis
        // in 2D
        _tensor_problem.exchangeGhostLayers(_input_name, _radius);
        auto owned = ::ownedView(_u, _dim, _radius);
        auto out = _dim == 2 && owned.dim() > 3 ? owned.select(2, 0) : owned;
        if (_single_component && _dim == 2 && out.dim() > 2)
          out = out.select(2, 0);
        _kernel.apply(_lattice_padding->pad(_u_in), LatticeFieldPadding::width, out);
        _tensor_problem.solidMask().fill(owned, getParam<std::vector<int>>("solid_values"));
        return;
      }
      [[fallthrough]];

    case Discretization::CENTRAL:
    {
      // the halo exchange and the boundary conditions filled the ghost layers
      const int64_t halo = _tensor_problem.getMaxGhostLayer();
      auto owned = ::ownedView(_u, _dim, halo);
      if (!_single_component)
      {
        if (_components > _dim)
        {
          owned.narrow(-1, _dim, _components - _dim).zero_();
          owned = owned.narrow(-1, 0, _dim);
        }
        // one channel writes [owned...]: drop the vector axis of a 1D gradient
        if (_axes.size() == 1)
          owned = owned.select(-1, 0);
      }
      _kernel.apply(_u_in, halo, owned);
      return;
    }
  }
}

template class GradientOperatorTempl<Discretization::CENTRAL>;
template class GradientOperatorTempl<Discretization::ISOTROPIC>;
template class GradientOperatorTempl<Discretization::SPECTRAL>;
