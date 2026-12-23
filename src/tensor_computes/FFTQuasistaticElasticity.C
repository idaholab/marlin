
/**********************************************************************/
/*                     DO NOT MODIFY THIS HEADER                      */
/*            Marlin, a Fourier spectral solver for MOOSE             */
/*                                                                    */
/*            Copyright 2024 Battelle Energy Alliance, LLC            */
/*                        ALL RIGHTS RESERVED                         */
/**********************************************************************/

#include "FFTQuasistaticElasticity.h"
#include "DomainAction.h"

registerMooseObject("MarlinApp", FFTQuasistaticElasticity);

InputParameters
FFTQuasistaticElasticity::validParams()
{
  InputParameters params = TensorOperatorBase::validParams();
  params.addClassDescription("FFT based monolithic homogeneous quasistatic elasticity solve.");
  params.addParam<std::vector<TensorOutputBufferName>>("displacements", "Displacements");
  params.addParam<TensorInputBufferName>("cbar", "FFT of concentration buffer");
  params.addRequiredParam<Real>("mu", "Lame mu");
  params.addRequiredParam<Real>("lambda", "Lame lambda");
  params.addRequiredParam<Real>("e0", "volumetric eigenstrain");
  return params;
}

FFTQuasistaticElasticity::FFTQuasistaticElasticity(const InputParameters & parameters)
  : TensorOperatorBase(parameters),
    _mu(getParam<Real>("mu")),
    _lambda(getParam<Real>("lambda")),
    _e0(getParam<Real>("e0")),
    _cbar(getInputBuffer("cbar"))
{
  for (const auto & name : getParam<std::vector<TensorOutputBufferName>>("displacements"))
    _displacements.push_back(&getOutputBufferByName(name));

  if (_domain.getDim() != 3)
    mooseError("FFTQuasistaticElasticity is only implemented for 3D problems.");
  if (_displacements.size() != 3)
    paramError("displacements", "Need one displacement variable per mesh dimension");
}

void
FFTQuasistaticElasticity::computeBuffer()
{
  // Navier equation with the eigenstrain e0 * c * I,
  //   mu lap(u) + (lambda + mu) grad(div u) = (3 lambda + 2 mu) e0 grad(c),
  // solved mode by mode in reciprocal space (the reciprocal axes are angular wave numbers)
  const auto ul = 2.0 * _mu + _lambda;
  const auto kx = _imaginary * _i;
  const auto ky = _imaginary * _j;
  const auto kz = _imaginary * _k;

  // the mean displacement is undetermined: replace the singular k=0 system by the identity
  const auto zero = _domain.getKSquare() == 0;

  // system matrix
  const auto Axx = torch::where(zero, 1.0, ul * kx * kx + _mu * ky * ky + _mu * kz * kz);
  const auto s = Axx.sizes();
  const auto Axy = ((_lambda + _mu) * kx * ky).expand(s);
  const auto Axz = ((_lambda + _mu) * kx * kz).expand(s);
  const auto Ayy = torch::where(zero, 1.0, ul * ky * ky + _mu * kx * kx + _mu * kz * kz);
  const auto Ayz = ((_lambda + _mu) * ky * kz).expand(s);
  const auto Azz = torch::where(zero, 1.0, ul * kz * kz + _mu * kx * kx + _mu * ky * ky);

  // RHS (eigenstrain)
  using torch::stack;
  const auto e = (3.0 * _lambda + 2.0 * _mu) * _e0 * _cbar;
  const auto b = stack({(kx * e).expand(s), (ky * e).expand(s), (kz * e).expand(s)}, -1);

  const auto A = stack(
      {stack({Axx, Axy, Axz}, -1), stack({Axy, Ayy, Ayz}, -1), stack({Axz, Ayz, Azz}, -1)}, -1);

  // solve
  const auto x = at::linalg_solve(A, b, true);

  // inverse transform the solution
  for (const auto i : make_range(3))
    *_displacements[i] = _domain.ifft(x.select(-1, i));
}
