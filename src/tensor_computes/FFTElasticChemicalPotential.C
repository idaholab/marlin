/**********************************************************************/
/*                     DO NOT MODIFY THIS HEADER                      */
/*            Marlin, a Fourier spectral solver for MOOSE             */
/*                                                                    */
/*            Copyright 2024 Battelle Energy Alliance, LLC            */
/*                        ALL RIGHTS RESERVED                         */
/**********************************************************************/

#include "FFTElasticChemicalPotential.h"
#include "MarlinUtils.h"
#include "DomainAction.h"

registerMooseObject("MarlinApp", FFTElasticChemicalPotential);

InputParameters
FFTElasticChemicalPotential::validParams()
{
  InputParameters params = TensorOperator<>::validParams();
  params.addClassDescription("FFT based elastic strain energy chemical potential solve.");
  params.addParam<std::vector<TensorInputBufferName>>("displacements", "Displacements");
  params.addParam<TensorInputBufferName>("cbar", "FFT of concentration buffer");
  params.addRequiredParam<Real>("mu", "Lame mu");
  params.addRequiredParam<Real>("lambda", "Lame lambda");
  params.addRequiredParam<Real>("e0", "volumetric eigenstrain");
  return params;
}

FFTElasticChemicalPotential::FFTElasticChemicalPotential(const InputParameters & parameters)
  : TensorOperator<>(parameters),
    _mu(getParam<Real>("mu")),
    _lambda(getParam<Real>("lambda")),
    _e0(getParam<Real>("e0")),
    _cbar(getInputBuffer("cbar"))

{
  for (const auto & name : getParam<std::vector<TensorOutputBufferName>>("displacements"))
    _displacements.push_back(&getInputBufferByName(name));

  if (_domain.getDim() != 3)
    mooseError("FFTElasticChemicalPotential is only implemented for 3D problems.");
  if (_displacements.size() != 3)
    paramError("displacements", "Need one displacement variable per mesh dimension");
}

void
FFTElasticChemicalPotential::computeBuffer()
{
  // wave vector (the reciprocal axes are angular wave numbers)
  const auto kx = _imaginary * _i;
  const auto ky = _imaginary * _j;
  const auto kz = _imaginary * _k;

  // FFT displacements
  auto ux = _domain.fft(*_displacements[0]);
  auto uy = _domain.fft(*_displacements[1]);
  auto uz = _domain.fft(*_displacements[2]);

  // d f_el / d c = -e0 tr(sigma) for the elastic energy density
  // f_el = 1/2 (eps - e0 c I) : C : (eps - e0 c I)
  _u = _e0 * (_e0 * (9.0 * _lambda + 6.0 * _mu) * _cbar -
              (3.0 * _lambda + 2.0 * _mu) * (kx * ux + ky * uy + kz * uz));
}
