/**********************************************************************/
/*                     DO NOT MODIFY THIS HEADER                      */
/*            Marlin, a Fourier spectral solver for MOOSE             */
/*                                                                    */
/*            Copyright 2024 Battelle Energy Alliance, LLC            */
/*                        ALL RIGHTS RESERVED                         */
/**********************************************************************/

#pragma once

/**
 * The discretization of a differential operator, the template parameter of the operator
 * families (CentralLaplacian, IsotropicGradient, SpectralBiharmonic, ...):
 * - CENTRAL: central-difference stencils
 * - ISOTROPIC: the isotropic stencils of the problem's [Lattice]
 * - SPECTRAL: the symbol in Fourier space (FFT parallel modes)
 */
enum class Discretization
{
  CENTRAL,
  ISOTROPIC,
  SPECTRAL
};
