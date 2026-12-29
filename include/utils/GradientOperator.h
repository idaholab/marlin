/**********************************************************************/
/*                     DO NOT MODIFY THIS HEADER                      */
/*            Marlin, a Fourier spectral solver for MOOSE             */
/*                                                                    */
/*            Copyright 2024 Battelle Energy Alliance, LLC            */
/*                        ALL RIGHTS RESERVED                         */
/**********************************************************************/

#pragma once

#include "MooseEnum.h"
#include <torch/torch.h>

class DomainAction;

/**
 * Discrete gradient operators for cell centered fields on the regular grid, expressed through
 * real wave vector fields q. All projection and Green operators built from q are homogeneous of
 * degree zero in q, so the complex phase common to all components, i exp(i k.h/2), is dropped. The
 * real per component prefactors (2/h_j for the rotated scheme) are kept: they differ between the
 * components, and q/q^2, which integrates a gradient, is not scale invariant.
 */
namespace GradientOperator
{
/// FOURIER (spectral derivative) or ROTATED (Willot's rotated finite difference stencil)
MooseEnum options();

/**
 * Real wave vector field with shape [reciprocal grid..., dim]. Modes that are excluded from the
 * fluctuation space are zero: the mean, and for FOURIER the Nyquist modes of even grids, for
 * which the spectral derivative of a real field is not real.
 */
torch::Tensor waveVector(const DomainAction & domain, const MooseEnum & type);

/// phase factor exp(-i sum_d k_d h_d / 2) that shifts a cell centered spectrum to the cell corners
torch::Tensor centerToNodePhase(const DomainAction & domain);
}
