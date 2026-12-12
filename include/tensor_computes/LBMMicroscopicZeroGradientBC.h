
/**********************************************************************/
/*                     DO NOT MODIFY THIS HEADER                      */
/*            Marlin, a Fourier spectral solver for MOOSE             */
/*                                                                    */
/*            Copyright 2024 Battelle Energy Alliance, LLC            */
/*                        ALL RIGHTS RESERVED                         */
/**********************************************************************/

#pragma once

#include "PopulationBC.h"

/**
 * LBMBounceBack object
 */
class LBMMicroscopicZeroGradientBC : public PopulationBC
{
public:
  static InputParameters validParams();

  LBMMicroscopicZeroGradientBC(const InputParameters & parameters);

  void computeBuffer() override;
protected:
  void apply(DomainFace face) override;
};
