/**********************************************************************/
/*                     DO NOT MODIFY THIS HEADER                      */
/*            Marlin, a Fourier spectral solver for MOOSE             */
/*                                                                    */
/*            Copyright 2024 Battelle Energy Alliance, LLC            */
/*                        ALL RIGHTS RESERVED                         */
/**********************************************************************/

#pragma once

#include "MooseObjectAction.h"

class TensorProblem;

/**
 * Adds a boundary condition from a [TensorComputes/BCs] block: a ghost-cell
 * GhostBC or a lattice Boltzmann PopulationBC.
 */
class AddTensorBCAction : public MooseObjectAction
{
public:
  static InputParameters validParams();

  AddTensorBCAction(const InputParameters & parameters);

  virtual void act() override;
};
