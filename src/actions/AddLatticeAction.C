/**********************************************************************/
/*                     DO NOT MODIFY THIS HEADER                      */
/*            Marlin, a Fourier spectral solver for MOOSE             */
/*                                                                    */
/*            Copyright 2024 Battelle Energy Alliance, LLC            */
/*                        ALL RIGHTS RESERVED                         */
/**********************************************************************/

#include "AddLatticeAction.h"
#include "TensorProblem.h"

registerMooseAction("MarlinApp", AddLatticeAction, "add_lattice");

InputParameters
AddLatticeAction::validParams()
{
  InputParameters params = MooseObjectAction::validParams();
  params.addClassDescription("Add the LBM lattice (velocity set) to the simulation.");
  return params;
}

AddLatticeAction::AddLatticeAction(const InputParameters & parameters)
  : MooseObjectAction(parameters)
{
}

void
AddLatticeAction::act()
{
  auto tensor_problem = std::dynamic_pointer_cast<TensorProblem>(_problem);
  if (!tensor_problem)
    mooseError("A [Lattice] requires a TensorProblem.");

  if (_current_task == "add_lattice")
    tensor_problem->addLattice(_type, _name, _moose_object_pars);
}
