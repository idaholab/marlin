/**********************************************************************/
/*                     DO NOT MODIFY THIS HEADER                      */
/*            Marlin, a Fourier spectral solver for MOOSE             */
/*                                                                    */
/*            Copyright 2024 Battelle Energy Alliance, LLC            */
/*                        ALL RIGHTS RESERVED                         */
/**********************************************************************/

#include "AddLatticeAction.h"
#include "LatticeBoltzmannProblem.h"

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
  auto lb_problem = std::dynamic_pointer_cast<LatticeBoltzmannProblem>(_problem);
  if (!lb_problem)
    mooseError(
        "LBM lattices are only supported if the problem class is set to `LatticeBoltzmannProblem`");

  if (_current_task == "add_lattice")
    lb_problem->addLattice(_type, _name, _moose_object_pars);
}
