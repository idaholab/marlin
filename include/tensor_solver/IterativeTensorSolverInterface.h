/**********************************************************************/
/*                     DO NOT MODIFY THIS HEADER                      */
/*            Marlin, a Fourier spectral solver for MOOSE             */
/*                                                                    */
/*            Copyright 2024 Battelle Energy Alliance, LLC            */
/*                        ALL RIGHTS RESERVED                         */
/**********************************************************************/

#pragma once

/**
 * Interface for tensor solvers with internal iterations
 */
class IterativeTensorSolverInterface
{
public:
  IterativeTensorSolverInterface();

  const unsigned int & getIterations() const { return _iterations; }
  const bool & isConverged() const { return _is_converged; }

protected:
  unsigned int _iterations;
  bool _is_converged;
};
