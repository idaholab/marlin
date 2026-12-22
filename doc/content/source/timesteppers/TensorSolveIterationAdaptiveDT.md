# TensorSolveIterationAdaptiveDT

!syntax description /Executioner/TimeStepper/TensorSolveIterationAdaptiveDT

## Overview

Adapts the time step to the iteration count (in the last substep) of an iterative tensor solver:
[ImplicitFDSolver.md],
[SecantSolver.md], [BroydenSolver.md], or a [SolverSequence.md], which reports the largest
iteration count of its children and fails when one of them does. With any other solver the time
stepper is an error.

The first time step is [!param](/Executioner/TimeStepper/TensorSolveIterationAdaptiveDT/dt). After
an accepted step, the next one is the last time step

- times [!param](/Executioner/TimeStepper/TensorSolveIterationAdaptiveDT/growth_factor) if the
  solve took fewer than
  [!param](/Executioner/TimeStepper/TensorSolveIterationAdaptiveDT/min_iterations) iterations,
- times [!param](/Executioner/TimeStepper/TensorSolveIterationAdaptiveDT/cutback_factor) if it took
  more than [!param](/Executioner/TimeStepper/TensorSolveIterationAdaptiveDT/max_iterations),
- unchanged otherwise.

Both iteration bounds have to be set. When the solver does not converge, the step is retried with
the time step times `cutback_factor_at_failure`, and the step after a retry does not grow. A
failure at `dtmin` is an error. The time step is limited by `dtmin` and `dtmax`, and, from the
second step on, by the smallest value of the
[!param](/Executioner/TimeStepper/TensorSolveIterationAdaptiveDT/timestep_limiting_postprocessor).

## Example Input File Syntax

!listing test/tests/tensor_compute/rotating_grain_secant.i block=Executioner

Only the cut on failure, with iteration bounds that never trigger:

!listing test/tests/implicit_fd/cutback.i block=Executioner

!syntax parameters /Executioner/TimeStepper/TensorSolveIterationAdaptiveDT

!syntax inputs /Executioner/TimeStepper/TensorSolveIterationAdaptiveDT

!syntax children /Executioner/TimeStepper/TensorSolveIterationAdaptiveDT
