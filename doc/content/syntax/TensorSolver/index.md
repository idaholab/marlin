# TensorSolver System

Tensor solvers perform time integration of the [Solve](Solve/index.md) operators in the simulation.
A [SolverSequence.md] couples several solvers on one grid, declared under
[`[TensorSolver/Solvers]`](Solvers/index.md).

## Example Input File Syntax

!! Describe and include an example of how to use the TensorSolver system.

!syntax list /TensorSolver objects=True actions=False subsystems=False

!syntax list /TensorSolver objects=False actions=False subsystems=True

!syntax list /TensorSolver objects=False actions=True subsystems=False
