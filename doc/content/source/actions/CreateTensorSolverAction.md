# CreateTensorSolverAction

!syntax description /TensorSolver/CreateTensorSolverAction

## Overview

The `CreateTensorSolverAction` builds the solver of the `[TensorSolver]` block and makes it the
solver of the [TensorProblem.md]. A problem has one solver.

A solver without a [!param](/TensorSolver/ForwardEulerSolver/root_compute) gets one: the action
creates a [ComputeGroup.md] named `automatic_root_compute` that holds every compute declared under
`[TensorComputes/Solve]`.

The same action builds the child solvers of a [SolverSequence.md], one for each block under
`[TensorSolver/Solvers]`, and adds them to the sequence. These blocks need
`[TensorSolver]` to be a `SolverSequence`, and each child needs its own `root_compute`; none is
generated for a child.

## Example Input File Syntax

A single solver with an explicit root compute:

!listing test/tests/cahnhilliard/cahnhilliard_explicit.i block=TensorSolver

A sequence of two child solvers:

!listing test/tests/coupling/sequence_scalar.i block=TensorSolver

!syntax parameters /TensorSolver/CreateTensorSolverAction
