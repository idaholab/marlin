# Solve System

Tensor operators under this system are executed by the [TensorSolver](syntax/TensorSolver/index.md) during the solver iterations.
Dependency resolution is applied to automatically sort the execution order of dependent operators.

The solver runs its `root_compute`, usually a [ComputeGroup.md] of these computes, in each of
its substeps or iterations ([ImplicitFDSolver.md] applies the operators of its fields itself).
Without a `root_compute` the solver generates a group of all of them. In a [SolverSequence.md] every child solver runs only its own root compute, and a compute
in none of them does not run. Without a `[TensorSolver]` block every compute runs once per time
step.

## Example Input File Syntax

The `cahn_hilliard` group (the `root_compute` of the solver) computes the chemical potential and
the Fourier transforms the semi-implicit [AdamsBashforthMoulton.md] solver integrates:

!listing examples/cahn_hilliard/cahnhilliard.i block=TensorComputes/Solve

!syntax list /TensorComputes/Solve objects=True actions=False subsystems=False

!syntax list /TensorComputes/Solve objects=False actions=False subsystems=True

!syntax list /TensorComputes/Solve objects=False actions=True subsystems=False
