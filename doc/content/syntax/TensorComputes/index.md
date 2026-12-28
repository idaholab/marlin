# TensorComputes System

`TensorComputes` is the parent system of the following subsystems

* [Initialize](syntax/TensorComputes/Initialize/index.md)
* [Solve](syntax/TensorComputes/Solve/index.md)
* [Postprocess](syntax/TensorComputes/Postprocess/index.md)
* [BCs](syntax/TensorComputes/BCs/index.md)

Each one of the first three holds a set of dependency resolved Tensor operators that are executed at
different stages of the simulation: once at the start (`Initialize`), by the solver in every
time step (`Solve`), and before the outputs at the start and at the end of every time step
(`Postprocess`). `BCs` holds the boundary conditions.

Under `Initialize`, `Solve` and `Postprocess` the blocks can be nested (up to five levels
deep). A block without a `type` is a [ComputeGroup.md] of the blocks nested in it, which can be
named as a single compute, e.g. as the `root_compute` of a solver.

## Example Input File Syntax

A Cahn-Hilliard solve: the initial conditions and constant factors, and a `cahn_hilliard` group
of the computes the solver runs:

!listing examples/cahn_hilliard/cahnhilliard.i block=TensorComputes

!syntax list /TensorComputes objects=True actions=False subsystems=False

!syntax list /TensorComputes objects=False actions=False subsystems=True

!syntax list /TensorComputes objects=False actions=True subsystems=False
