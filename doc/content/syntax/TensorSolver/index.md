# TensorSolver System

Tensor solvers perform time integration of the [Solve](syntax/TensorComputes/Solve/index.md) operators in the simulation.
A [SolverSequence.md] couples several solvers on one grid, declared under
[`[TensorSolver/Solvers]`](syntax/TensorSolver/Solvers/index.md).

A problem has at most one `[TensorSolver]`. In every time step it runs its
[!param](/TensorSolver/AdamsBashforthMoulton/root_compute) over
[!param](/TensorSolver/AdamsBashforthMoulton/substeps) substeps of the time step (a single step
for [ImplicitFDSolver.md]) and advances the buffers it solves for; a [SolverSequence.md] runs its
child solvers instead. The solvers are

- the Fourier spectral (FFT) integrators [AdamsBashforthMoulton.md],
  [AdamsBashforthMoultonCoupled.md], [ETDRK4Solver.md] and [ForwardEulerSolver.md], and the
  implicit [SecantSolver.md] and [BroydenSolver.md];
- the explicit real-space [RealSpaceForwardEuler.md];
- the implicit finite-difference [ImplicitFDSolver.md], a Krylov solve of the finite-difference
  operators of its fields;
- the lattice Boltzmann [LBMSolver.md], which streams the distributions and applies the
  population boundary conditions in every substep;
- [SolverSequence.md], which runs several of these in every time step.

## Example Input File Syntax

A semi-implicit Cahn-Hilliard solve in reciprocal space, with 1000 substeps per time step:

!listing examples/cahn_hilliard/cahnhilliard.i block=TensorSolver

!syntax list /TensorSolver objects=True actions=False subsystems=False

!syntax list /TensorSolver objects=False actions=False subsystems=True

!syntax list /TensorSolver objects=False actions=True subsystems=False
