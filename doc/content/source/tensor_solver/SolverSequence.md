# SolverSequence

!syntax description /TensorSolver/SolverSequence

## Overview

A `SolverSequence` couples several solvers on one grid, for example a lattice Boltzmann flow
with a finite-difference temperature. The child solvers are declared under
`[TensorSolver/Solvers]`, each with its own
[!param](/TensorSolver/LBMSolver/root_compute) and
[!param](/TensorSolver/LBMSolver/substeps). Every time step runs them in the order of
[!param](/TensorSolver/SolverSequence/solvers), each one over the whole step from its start
(Lie operator splitting, first order in time).

The children couple through the buffers they share. A solver reads what the solvers before it
wrote in the same step, and what the solvers after it wrote in the previous step. In the
example below, the flow could read the scalar for a buoyancy force, and the scalar could read
the flow's `velocity` for an advection term.

## Owned buffers

Every buffer is written by one solver of the sequence only, and that solver moves its history
(its old states). A solver owns:

- the buffers its root compute writes;
- its own outputs;
- the buffers whose history it reads;
- for [LBMSolver.md], what its population boundary conditions write, and the history they read;
- for [ImplicitFDSolver.md], the outputs of its field operators.

A buffer owned by two solvers is an error. So every child needs a root compute of its own
computes (there is no automatic root compute in a sequence). A compute that is in no root
compute does not run.

## Lattice and physical units

A lattice Boltzmann solver runs in lattice units: its computes never read the grid spacing or
the time step. In a sequence the grid maps them to physical units. The lattice spacing is the
grid spacing $\Delta x$, the same along every axis, and a lattice time unit is the time step over
the solver's `substeps`, $\Delta t_{\mathrm{lattice}} = \Delta t / \mathrm{substeps}$. A lattice
quantity converts with these two scales, which the input applies where another solver reads it:

| Quantity | Physical value |
| :- | :- |
| velocity | $u_{\mathrm{lattice}}\,\Delta x / \Delta t_{\mathrm{lattice}}$ |
| kinematic viscosity | $c_s^2(\tau - \tfrac12)\,\Delta x^2 / \Delta t_{\mathrm{lattice}}$ |
| acceleration (body force per mass) | $a_{\mathrm{lattice}}\,\Delta x / \Delta t_{\mathrm{lattice}}^2$ |

For example, the [!param](/TensorComputes/Solve/UpwindAdvection/factor) of an
[AdvectionOperator.md] of the flow's velocity is $\Delta x / \Delta t_{\mathrm{lattice}}$, and
the buoyancy of a temperature in physical units is the physical acceleration times
$\Delta t_{\mathrm{lattice}}^2 / \Delta x$. The other solvers of the sequence work in physical
units throughout. In lattice units ($\Delta x = 1$ and $\Delta t$ the substeps) every scale is 1.

The relaxation times fix the viscosity for one lattice time unit, so the time step of a
sequence with a lattice Boltzmann solver must not change during the run (a changed time step is
an error), and an explicit term of another solver is limited by the flow's lattice velocity,
e.g. the Courant number $u_{\mathrm{lattice}}\,\mathrm{substeps} \le 1$ of an advection.

## Failed time steps

The sequence reports the largest iteration count of its children and the convergence of all
of them, so the `TensorSolveIterationAdaptiveDT` time stepper adapts the time step to the
sequence. When a solver fails a step (a linear solve that does not converge,
or a diverged steady state check), the sequence stops and the time stepper retries the step
with a smaller time step. Every solver restarts from its own previous state. The solvers before
the failed one cannot be rewound, so only the first solver of the sequence may fail; a failure
of a later one is an error.

## Example Input File Syntax

A lattice Boltzmann channel flow with an implicit finite-difference passive scalar:

!listing test/tests/coupling/sequence_scalar.i block=TensorSolver

Rayleigh-Benard convection: a lattice Boltzmann flow driven by the buoyancy of a
finite-difference temperature, which the flow advects:

!listing test/tests/coupling/rayleigh_benard.i block=TensorSolver

Conjugate heat transfer between two counter-flowing streams split by a conducting wall, in
`examples/coupled_fd_lbm/conjugate_heat/counterflow.i`: the flow enters and leaves each channel
through its own cells of the domain faces, and the temperature conducts through the wall and is
advected in the fluid.

Turbulent Rayleigh-Benard convection at $Ra = 10^{14}$ and $Pr = 1$ on an $11520 \times 6480$ grid,
in `examples/coupled_fd_lbm/rayleigh_benard/rayleigh_benard_1e14.i`: a Smagorinsky-MRT lattice
Boltzmann flow at a relaxation time of 0.50019, and the temperature advected with second-order
van Leer limited face values ([!param](/TensorComputes/Solve/UpwindAdvection/limiter)), starting
from thin thermal boundary layers on a well-mixed bulk.

!syntax parameters /TensorSolver/SolverSequence

!syntax inputs /TensorSolver/SolverSequence

!syntax children /TensorSolver/SolverSequence
