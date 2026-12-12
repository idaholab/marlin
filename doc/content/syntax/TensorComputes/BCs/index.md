# BCs System

This system holds every boundary condition. Each one names the buffer it acts on with
`buffer` and its face with `boundary`. There are two kinds:

- the ghost-cell boundary conditions (`TensorRobinBC`, `TensorDirichletBC`,
  `TensorNeumannBC`, derived from `GhostBC`) fill the ghost cells of a buffer on a face of a
  non-periodic axis, for the finite-difference computes and solvers;
- the population boundary conditions (`LBMBounceBack`, `LBMDirichletBC`, ..., derived from
  `PopulationBC`) rewrite the lattice Boltzmann distributions of a buffer on a face, on the
  solid walls of the binary media (`boundary = wall`), or on a region of it
  (`boundary = region`), after streaming. They run in the order of the input file.

Both kinds share the `boundary` parameter (`TensorBC`); a ghost-cell boundary condition takes a
face only.

## Ghost-cell boundary conditions

Each object fills the ghost cells of one buffer on one face (`left`, `right`, `bottom`,
`top`, `back`, `front`) of a non-periodic axis, before any compute that reads the ghost
cells runs. All of them impose the cell-centered Robin condition

!equation
a u + b \frac{\partial u}{\partial n} = c

on the face, with $n$ the outward normal, $u$ approximated by the average of the
boundary-adjacent cell and its ghost, and $\partial u / \partial n$ by their difference
over the grid spacing. `TensorDirichletBC` ($a = 1$, $b = 0$) and `TensorNeumannBC`
($a = 0$, $b = 1$) are presets of `TensorRobinBC`. Every non-periodic face of a buffer
that is read with ghost cells needs a boundary condition.

The coefficients $a$ and $b$ are constants. The value $c$ (`value` and `flux` in the
presets) is a constant, or varies along the face, given by at most one of

- a function (`c_function`, `value_function`, `flux_function`), evaluated at the face
  position and the cell centers along the face, at the time of the solve: the current
  time for explicit solvers, the new time for [ImplicitFDSolver.md], or
- a buffer (`c_buffer`, `value_buffer`, `flux_buffer`), whose first owned cell layer next
  to the face holds $c$. The compute that writes it must evaluate $c$ at the face
  position, not at the cell centers. Its values are those the compute last wrote: for
  [ImplicitFDSolver.md], whose explicit computes run at the start of the time step, they lag
  the new time by one time step, unless its `nonlinear_solve` is on: its explicit computes then
  run at every iterate and at the new time, and the values are those at the iterate. A buffer that no compute or initial condition writes is
  an error. The compute runs before any compute that reads the buffer with ghost cells.

A stencil reaching $L$ cells across the face (e.g. two for the 5-point Laplacian) needs $L$ ghost
layers. Ghost layer $l = 0, \dots, L-1$ is filled from the same condition applied to it and its
mirror, owned cell $l$ from the face, which are $(2l + 1) \Delta x$ apart: the even mirror for a
zero-flux face and the odd mirror about $c$ for a Dirichlet face. Every rank next to the face must
own at least $L$ cells normal to it, and $a/2 + b/((2l + 1) \Delta x)$ must be nonzero for each
layer; both are checked at setup.

## Example Input File Syntax

A Dirichlet condition on the left face and a Neumann condition on the right face of a
domain that is periodic in $y$:

!listing test/tests/real_space/neumann_linear.i block=Domain TensorComputes/BCs

Values that vary along the face, from functions and from buffers:

!listing test/tests/real_space/bc_varying_laplacian.i block=TensorComputes/BCs

!syntax list /TensorComputes/BCs objects=True actions=False subsystems=False

!syntax list /TensorComputes/BCs objects=False actions=False subsystems=True

!syntax list /TensorComputes/BCs objects=False actions=True subsystems=False
