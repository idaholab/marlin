# LBMSolver

!syntax description /TensorSolver/LBMSolver

This tensor solver advances lattice Boltzmann distributions in time. Every substep streams them
along the directions of the lattice, applies the population boundary conditions and runs the
root compute (the macroscopic moments, the equilibrium and the collision). The old state buffers
must be post collision distributions. Multiple input and output buffers can be provided.

## Overview

Streams distribution functions along stencil directions to advance in time. Provide the active
distribution buffer via [!param](/TensorSolver/LBMSolver/buffer) and the post\-collision history via
[!param](/TensorSolver/LBMSolver/f_old).

## Substeps

Each time step runs [!param](/TensorSolver/LBMSolver/substeps) lattice Boltzmann substeps. A
substep moves the state of the buffers the solver owns (the post-collision distributions become
the history [!param](/TensorSolver/LBMSolver/f_old) reads; see [SolverSequence.md] for which
buffers a solver owns), exchanges the halo of that history (wrapped on the
periodic axes, from the neighboring ranks in parallel), streams it from the halo, applies the
population boundary conditions of the
`[TensorComputes/BCs]` block, and then runs [!param](/TensorSolver/LBMSolver/root_compute), by
default every compute of the `[TensorComputes/Solve]` block (the macroscopic moments, the
equilibrium and the collision).

## Convergence over the substeps

With [!param](/TensorSolver/LBMSolver/steady_state_buffer) set (e.g. the speed), every
[!param](/TensorSolver/LBMSolver/check_interval) substeps the solver logs the relative change of
that buffer's L1 norm since the previous check, $\sum |u - u_\text{prev}| / \sum |u|$ over all
ranks. The substeps of the time step stop once the change is below
[!param](/TensorSolver/LBMSolver/steady_state_tolerance), and the time step fails if the change
is NaN, which happens when the solve diverges. The first check of a run reports a change of 1.

## Example Input File Syntax

!listing test/tests/lbm/channel2D.i block=TensorSolver

!syntax parameters /TensorSolver/LBMSolver

!syntax inputs /TensorSolver/LBMSolver

!syntax children /TensorSolver/LBMSolver
