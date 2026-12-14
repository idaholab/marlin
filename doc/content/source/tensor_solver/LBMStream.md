# LBMStream

!syntax description /TensorSolver/LBMStream

This tensor solver moves LBM distributions in time by streaming them based to the chosen stencil. The old state buffers must be post collision distributions. Multiple input and output buffers can be provided.

## Overview

Streams distribution functions along stencil directions to advance in time. Provide the active
distribution buffer via [!param](/TensorSolver/LBMStream/buffer) and the post\-collision history via
[!param](/TensorSolver/LBMStream/f_old).

## Substeps

Each time step runs [!param](/TensorSolver/LBMStream/substeps) lattice Boltzmann substeps. A
substep moves the state of every buffer (the post-collision distributions become the history
[!param](/TensorSolver/LBMStream/f_old) reads), exchanges the halo of that history (wrapped on the
periodic axes, from the neighboring ranks in parallel), streams it from the halo, applies the
population boundary conditions of the
`[TensorComputes/BCs]` block, and then runs [!param](/TensorSolver/LBMStream/root_compute), by
default every compute of the `[TensorComputes/Solve]` block (the macroscopic moments, the
equilibrium and the collision).

## Convergence over the substeps

With [!param](/TensorSolver/LBMStream/steady_state_buffer) set (e.g. the speed), every
[!param](/TensorSolver/LBMStream/check_interval) substeps the solver logs the relative change of
that buffer's L1 norm since the previous check, $\sum |u - u_\text{prev}| / \sum |u|$ over all
ranks. The substeps of the time step stop once the change is below
[!param](/TensorSolver/LBMStream/steady_state_tolerance), and the time step fails if the change
is NaN, which happens when the solve diverges. The first check of a run reports a change of 1.

## Example Input File Syntax

!listing test/tests/lbm/channel2D.i block=TensorSolver

!syntax parameters /TensorSolver/LBMStream

!syntax inputs /TensorSolver/LBMStream

!syntax children /TensorSolver/LBMStream
