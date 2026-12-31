# AddTensorBCAction

!syntax description /TensorComputes/BCs/AddTensorBCAction

## Overview

The `AddTensorBCAction` builds every object under `[TensorComputes/BCs]` and adds it to the
[TensorProblem.md], which sorts it by its base class:

- a ghost-cell boundary condition (a `GhostBC`, e.g. [TensorRobinBC.md]) fills the ghost cells of
  its buffer on its face. A buffer has at most one on each face; a second one is an error.
- a population boundary condition (a `PopulationBC`, e.g. [LBMBounceBack.md]) rewrites the
  lattice Boltzmann distributions of its buffer after streaming. These run in the order of the
  input file.

Any other object in the block is an error. The boundary conditions are created after the buffers
and before the `[TensorComputes/Solve]` computes, so the problem can check them against the
ghost layers the computes read. See [BCs](syntax/TensorComputes/BCs/index.md) for both kinds.

## Example Input File Syntax

Ghost-cell boundary conditions of a finite-difference field:

!listing test/tests/real_space/neumann_linear.i block=TensorComputes/BCs

Population boundary conditions of a lattice Boltzmann flow:

!listing test/tests/lbm/obstacle.i block=TensorComputes/BCs

!syntax parameters /TensorComputes/BCs/AddTensorBCAction
