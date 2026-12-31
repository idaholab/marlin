# AddLatticeAction

!syntax description /Lattice/AddLatticeAction

## Overview

The `AddLatticeAction` builds the lattice declared under `[Lattice]`, the velocity set (also
called a descriptor) of the lattice Boltzmann method, and adds it to the [TensorProblem.md]:
[LBMD2Q9.md] in 2D, [LBMD3Q19.md] or [LBMD3Q27.md] in 3D. A problem has at most one lattice.

A lattice needs `parallel_mode = REAL_SPACE` in the [Domain](syntax/Domain/index.md). It gives every
buffer a halo of one ghost layer, in serial runs too. The lattice is added before the buffers, so
their [!param](/TensorBuffers/PlainTensorBuffer/value_dimensions) can use its number of velocities,
`Q`. See [Lattice](syntax/Lattice/index.md).

## Example Input File Syntax

!listing test/tests/lbm/channel2D.i block=Lattice

!syntax parameters /Lattice/AddLatticeAction
