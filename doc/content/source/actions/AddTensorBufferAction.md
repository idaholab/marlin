# AddTensorBufferAction

!syntax description /TensorBuffers/AddTensorBufferAction

## Overview

The `AddTensorBufferAction` builds every buffer under `[TensorBuffers]` and adds it to the
[TensorProblem.md]. A block without `type` is a [PlainTensorBuffer.md], so an empty block declares
a scalar field. Buffer names are unique.

The action runs after the [Lattice](syntax/Lattice/index.md) is added, so a buffer can size a
value dimension with its number of velocities, `Q`. A buffer with `Q` in its
[!param](/TensorBuffers/PlainTensorBuffer/value_dimensions) holds lattice Boltzmann distributions
and makes the grid a lattice Boltzmann grid. Its faces are periodic along the
[!param](/Domain/periodic_directions) of the domain and closed by population boundary conditions
on the other axes.

A reciprocal-space buffer is an error in the `REAL_SPACE` parallel mode. A buffer with
[!param](/TensorBuffers/PlainTensorBuffer/map_to_aux_variable) is copied to that auxiliary
variable, which has to be first-order Lagrange or constant monomial; [ProjectTensorAux.md] transfers
a buffer to a variable of any other type.

## Example Input File Syntax

!listing test/tests/cahnhilliard/cahnhilliard_explicit.i block=TensorBuffers

!syntax parameters /TensorBuffers/AddTensorBufferAction
