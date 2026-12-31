# TensorBuffers System

The solution fields (or tensors) are declared under the `TensorBuffers` top-level block.
Tensors can be thought of as the equivalent concept to `Variables` in MOOSE. Tensors exist on fixed regular grids
of dimension 1, 2 or 3, as defined in the [Domain](syntax/Domain/index.md) block.

A block without a `type` is a [PlainTensorBuffer.md], a scalar field on the grid. Its
[!param](/TensorBuffers/PlainTensorBuffer/value_dimensions) add trailing dimensions after the
spatial ones: a size, `dim` (e.g. a velocity) or `Q` (the lattice Boltzmann populations of the
[Lattice](syntax/Lattice/index.md)).

## Example Input File Syntax

!listing test/tests/lbm/channel2D.i block=TensorBuffers

!syntax list /TensorBuffers objects=True actions=False subsystems=False

!syntax list /TensorBuffers objects=False actions=False subsystems=True

!syntax list /TensorBuffers objects=False actions=True subsystems=False
