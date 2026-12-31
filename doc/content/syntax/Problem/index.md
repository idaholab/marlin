# Problem System

Every Marlin object needs a [TensorProblem.md] (or a problem derived from it), which holds the
buffers, the computes, the solver and the outputs, and runs them. The
[Domain](syntax/Domain/index.md) creates a `TensorProblem` when the input does not set a problem
type, with the parameters given in the `[Problem]` block, such as the
[!param](/Problem/TensorProblem/binary_media) of a lattice Boltzmann geometry or scalar constants
for the computes.

## Example Input File Syntax

!listing test/tests/lbm/obstacle.i block=Problem

!syntax list /Problem objects=True actions=False subsystems=False

!syntax list /Problem objects=False actions=False subsystems=True

!syntax list /Problem objects=False actions=True subsystems=False
