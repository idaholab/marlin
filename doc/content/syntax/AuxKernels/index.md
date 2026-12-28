# AuxKernels System

Marlin adds the [ProjectTensorAux.md] AuxKernel, which copies a tensor buffer onto an
auxiliary variable of the mesh: an elemental variable takes the grid cell at the element
centroid, a nodal variable the cell at the node shifted by half a grid spacing. It works for any
variable type, but is slower than the direct mapping of a buffer's
[!param](/TensorBuffers/PlainTensorBuffer/map_to_aux_variable), which needs a first order
Lagrange or a constant monomial variable (see [AuxVariables](syntax/AuxVariables/index.md)).

## Example Input File Syntax

!listing test/tests/cahnhilliard/cahnhilliard.i block=AuxKernels

!syntax list /AuxKernels objects=True actions=False subsystems=False

!syntax list /AuxKernels objects=False actions=False subsystems=True

!syntax list /AuxKernels objects=False actions=True subsystems=False
