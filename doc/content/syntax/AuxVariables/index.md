# AuxVariables System

Marlin copies tensor buffers onto the auxiliary variables of the mesh, so that MOOSE outputs
(e.g. Exodus) and postprocessors can use them. A buffer's
[!param](/TensorBuffers/PlainTensorBuffer/map_to_aux_variable) writes it directly into the
solution vector of a first order Lagrange (nodal) or constant monomial (elemental) variable at
the start and at the end of every time step, on a mesh with one element per grid cell
(`mesh_mode = DOMAIN` in the [Domain](syntax/Domain/index.md)). The [ProjectTensorAux.md]
AuxKernel projects a buffer onto a variable of any type.

## Example Input File Syntax

!listing examples/cahn_hilliard/cahnhilliard.i block=AuxVariables

!syntax list /AuxVariables objects=True actions=False subsystems=False

!syntax list /AuxVariables objects=False actions=False subsystems=True

!syntax list /AuxVariables objects=False actions=True subsystems=False
