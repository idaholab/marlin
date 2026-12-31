# ProjectTensorAux

!syntax description /AuxKernels/ProjectTensorAux

## Overview

Projects the tensor buffer [!param](/AuxKernels/ProjectTensorAux/buffer) onto the auxiliary
variable [!param](/AuxKernels/ProjectTensorAux/variable) by looking up the grid cell co-located
with each degree of freedom. This AuxKernel works on nodal and elemental variables. For elemental
variables the element's vertex average (its centroid on a generated mesh) is used to look up the
co-located grid cell. For nodal variables a shift of half a grid spacing is applied to the nodal
coordinates before the lookup, and the grid index wraps around periodically, so the nodes on the
upper domain boundary take the values of the first cells.

The ideal mesh in either case is a generated mesh with the same dimensions as the grid domain and
the same number of elements as grid cells in each dimension. Using the
[Domain action](/DomainAction.md) with [!param](/Domain/mesh_mode) `= DOMAIN` such a mesh is set
up automatically. For a first order Lagrange or constant monomial variable on such a mesh, the
buffer parameter [!param](/TensorBuffers/PlainTensorBuffer/map_to_aux_variable) copies the
buffer directly into the variable, which is faster. `ProjectTensorAux` also works for other
variable types and for meshes that do not conform to the grid.

The buffer is read from its CPU copy (owned cells only). Restrictions:

- The buffer must be a scalar field (no component axes) of type `float` or `double`; any other
  type is an error.
- The grid index is computed as the coordinate divided by the grid spacing, without subtracting
  the domain minimum, so the lookup assumes a domain that starts at the origin.
- The grid index is a global one, applied to the rank's local buffer, so the lookup is only
  correct in a serial run (with more than one MPI rank the buffers are distributed).

## Example Input File Syntax

!listing test/tests/cahnhilliard/cahnhilliard.i block=AuxKernels

!syntax parameters /AuxKernels/ProjectTensorAux

!syntax inputs /AuxKernels/ProjectTensorAux

!syntax children /AuxKernels/ProjectTensorAux
