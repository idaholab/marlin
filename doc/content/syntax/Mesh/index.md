# Mesh System

Marlin computes on the grid of the [Domain](syntax/Domain/index.md), not on a mesh. The domain
creates the mesh MOOSE needs itself with a [DomainMeshGenerator.md] spanning the domain, as set by
its `mesh_mode`: a single element (`DUMMY`, the default), or one element per grid cell
(`DOMAIN`, needed by `map_to_aux_variable`, see [AuxVariables](syntax/AuxVariables/index.md)).
With `mesh_mode = MANUAL` the input supplies a `[Mesh]` block instead; a `[Mesh]` block with any
other `mesh_mode` is an error.

## Example Input File Syntax

A mesh with one element per grid cell, generated from the domain:

!listing examples/cahn_hilliard/cahnhilliard.i block=Domain

!syntax list /Mesh objects=True actions=False subsystems=False

!syntax list /Mesh objects=False actions=False subsystems=True

!syntax list /Mesh objects=False actions=True subsystems=False
