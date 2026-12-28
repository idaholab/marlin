# DomainMeshGenerator

!syntax description /Mesh/DomainMeshGenerator

This object should not be used directly, but instead be added through the
[Domain action](/DomainAction.md).

## Overview

A `GeneratedMeshGenerator` that disables renumbering of the generated mesh. Unless
[!param](/Domain/mesh_mode) is `MANUAL`, the `[Domain]` block adds one, named
`domain_mesh_generator`, with the bounds of the grid domain and with one element per grid cell
(`mesh_mode = DOMAIN`) or a single element spanning the domain (`mesh_mode = DUMMY`).

## Example Input File Syntax

!listing test/tests/lbm/channel2D.i block=Domain

!syntax parameters /Mesh/DomainMeshGenerator

!syntax inputs /Mesh/DomainMeshGenerator

!syntax children /Mesh/DomainMeshGenerator
