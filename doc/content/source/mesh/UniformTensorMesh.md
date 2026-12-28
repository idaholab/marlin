# UniformTensorMesh

!syntax description /Mesh/UniformTensorMesh

!alert warning title=Deprecated
This object is deprecated in favor of the [Domain action](/DomainAction.md).

## Overview

Builds a mesh of `EDGE2`, `QUAD4`, or `HEX8` elements with [!param](/Mesh/UniformTensorMesh/nx),
[!param](/Mesh/UniformTensorMesh/ny), and [!param](/Mesh/UniformTensorMesh/nz) elements from the
origin to [!param](/Mesh/UniformTensorMesh/xmax), [!param](/Mesh/UniformTensorMesh/ymax), and
[!param](/Mesh/UniformTensorMesh/zmax) (the lower bounds are always zero). Renumbering is
disabled, and the mesh must not be modified after it is built.

## Example Input File Syntax

The `[Domain]` block replaces this object: with [!param](/Domain/mesh_mode) `= DOMAIN` it sets up
the grid and a mesh with one element per grid cell.

!listing test/tests/cahnhilliard/cahnhilliard.i block=Domain

!syntax parameters /Mesh/UniformTensorMesh

!syntax inputs /Mesh/UniformTensorMesh

!syntax children /Mesh/UniformTensorMesh
