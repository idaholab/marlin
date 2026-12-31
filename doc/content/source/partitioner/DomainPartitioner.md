# DomainPartitioner

!syntax description /Mesh/Partitioner/DomainPartitioner

DomainPartitioner partitions the mesh by overlaying a uniform grid on the mesh's bounding box and
assigning all elements whose vertex average falls into the same grid cell to the same processor.
The number of grid cells per direction is user-controllable.

## Overview

Parameters [!param](/Mesh/Partitioner/DomainPartitioner/nx),
[!param](/Mesh/Partitioner/DomainPartitioner/ny), and
[!param](/Mesh/Partitioner/DomainPartitioner/nz) set the number of partitions along x, y, z
(`ny` is used only in 2D and 3D, `nz` only in 3D). If their product does not match the number of
partitions, they are ignored and a balanced factorization of the number of partitions is computed
with `MPI_Dims_create`. The grid cell $(i, j, k)$ goes to processor $i + j\,n_x + k\,n_x n_y$.
This partitioner is helpful for problems with structured spatial locality.

## Example Input File Syntax

!listing!
[Mesh]
  type = GeneratedMesh
  dim = 3
  nx = 64
  ny = 64
  nz = 64
  [Partitioner]
    type = DomainPartitioner
    nx = 4
    ny = 2
    nz = 2
  []
[]
!listing-end!

!syntax parameters /Mesh/Partitioner/DomainPartitioner

!syntax inputs /Mesh/Partitioner/DomainPartitioner

!syntax children /Mesh/Partitioner/DomainPartitioner
