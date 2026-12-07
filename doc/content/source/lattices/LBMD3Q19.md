# LBMD3Q19

!syntax description /Lattice/LBMD3Q19

LBMD3Q19 objects create the D3Q19 lattice. This object holds tensors for directions and weights of streaming, momentum and inverse transformation matrices, diagonal relaxation matrix, and the indices of boundaries required for boundary conditions.

## Overview

Constructs a 3\-D, 19\-velocity LBM lattice (D3Q19) and exposes its discrete velocities, weights,
and indexing used by streaming and boundary conditions.

## Example Input File Syntax

!listing test/tests/lbm/neumann_box.i block=Lattice/d3q19

!syntax parameters /Lattice/LBMD3Q19

!syntax inputs /Lattice/LBMD3Q19

!syntax children /Lattice/LBMD3Q19
