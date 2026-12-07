# LBMD3Q27

!syntax description /Lattice/LBMD3Q27

LBMD3Q27 objects create the D3Q27 lattice. This object holds tensors for directions and weights of streaming, momentum and inverse transformation matrices, diagonal relaxation matrix, and the indices of boundaries required for boundary conditions.

## Overview

Constructs a 3\-D, 27\-velocity LBM lattice (D3Q27) and exposes its discrete velocities, weights,
and indexing used by streaming and boundary conditions.

## Example Input File Syntax

!listing examples/lbm/Formula1-aerodynamics/f1.i block=/Lattice

!syntax parameters /Lattice/LBMD3Q27

!syntax inputs /Lattice/LBMD3Q27

!syntax children /Lattice/LBMD3Q27
