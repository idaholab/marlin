# LBMD3Q27

!syntax description /Lattice/LBMD3Q27

## Overview

The 3D lattice with 27 velocities, declared in the `[Lattice]` block (see [AddLatticeAction.md]).
It holds the velocities $\mathbf{e}_i$ and weights $w_i$, the sound speed $c_s^2 = 1/3$, the
opposite of every direction, the incoming directions on every domain face, and the transformation
matrix $M$ and the default relaxation rates $S$ of the MRT collisions. The lattice Boltzmann
computes and boundary conditions take them from the lattice, and so do the isotropic stencils
(`IsotropicGradient`, `IsotropicLaplacian`).

| $i$ | $\mathbf{e}_i$ | $w_i$ |
| :- | :- | :- |
| 0 | $(0, 0, 0)$ | $8/27$ |
| 1 to 6 | $(\pm 1, 0, 0)$, $(0, \pm 1, 0)$, $(0, 0, \pm 1)$ | $2/27$ |
| 7 to 10 | $(1, 1, 0)$, $(1, -1, 0)$, $(-1, 1, 0)$, $(-1, -1, 0)$ | $1/54$ |
| 11 to 14 | $(1, 0, 1)$, $(1, 0, -1)$, $(-1, 0, 1)$, $(-1, 0, -1)$ | $1/54$ |
| 15 to 18 | $(0, 1, 1)$, $(0, 1, -1)$, $(0, -1, 1)$, $(0, -1, -1)$ | $1/54$ |
| 19 to 22 | $(1, 1, 1)$, $(1, -1, 1)$, $(1, -1, -1)$, $(1, 1, -1)$ | $1/216$ |
| 23 to 26 | $(-1, 1, 1)$, $(-1, -1, 1)$, $(-1, -1, -1)$, $(-1, 1, -1)$ | $1/216$ |

with $+1$ before $-1$ in each pair of directions 1 to 6.

## Example Input File Syntax

!listing examples/lbm/Formula1-aerodynamics/f1.i block=/Lattice

!syntax parameters /Lattice/LBMD3Q27

!syntax inputs /Lattice/LBMD3Q27

!syntax children /Lattice/LBMD3Q27
