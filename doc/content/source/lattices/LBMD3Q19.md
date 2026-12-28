# LBMD3Q19

!syntax description /Lattice/LBMD3Q19

## Overview

The 3D lattice with 19 velocities, declared in the `[Lattice]` block (see [AddLatticeAction.md]).
It holds the velocities $\mathbf{e}_i$ and weights $w_i$, the sound speed $c_s^2 = 1/3$, the
opposite of every direction, the incoming directions on every domain face, and the moment matrix
$M$ and the default relaxation rates $S$ of the MRT collisions. The lattice Boltzmann computes and
boundary conditions take them from the lattice, and so do the isotropic stencils
(`IsotropicGradient`, `IsotropicLaplacian`).

| $i$ | $\mathbf{e}_i$ | $w_i$ |
| :- | :- | :- |
| 0 | $(0, 0, 0)$ | $1/3$ |
| 1 to 6 | $(0, 0, \pm 1)$, $(0, \pm 1, 0)$, $(\pm 1, 0, 0)$ | $1/18$ |
| 7 to 10 | $(0, 1, 1)$, $(0, 1, -1)$, $(0, -1, 1)$, $(0, -1, -1)$ | $1/36$ |
| 11 to 14 | $(1, 0, 1)$, $(1, 0, -1)$, $(-1, 0, 1)$, $(-1, 0, -1)$ | $1/36$ |
| 15 to 18 | $(1, 1, 0)$, $(1, -1, 0)$, $(-1, 1, 0)$, $(-1, -1, 0)$ | $1/36$ |

with $+1$ before $-1$ in each pair of directions 1 to 6. The MRT collisions set the rates of the
five shear-stress moments (rows 9, 11, 13, 14 and 15 of $M$) from the relaxation time (see
[LBMCollisionDynamics.md]).

## Example Input File Syntax

!listing test/tests/lbm/neumann_box.i block=Lattice/d3q19

!syntax parameters /Lattice/LBMD3Q19

!syntax inputs /Lattice/LBMD3Q19

!syntax children /Lattice/LBMD3Q19
