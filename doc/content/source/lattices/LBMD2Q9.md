# LBMD2Q9

!syntax description /Lattice/LBMD2Q9

## Overview

The 2D lattice with 9 velocities, declared in the `[Lattice]` block (see [AddLatticeAction.md]).
It holds the velocities $\mathbf{e}_i$ and weights $w_i$, the sound speed $c_s^2 = 1/3$, the
opposite of every direction, the incoming directions on every domain face, and the moment matrix
$M$ and the default relaxation rates $S$ of the MRT collisions. The lattice Boltzmann computes and
boundary conditions take them from the lattice, and so do the isotropic stencils
(`IsotropicGradient`, `IsotropicLaplacian`).

| $i$ | $\mathbf{e}_i$ | $w_i$ |
| :- | :- | :- |
| 0 | $(0, 0)$ | $4/9$ |
| 1, 2, 3, 4 | $(1, 0)$, $(0, 1)$, $(-1, 0)$, $(0, -1)$ | $1/9$ |
| 5, 6, 7, 8 | $(1, 1)$, $(-1, 1)$, $(-1, -1)$, $(1, -1)$ | $1/36$ |

The rows of $M$ are the moments $\rho$, $e$, $\epsilon$, $j_x$, $q_x$, $j_y$, $q_y$, $p_{xx}$ and
$p_{xy}$, with the rates $S = \mathrm{diag}(1, 1/1.1, 1/1.2, 1, 1, 1, 1, 1, 1)$. The MRT
collisions set the rates of the shear stresses $p_{xx}$ and $p_{xy}$ from the relaxation time
(see [LBMCollisionDynamics.md]).

## Example Input File Syntax

!listing test/tests/lbm/channel2D.i block=Lattice/d2q9

!syntax parameters /Lattice/LBMD2Q9

!syntax inputs /Lattice/LBMD2Q9

!syntax children /Lattice/LBMD2Q9
