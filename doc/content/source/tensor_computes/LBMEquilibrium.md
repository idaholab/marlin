# LBMEquilibrium

!syntax description /TensorComputes/Solve/LBMEquilibrium

## Overview

Computes the equilibrium distribution of the lattice Boltzmann method, the second-order Hermite
expansion of the Maxwell-Boltzmann distribution,

!equation
f_i^{eq} = w_i \rho \left(1 + \frac{\mathbf{e}_i \cdot \mathbf{u}}{c_s^2}
+ \frac{(\mathbf{e}_i \cdot \mathbf{u})^2}{2 c_s^4} - \frac{\mathbf{u} \cdot \mathbf{u}}{2 c_s^2}\right),

with the weights $w_i$, the velocities $\mathbf{e}_i$ and the sound speed $c_s^2 = 1/3$ of the
[`[Lattice]`](syntax/Lattice/index.md). $\rho$ is the scalar buffer
[!param](/TensorComputes/Solve/LBMEquilibrium/bulk), e.g. a density or a temperature, and
$\mathbf{u}$ the vector buffer [!param](/TensorComputes/Solve/LBMEquilibrium/velocity), of which
the first `dim` components are used. The output buffer has `value_dimensions = Q`. The same
object initializes the distributions in the `[TensorComputes/Initialize]` block.

## Example Input File Syntax

!listing!
[TensorComputes]
  [Solve]
    [feq]
      type = LBMEquilibrium
      buffer = feq
      bulk = rho
      velocity = u
    []
  []
[]
!listing-end!

!syntax parameters /TensorComputes/Solve/LBMEquilibrium

!syntax inputs /TensorComputes/Solve/LBMEquilibrium

!syntax children /TensorComputes/Solve/LBMEquilibrium
