# LBMEquilibriumBC

!syntax description /TensorComputes/BCs/LBMDirichletBC

## Overview

Non-equilibrium boundary conditions for lattice Boltzmann simulations. The non-equilibrium part of
the distribution function is taken from the existing values in the boundary cell, and the
equilibrium part from the prescribed boundary moment:

!equation
f_i = f_i^{eq}(\rho_b, \mathbf{u}) + f_i^{old} - f_i^{eq}

with $f^{old}$ the previous substep's state of
[!param](/TensorComputes/BCs/LBMDirichletBC/f_old) (normally the post-collision distribution), $f^{eq}$ the
equilibrium buffer [!param](/TensorComputes/BCs/LBMDirichletBC/feq) and $\mathbf{u}$ the
[!param](/TensorComputes/BCs/LBMDirichletBC/velocity) of the cell.

One template provides two objects:

- `LBMDirichletBC` fixes the value of a macroscopic moment (like density or temperature) at the
  boundary, $\rho_b$ = [!param](/TensorComputes/BCs/LBMDirichletBC/value). On a domain face it
  sets every direction. It is not recommended for prescribed velocities; use
  [LBMZouHeVelocityBC](LBMZouHeBC.md) for those.
- `LBMNeumannBC` fixes a gradient at the boundary, $\rho_b = \rho +$
  [!param](/TensorComputes/BCs/LBMNeumannBC/gradient), with $\rho$ the moment in the boundary
  cell ([!param](/TensorComputes/BCs/LBMNeumannBC/rho)). On a domain face it sets the incoming
  (missing) directions only.

Both support the domain faces (`left`, `right`, `top`, `bottom`, `front`, `back`), `wall` for the
wall layer of the binary media (the fluid cells next to a solid cell) and `region` for the cells of
the binary media marked with [!param](/TensorComputes/BCs/LBMDirichletBC/region_id). On `wall` and
`region` they set every direction. The `region` boundary lets different walls of the domain carry
different values; it needs `region_id` and sets nothing without it.

## Example Input File Syntax

!listing!
[TensorComputes]
  [BCs]
    [walls]
      type = LBMDirichletBC
      buffer = g
      f_old = gpc
      feq = geq
      velocity = velocity
      rho = T
      value = 1.0
      region_id = 2
      boundary = region
    []
    [heat_source]
      type = LBMNeumannBC
      buffer = g
      f_old = gpc
      feq = geq
      velocity = velocity
      rho = T
      gradient = 0.001
      region_id = 3
      boundary = region
    []
  []
[]
!listing-end!

!syntax parameters /TensorComputes/BCs/LBMDirichletBC

!syntax inputs /TensorComputes/BCs/LBMDirichletBC

!syntax children /TensorComputes/BCs/LBMDirichletBC

!syntax parameters /TensorComputes/BCs/LBMNeumannBC

!syntax inputs /TensorComputes/BCs/LBMNeumannBC

!syntax children /TensorComputes/BCs/LBMNeumannBC
