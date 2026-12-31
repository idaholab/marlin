# LBMComputeVelocity

!syntax description /TensorComputes/Solve/LBMComputeVelocity

## Overview

Computes the macroscopic velocity, the first moment of the distribution $f$
([!param](/TensorComputes/Solve/LBMComputeVelocity/f)) over the density $\rho$
([!param](/TensorComputes/Solve/LBMComputeVelocity/rho)), with the lattice velocities
$\mathbf{e}_i$:

!equation
\mathbf{u} = \frac{1}{\rho} \sum_i f_i\, \mathbf{e}_i
+ \frac{\mathbf{F}}{2\rho} + \frac{\mathbf{F}_b}{2\rho}.

The force terms are optional:

- with [!param](/TensorComputes/Solve/LBMComputeVelocity/enable_forces), $\mathbf{F}$ is the
  buffer [!param](/TensorComputes/Solve/LBMComputeVelocity/forces) (`value_dimensions = dim`,
  e.g. from [LBMComputeForces.md] or [LBMComputeSurfaceForces.md]);
- with [!param](/TensorComputes/Solve/LBMComputeVelocity/add_body_force), $\mathbf{F}_b$ is the
  constant body force with the components
  [!param](/TensorComputes/Solve/LBMComputeVelocity/body_force_x),
  [!param](/TensorComputes/Solve/LBMComputeVelocity/body_force_y) and
  [!param](/TensorComputes/Solve/LBMComputeVelocity/body_force_z) (numbers or names of scalar
  constants of the [TensorProblem.md]).

The shift by half the force is the velocity of the Guo forcing scheme. This object adds no
source term to the populations: for a force buffer, [LBMApplyForces.md] adds it after the
collision; the constant body force acts only through this velocity, which the equilibrium then
takes.

## Example Input File Syntax

!listing!
[TensorComputes]
  [Solve]
    [rho]
      type = LBMComputeDensity
      buffer = rho
      f = f
    []
    [vel]
      type = LBMComputeVelocity
      buffer = u
      f = f
      rho = rho
      enable_forces = true
      forces = F
      add_body_force = true
      body_force_x = '1e-6'
      body_force_y = '0.0'
      body_force_z = '0.0'
    []
  []
[]
!listing-end!

!syntax parameters /TensorComputes/Solve/LBMComputeVelocity

!syntax inputs /TensorComputes/Solve/LBMComputeVelocity

!syntax children /TensorComputes/Solve/LBMComputeVelocity
