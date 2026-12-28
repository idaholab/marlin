# LBMComputeForces

!syntax description /TensorComputes/Solve/LBMComputeForces

## Overview

Computes a body-force density for the lattice Boltzmann forcing terms
([LBMComputeVelocity.md], [LBMApplyForces.md]) into the vector buffer
[!param](/TensorComputes/Solve/LBMComputeForces/buffer) (`value_dimensions = dim`). The force is
zero except for its component along the axis
[!param](/TensorComputes/Solve/LBMComputeForces/gravity_direction) (`0` for $x$, `1` for $y$, the
default, `2` for $z$), which is the sum of the enabled terms:

- gravity, with [!param](/TensorComputes/Solve/LBMComputeForces/enable_gravity):
  $F = g \rho$, with the density $\rho$ of the buffer
  [!param](/TensorComputes/Solve/LBMComputeForces/rho);
- buoyancy in the Boussinesq approximation, with
  [!param](/TensorComputes/Solve/LBMComputeForces/enable_buoyancy) (for coupled heat and mass
  transfer): $F = g \rho_0 (T - T_0)$, with the temperature $T$ of the buffer
  [!param](/TensorComputes/Solve/LBMComputeForces/temperature), the reference temperature $T_0$
  ([!param](/TensorComputes/Solve/LBMComputeForces/T0)) and the reference density $\rho_0$
  ([!param](/TensorComputes/Solve/LBMComputeForces/rho0)).

Here $g$ is [!param](/TensorComputes/Solve/LBMComputeForces/gravity), taken with its sign along
the axis in both terms: with $g > 0$, gravity pulls toward the positive axis and the buoyancy
pushes the fluid with $T > T_0$ toward it. `gravity`, `T0` and `rho0` are numbers or names of
scalar constants of the [TensorProblem.md].

## Example Input File Syntax

!listing examples/lbm/natural_convection_3D/convection.i block=TensorComputes/Solve/Compute_forces

!syntax parameters /TensorComputes/Solve/LBMComputeForces

!syntax inputs /TensorComputes/Solve/LBMComputeForces

!syntax children /TensorComputes/Solve/LBMComputeForces
