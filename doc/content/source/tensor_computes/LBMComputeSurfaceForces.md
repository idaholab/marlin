# LBMComputeSurfaceForces

!syntax description /TensorComputes/Solve/LBMComputeSurfaceForces

## Overview

Computes the interfacial tension force density of the phase-field lattice Boltzmann model,

!equation
\mathbf{F}_s = \mu \nabla\phi,

from the chemical potential $\mu$
([!param](/TensorComputes/Solve/LBMComputeSurfaceForces/chemical_potential), e.g. from
[LBMComputeChemicalPotential.md]) and the gradient of the order parameter
([!param](/TensorComputes/Solve/LBMComputeSurfaceForces/grad_phi)). The result is a vector field
written to [!param](/TensorComputes/Solve/LBMComputeSurfaceForces/buffer)
(`value_dimensions = dim`), which [LBMComputeVelocity.md] and [LBMForceDistribution.md] read as
their `forces`.

## Example Input File Syntax

!listing examples/lbm/Phase-field/droplet_impact.i block=TensorComputes/Solve/compute_forces

!syntax parameters /TensorComputes/Solve/LBMComputeSurfaceForces

!syntax inputs /TensorComputes/Solve/LBMComputeSurfaceForces

!syntax children /TensorComputes/Solve/LBMComputeSurfaceForces
