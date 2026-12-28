# LBMForceDistribution

!syntax description /TensorComputes/Solve/LBMForceDistribution

## Overview

Adds the force term of the phase-field lattice Boltzmann model to the hydrodynamic distribution
[!param](/TensorComputes/Solve/LBMForceDistribution/buffer), normally the post-collision one,
after the collision has written it:

!equation
g_i \leftarrow g_i + \left(1 - \frac{1}{2\tau}\right) w_i \left[\frac{\mathbf{e}_i \cdot \mathbf{F}}{c_s^2}
+ \frac{\rho_l - \rho_g}{c_s^2} (\mathbf{e}_i \cdot \mathbf{u}) (\mathbf{e}_i \cdot \nabla\phi)\right]

with the force $\mathbf{F}$ ([!param](/TensorComputes/Solve/LBMForceDistribution/forces), e.g.
the surface tension of [LBMComputeSurfaceForces.md]), the velocity $\mathbf{u}$
([!param](/TensorComputes/Solve/LBMForceDistribution/velocity)), the gradient of the order
parameter ([!param](/TensorComputes/Solve/LBMForceDistribution/grad_phi)) and the liquid and gas
densities $\rho_l$ ([!param](/TensorComputes/Solve/LBMForceDistribution/rho_l)) and $\rho_g$
([!param](/TensorComputes/Solve/LBMForceDistribution/rho_g)). The second term accounts for the
density contrast. $\tau$ is [!param](/TensorComputes/Solve/LBMForceDistribution/tau), or, with
[!param](/TensorComputes/Solve/LBMForceDistribution/is_dynamic_relaxation), the relaxation time of
every cell from the scalar buffer
[!param](/TensorComputes/Solve/LBMForceDistribution/tau_tensor) (`tau` is then not used, but
still required). `tau`, `rho_l` and `rho_g` are numbers or names of scalar constants of the
[TensorProblem.md].

## Example Input File Syntax

!listing test/tests/lbm/phase.i block=TensorComputes/Solve/apply_forces_hydro

!syntax parameters /TensorComputes/Solve/LBMForceDistribution

!syntax inputs /TensorComputes/Solve/LBMForceDistribution

!syntax children /TensorComputes/Solve/LBMForceDistribution
