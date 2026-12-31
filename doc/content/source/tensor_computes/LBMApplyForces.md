# LBMApplyForces

!syntax description /TensorComputes/Solve/LBMApplyForces

## Overview

Adds a body-force term to a post-collision distribution
[!param](/TensorComputes/Solve/LBMApplyForces/buffer), after the collision has written it:

!equation
f_i \leftarrow f_i + \left(1 - \frac{1}{2\tau_0}\right) \rho\, \frac{w_i\, \mathbf{e}_i \cdot \mathbf{F}}{c_s^2}

with the density $\rho$ ([!param](/TensorComputes/Solve/LBMApplyForces/rho)), the force
$\mathbf{F}$ ([!param](/TensorComputes/Solve/LBMApplyForces/forces), a buffer with
`value_dimensions = dim`, e.g. from [LBMComputeForces.md]) and the relaxation time $\tau_0$
([!param](/TensorComputes/Solve/LBMApplyForces/tau0), a number or the name of a scalar constant).
The term is the velocity-independent part of the Guo forcing term times the density; it has no
velocity-dependent terms, and [!param](/TensorComputes/Solve/LBMApplyForces/velocity) does not
enter it. The other half of the Guo scheme, the shift of the velocity by $\mathbf{F}/(2\rho)$, is
the [!param](/TensorComputes/Solve/LBMComputeVelocity/enable_forces) option of
[LBMComputeVelocity.md].

## Example Input File Syntax

!listing examples/lbm/natural_convection_3D/convection.i block=TensorComputes/Solve/Apply_forces

!syntax parameters /TensorComputes/Solve/LBMApplyForces

!syntax inputs /TensorComputes/Solve/LBMApplyForces

!syntax children /TensorComputes/Solve/LBMApplyForces
