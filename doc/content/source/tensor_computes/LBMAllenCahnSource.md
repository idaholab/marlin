# LBMAllenCahnSource

!syntax description /TensorComputes/Solve/LBMAllenCahnSource

## Overview

Adds the source term of the conservative Allen-Cahn equation to the phase-field distribution
[!param](/TensorComputes/Solve/LBMAllenCahnSource/buffer), normally the post-collision one, after
the collision has written it:

!equation
h_i \leftarrow h_i + \left(1 - \frac{1}{2\tau}\right) \frac{w_i\, \mathbf{e}_i \cdot \mathbf{A}}{c_s^2},
\qquad
\mathbf{A} = (\phi\mathbf{u})^{n} - (\phi\mathbf{u})^{n-1} + \frac{4 c_s^2\, \phi(1 - \phi)}{D}\,
\frac{\nabla\phi}{|\nabla\phi|}

with the order parameter $\phi$ ([!param](/TensorComputes/Solve/LBMAllenCahnSource/phi)), the
velocity $\mathbf{u}$ ([!param](/TensorComputes/Solve/LBMAllenCahnSource/velocity)), the gradient
$\nabla\phi$ ([!param](/TensorComputes/Solve/LBMAllenCahnSource/grad_phi)), the relaxation time
$\tau$ of the phase-field collision ([!param](/TensorComputes/Solve/LBMAllenCahnSource/tau)) and
the interface thickness $D$ in lattice units
([!param](/TensorComputes/Solve/LBMAllenCahnSource/thickness)). The last term is the
anti-diffusion that keeps the interface at its thickness. The time derivative of $\phi\mathbf{u}$
is the difference to its value at the previous run of this compute (zero before the first one).
`tau` and `thickness` are numbers or names of scalar constants of the [TensorProblem.md].

## Example Input File Syntax

!listing test/tests/lbm/phase.i block=TensorComputes/Solve/apply_forces_phase

!syntax parameters /TensorComputes/Solve/LBMAllenCahnSource

!syntax inputs /TensorComputes/Solve/LBMAllenCahnSource

!syntax children /TensorComputes/Solve/LBMAllenCahnSource
