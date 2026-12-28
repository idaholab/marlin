# LBMZouHeBC

!syntax description /TensorComputes/BCs/LBMZouHeDensityBC

## Overview

Zou-He boundary conditions on a domain face, for the D2Q9, D3Q19 and D3Q27 lattices. With $u$
the velocity along the face's axis ($+x$, $+y$ or $+z$), the density and $u$ satisfy

!equation
\rho (1 \mp u) = \sum_{\text{neutral}} f_i + 2 \sum_{\text{outgoing}} f_i

with $-$ on a lower face (`left`, `bottom`, `front`) and $+$ on an upper one, the neutral
directions having no component along the axis. One template provides two objects, which give one
of $\rho$ and $u$ and take the other from this relation:

- `LBMZouHeDensityBC` prescribes the density,
  [!param](/TensorComputes/BCs/LBMZouHeDensityBC/value), for pressure inlets and outlets;
- `LBMZouHeVelocityBC` prescribes the velocity along the face's axis,
  [!param](/TensorComputes/BCs/LBMZouHeVelocityBC/value), for velocity inlets and outlets. On
  the left face of a D2Q9 lattice it can perturb the inlet profile
  ([!param](/TensorComputes/BCs/LBMZouHeVelocityBC/perturb)) to trigger vortex shedding.

The incoming populations are then set from their opposites,
$f_i = f_{\bar{\imath}} + 2 w_i / c_s^2 \, e_i \, \rho u$. D2Q9 uses the Zou-He formulas with the
tangential momentum correction instead. The known populations are read from
[!param](/TensorComputes/BCs/LBMZouHeDensityBC/f), normally the streamed distribution itself, and
`value` is a number or the name of a scalar constant of the [TensorProblem.md]. Every face of the
domain is supported; `wall` and `region` set nothing.

### Part of a face

With [!param](/TensorComputes/BCs/LBMZouHeVelocityBC/face_region) the condition acts only on
the face cells where the binary media equals that value, and the other face cells keep what
streaming and the other boundary conditions give them. This puts an inlet and an outlet on one
face, e.g. two channels that run in opposite directions, each marked by its own fluid value in
the media. Every population boundary condition on a domain face takes the parameter.

## Example Input File Syntax

!listing test/tests/lbm/vertical_density_bcs.i block=TensorComputes/BCs/top
!listing test/tests/lbm/vertical_velocity_bcs.i block=TensorComputes/BCs/bottom

An inlet on the top channel's cells of the left face:

!listing test/tests/coupling/conjugate_counterflow.i block=TensorComputes/BCs/hot_inlet

!syntax parameters /TensorComputes/BCs/LBMZouHeDensityBC

!syntax inputs /TensorComputes/BCs/LBMZouHeDensityBC

!syntax children /TensorComputes/BCs/LBMZouHeDensityBC

!syntax parameters /TensorComputes/BCs/LBMZouHeVelocityBC

!syntax inputs /TensorComputes/BCs/LBMZouHeVelocityBC

!syntax children /TensorComputes/BCs/LBMZouHeVelocityBC
