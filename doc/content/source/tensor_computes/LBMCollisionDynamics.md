# LBMCollisionDynamics

!syntax description /TensorComputes/Solve/LBMBGKCollision

## Overview

The collision step of the lattice Boltzmann method: from the streamed distribution $f$
([!param](/TensorComputes/Solve/LBMBGKCollision/f)) and its equilibrium $f^{eq}$
([!param](/TensorComputes/Solve/LBMBGKCollision/feq)) it writes the post-collision distribution
[!param](/TensorComputes/Solve/LBMBGKCollision/buffer), which streams in the next substep. With
$f^{neq} = f - f^{eq}$, one template provides four objects:

- `LBMBGKCollision`, single relaxation time:
  $f^\star = f^{eq} + \left(1 - \frac{1}{\tau}\right) f^{neq}$, with
  $\tau = \tau_0$ ([!param](/TensorComputes/Solve/LBMBGKCollision/tau0)).
- `LBMMRTCollision`, multiple relaxation times in moment space:
  $f^\star = f^{eq} + f^{neq} - M^{-1} S M f^{neq}$, with the moment matrix $M$ of the lattice and
  the diagonal relaxation rates $S$ of the lattice, whose shear-stress rates are set to $1/\tau_0$.
- `LBMSmagorinskyCollision`, BGK with a Smagorinsky eddy viscosity: every cell relaxes with its
  own $\tau = \tau_{\mathrm{eff}}$ (below).
- `LBMSmagorinskyMRTCollision`, MRT with the shear-stress rates of every cell set to
  $1/\tau_{\mathrm{eff}}$ and the other rates of $S$ kept.

The effective relaxation time adds the eddy viscosity of the Smagorinsky constant $C_s$
([!param](/TensorComputes/Solve/LBMBGKCollision/Cs)):

!equation
\tau_{\mathrm{eff}} = \tau_0 + \frac{C_s \bar{S}}{c_s^2}, \qquad
\bar{S} = \frac{\sqrt{\eta^2 + 4 Q} - \eta}{2 t}, \qquad
t = \frac{\sqrt{C_s}}{c_s}, \qquad \eta = \frac{\tau_0}{t},

where $Q = |\Pi^{neq}| / (\bar\rho\, c_s^2)$, with $\Pi^{neq}$ a moment of the cell's $f^{neq}$
and $\bar\rho$ the mean density over the whole domain (the mean of $\sum_i f_i$ over all cells and
ranks), in lattice units ($\Delta x = 1$).

### Options

- [!param](/TensorComputes/Solve/LBMBGKCollision/projection) replaces $f^{neq}$ by its projection
  onto the second-order Hermite polynomials (regularization) before the collision,
  $f^{neq}_i \leftarrow \frac{w_i}{2 c_s^4} (\mathbf{e}_i \mathbf{e}_i - c_s^2 \mathbf{I}) : \sum_j f^{neq}_j \mathbf{e}_j \mathbf{e}_j$,
  which damps the higher-order non-equilibrium moments. Without it,
  $f^{eq} + f^{neq} = f$.
- [!param](/TensorComputes/Solve/LBMBGKCollision/is_dynamic_relaxation) makes the relaxation
  vary in space: `LBMBGKCollision` takes $\tau$ of every cell from the buffer
  [!param](/TensorComputes/Solve/LBMBGKCollision/tau_tensor), and `LBMMRTCollision` takes the $Q$
  diagonal rates of $S$ of every cell from the buffer
  [!param](/TensorComputes/Solve/LBMBGKCollision/local_relaxation_matrix) (`value_dimensions = Q`,
  e.g. from [LBMComputeEffectiveRelaxation.md]); $\tau_0$ is then not used. The Smagorinsky
  variants ignore this option.

`tau0` and `Cs` are numbers or names of scalar constants of the [TensorProblem.md].

## Example Input File Syntax

BGK:

!listing test/tests/lbm/channel2D.i block=TensorComputes/Solve/collision

MRT:

!listing test/tests/lbm/isotropic_stencil_mrt.i block=TensorComputes/Solve/collision

Smagorinsky MRT:

!listing test/tests/lbm/smagorinsky_mrt.i block=TensorComputes/Solve/root/collision

MRT with relaxation rates that vary in space, and the Hermite projection:

!listing examples/lbm/rarefied_gas/channel.i block=TensorComputes/Solve/collision

!syntax parameters /TensorComputes/Solve/LBMBGKCollision

!syntax inputs /TensorComputes/Solve/LBMBGKCollision

!syntax children /TensorComputes/Solve/LBMBGKCollision

!syntax parameters /TensorComputes/Solve/LBMMRTCollision

!syntax inputs /TensorComputes/Solve/LBMMRTCollision

!syntax children /TensorComputes/Solve/LBMMRTCollision

!syntax parameters /TensorComputes/Solve/LBMSmagorinskyCollision

!syntax inputs /TensorComputes/Solve/LBMSmagorinskyCollision

!syntax children /TensorComputes/Solve/LBMSmagorinskyCollision

!syntax parameters /TensorComputes/Solve/LBMSmagorinskyMRTCollision

!syntax inputs /TensorComputes/Solve/LBMSmagorinskyMRTCollision

!syntax children /TensorComputes/Solve/LBMSmagorinskyMRTCollision
