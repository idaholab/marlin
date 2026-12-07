# LBMIsotropicGradient

!syntax description /TensorComputes/Solve/LBMIsotropicGradient

This object uses an isotropic finite difference method to compute the gradient of the phase field order parameter for LBM simulations.

## Overview

Computes an isotropic finite\-difference approximation to $\nabla \phi$ on the LBM grid,
$\partial_a \phi \approx \frac{1}{c_s^2}\sum_i w_i e_{i,a}\,\phi(\mathbf{x}+\mathbf{e}_i)$, with
the velocities $\mathbf{e}_i$ and weights $w_i$ of the [`[Lattice]`](syntax/Lattice/index.md). Provide
the scalar field with
[!param](/TensorComputes/Solve/LBMIsotropicGradient/scalar_field) and select the destination
vector buffer via [!param](/TensorComputes/Solve/LBMIsotropicGradient/buffer).

## Example Input File Syntax

!listing test/tests/lbm/phase.i block=TensorComputes/Solve/grad_phi

!syntax parameters /TensorComputes/Solve/LBMIsotropicGradient

!syntax inputs /TensorComputes/Solve/LBMIsotropicGradient

!syntax children /TensorComputes/Solve/LBMIsotropicGradient
