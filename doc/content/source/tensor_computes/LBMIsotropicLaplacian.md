# LBMIsotropicLaplacian

!syntax description /TensorComputes/Solve/LBMIsotropicLaplacian

This object uses an isotropic finite difference method to compute the Laplacian of the phase field order parameter for LBM simulations.

## Overview

Computes an isotropic finite\-difference approximation to the Laplacian $\nabla^2 \phi$ on the
LBM grid, $\nabla^2 \phi \approx \frac{2}{c_s^2}\sum_i w_i\,[\phi(\mathbf{x}+\mathbf{e}_i) - \phi(\mathbf{x})]$,
with the velocities $\mathbf{e}_i$ and weights $w_i$ of the [`[Lattice]`](syntax/Lattice/index.md). Provide the scalar field with
[!param](/TensorComputes/Solve/LBMIsotropicLaplacian/scalar_field) and select the destination
scalar buffer via [!param](/TensorComputes/Solve/LBMIsotropicLaplacian/buffer).

## Example Input File Syntax

!listing test/tests/lbm/phase.i block=TensorComputes/Solve/laplacian_phi

!syntax parameters /TensorComputes/Solve/LBMIsotropicLaplacian

!syntax inputs /TensorComputes/Solve/LBMIsotropicLaplacian

!syntax children /TensorComputes/Solve/LBMIsotropicLaplacian
