# LaplacianOperator

!syntax description /TensorComputes/Solve/CentralLaplacian

## Overview

Computes [!param](/TensorComputes/Solve/CentralLaplacian/factor) times the Laplacian of the
[!param](/TensorComputes/Solve/CentralLaplacian/input) buffer. One template provides three
objects, one per discretization:

- `CentralLaplacian`: the second-order 3-point or the fourth-order 5-point central difference on
  each axis ([!param](/TensorComputes/Solve/CentralLaplacian/stencil_width)). One (3-point) or
  two (5-point) ghost layers are exchanged before the stencil is applied, and boundary
  conditions on the input buffer fill them on non-periodic faces.
- `IsotropicLaplacian`: the isotropic stencil of the [`[Lattice]`](syntax/Lattice/index.md),
  $\nabla^2 \phi \approx \frac{2}{c_s^2 h^2}\sum_i w_i\,[\phi(\mathbf{x}+\mathbf{e}_i) - \phi(\mathbf{x})]$,
  with the lattice velocities $\mathbf{e}_i$ and weights $w_i$ and the grid spacing $h$, which
  must be the same on every axis. Its error is isotropic to leading order, which keeps interfaces
  from aligning with the grid axes.
- `SpectralLaplacian`: $-k^2$ in Fourier space. It needs an FFT parallel mode.

On a lattice Boltzmann grid the isotropic stencil gives the field a zero normal gradient on every
face, which is right next to a bounce-back wall. On the axes listed in
[!param](/TensorComputes/Solve/IsotropicLaplacian/periodic_axes) it wraps the field periodically
instead, for a field that is periodic across those faces (an axis the domain's
`periodic_directions` does not wrap keeps the zero gradient). On any other grid the input
buffer's boundary conditions set the faces, as for the central stencil, and `periodic_axes` is an
error.

The central and isotropic stencils are linear, so an [ImplicitFDSolver.md] can use them as
operators. On a periodic grid both are symmetric negative semidefinite with the constants as
their nullspace, so with `factor < 0` they are positive semidefinite. The solver rejects a
Laplacian with `factor >= 0`, and `SpectralLaplacian`, which has no stencil.

## Example Input File Syntax

!listing test/tests/real_space/laplacian.i block=TensorComputes/Solve/lap_compute

The isotropic stencil on a lattice Boltzmann grid:

!listing examples/lbm/Phase-field/static_bubble.i block=TensorComputes/Solve/laplacian_phi_compute

!syntax parameters /TensorComputes/Solve/CentralLaplacian

!syntax parameters /TensorComputes/Solve/IsotropicLaplacian

!syntax parameters /TensorComputes/Solve/SpectralLaplacian

!syntax inputs /TensorComputes/Solve/CentralLaplacian

!syntax children /TensorComputes/Solve/CentralLaplacian
