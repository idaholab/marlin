# GradientOperator

!syntax description /TensorComputes/Solve/CentralGradient

## Overview

Computes the gradient of the [!param](/TensorComputes/Solve/CentralGradient/input) buffer. The
output is a vector buffer with the components $(\partial_x u, \partial_y u, \ldots)$ along its
last axis, one per axis of the domain. With
[!param](/TensorComputes/Solve/CentralGradient/components) `= 3` it always has three, zero beyond
the domain's dimension, which is what consumers of 3D normals such as [AnisotropicGBEnergy.md]
expect. Setting [!param](/TensorComputes/Solve/CentralGradient/component) computes only that
component, into a scalar buffer; it must be an axis of the domain, and setting `components` with
it is an error.

One template provides three objects, one per discretization:

- `CentralGradient`: the second-order 3-point or the fourth-order 5-point central difference
  ([!param](/TensorComputes/Solve/CentralGradient/stencil_width)). One (3-point) or two (5-point)
  ghost layers are exchanged before the stencil is applied, and boundary conditions on the input
  buffer fill them on non-periodic faces.
- `IsotropicGradient`: the isotropic stencil of the [`[Lattice]`](syntax/Lattice/index.md),
  $\partial_a \phi \approx \frac{1}{c_s^2 h}\sum_i w_i e_{i,a}\,\phi(\mathbf{x}+\mathbf{e}_i)$,
  with the lattice velocities $\mathbf{e}_i$ and weights $w_i$ and the grid spacing $h$ along
  the axis.
- `SpectralGradient`: $\mathcal{F}^{-1}\{ i \, k_a \, \mathcal{F}\{u\}\}$. It needs an FFT
  parallel mode. With [!param](/TensorComputes/Solve/SpectralGradient/input_is_reciprocal)
  `= true` the input is already in reciprocal space, which saves the forward transform.

On a lattice Boltzmann grid the isotropic stencil gives the field a zero normal gradient on every
face, which is right next to a bounce-back wall. On the axes listed in
[!param](/TensorComputes/Solve/IsotropicGradient/periodic_axes) it wraps the field periodically
instead, for a field that is periodic across those faces (an axis the domain's
`periodic_directions` does not wrap keeps the zero gradient). The output is zero in the cells of
the binary media whose value is listed in
[!param](/TensorComputes/Solve/IsotropicGradient/solid_values) (the solid cells, 0, by default),
and it has one component per axis (`components = 3` is an error in 2D). On any other grid the input
buffer's boundary conditions set the faces, as for the central stencil, and `periodic_axes` and
`solid_values` are errors.

## Example Input File Syntax

One spectral component:

!listing test/tests/gradient/gradient.i block=TensorComputes/Initialize/gradx_sin

The spectral vector gradient:

!listing test/tests/typed_tensors/gradient_vector.i block=TensorComputes/Initialize/grad_c

The isotropic stencil on a lattice Boltzmann grid:

!listing examples/lbm/Phase-field/static_bubble.i block=TensorComputes/Initialize/grad_phi_init

!syntax parameters /TensorComputes/Solve/CentralGradient

!syntax parameters /TensorComputes/Solve/IsotropicGradient

!syntax parameters /TensorComputes/Solve/SpectralGradient

!syntax inputs /TensorComputes/Solve/CentralGradient

!syntax children /TensorComputes/Solve/CentralGradient
