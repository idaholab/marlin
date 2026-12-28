# ForwardFFT / InverseFFT

Perform fast Fourier transforms on tensor buffers. `ForwardFFT` maps a real-space buffer to its
reciprocal representation; `InverseFFT` maps the reciprocal buffer back to real space. The
transform runs over the spatial axes of the domain, so a buffer with trailing component axes is
transformed component by component. The forward transform is unnormalized and the inverse divides
by the number of grid points. In the `REAL_SPACE` parallel mode of the `[Domain]` the transforms
are an error.

## Example Input File Syntax

A forward transform, a multiplication in reciprocal space, and the inverse transform back to real
space:

!listing test/tests/anisotropic_grain_growth/sigma3_circular_grain.i block=TensorComputes/Solve/gr0_bar TensorComputes/Solve/kappa_laplacian_gr0_hat TensorComputes/Solve/kappa_laplacian_gr0

## ForwardFFT

!syntax description /TensorComputes/Solve/ForwardFFT

!syntax parameters /TensorComputes/Solve/ForwardFFT

!syntax inputs /TensorComputes/Solve/ForwardFFT

!syntax children /TensorComputes/Solve/ForwardFFT

## InverseFFT

!syntax description /TensorComputes/Solve/InverseFFT

!syntax parameters /TensorComputes/Solve/InverseFFT

!syntax inputs /TensorComputes/Solve/InverseFFT

!syntax children /TensorComputes/Solve/InverseFFT
