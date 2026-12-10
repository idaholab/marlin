# PlainTensorBuffer

!syntax description /TensorBuffers/PlainTensorBuffer

A `PlainTensorBuffer` holds a `torch::Tensor` over the local grid, including the ghost layers
of a `REAL_SPACE` run. It is the buffer type of every solver family: spectral, finite difference
and lattice Boltzmann.

## Overview

The leading axes are the spatial ones (`[Nx]`, `[Nx, Ny]` or `[Nx, Ny, Nz]`). Optional trailing
value dimensions are set with [!param](/TensorBuffers/PlainTensorBuffer/value_dimensions); each
entry is a size, `Q` (the number of velocities of the [Lattice](syntax/Lattice/index.md)) or
`dim` (the domain dimension):

| Content | `value_dimensions` | 2D shape |
| - | - | - |
| scalar field (density, speed, media) | (none) | `[Nx, Ny]` |
| vector field (velocity, force) | `dim` | `[Nx, Ny, 2]` |
| lattice Boltzmann distribution | `Q` | `[Nx, Ny, 9]` for D2Q9 |

A tensor compute may also assign a tensor with other trailing value dimensions to the buffer,
e.g. the vector or symmetric rank-two tensor outputs of a NEML2 model. The former `VectorTensor`
and `SR2Tensor` buffer types are deprecated aliases of `PlainTensorBuffer`.

[!param](/TensorBuffers/PlainTensorBuffer/dtype) selects floating point (default) or integer
entries, e.g. for a binary media. A scalar field can be read from an HDF5 file with
[!param](/TensorBuffers/PlainTensorBuffer/file): the dataset is named after the file (without
`.h5`) and spans the global grid, and each rank reads its owned cells with MPI-IO. To create a
compatible HDF5 file, see !listing examples/lbm/Karman-vortex/cylinder.ipynb

Optional [!param](/TensorBuffers/PlainTensorBuffer/map_to_aux_variable) enables fast projection
onto a matching mesh variable.

## Example Input File Syntax

!listing test/tests/lbm/channel2D.i block=TensorBuffers/velocity

!listing test/tests/lbm/obstacle.i block=TensorBuffers/binary_media

!syntax parameters /TensorBuffers/PlainTensorBuffer

!syntax inputs /TensorBuffers/PlainTensorBuffer

!syntax children /TensorBuffers/PlainTensorBuffer
