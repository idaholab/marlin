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
and `SR2Tensor` buffer types are deprecated aliases of `PlainTensorBuffer`. Unless read from a
file (see below), the entries start at zero. A buffer that a compute uses without a
`[TensorBuffers]` entry is added as a `PlainTensorBuffer` with the default parameters.

[!param](/TensorBuffers/PlainTensorBuffer/dtype) selects floating point (default) or integer
entries, e.g. for a binary media. A scalar field (a buffer without value dimensions) can be read
from an HDF5 file with [!param](/TensorBuffers/PlainTensorBuffer/file): the dataset is named after
the file (without `.h5` and the directory) and spans the global grid, x index first (shape
`(nx, ny[, nz])`), and each rank reads its owned cells with MPI-IO. The values are read without
conversion, so the dataset holds 64-bit floats, or 64-bit integers for `dtype = int`. To create a
compatible HDF5 file, see
`examples/lbm/Karman-vortex/cylinder.ipynb`.

Optional [!param](/TensorBuffers/PlainTensorBuffer/map_to_aux_variable) enables fast projection
of a scalar buffer onto a first-order Lagrange or constant monomial AuxVariable of a mesh with
one element per grid cell (`mesh_mode = DOMAIN` in the [Domain](/DomainAction.md)).

## Example Input File Syntax

!listing test/tests/lbm/channel2D.i block=TensorBuffers/velocity

!listing test/tests/lbm/obstacle.i block=TensorBuffers/binary_media

!syntax parameters /TensorBuffers/PlainTensorBuffer

!syntax inputs /TensorBuffers/PlainTensorBuffer

!syntax children /TensorBuffers/PlainTensorBuffer
