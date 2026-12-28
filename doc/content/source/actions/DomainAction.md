# DomainAction

!syntax description /Domain/DomainAction

## Overview

`DomainAction` configures the simulation grid and compute devices, and wires up
the minimal runtime needed for Marlin problems:

- Sets problem dimension and grid resolution ([!param](/Domain/dim), [!param](/Domain/nx), [!param](/Domain/ny), [!param](/Domain/nz)) and computes grid spacing from [!param](/Domain/xmin)/[!param](/Domain/xmax), [!param](/Domain/ymin)/[!param](/Domain/ymax), [!param](/Domain/zmin)/[!param](/Domain/zmax).
- Builds real-space axes (cell-centered) and, outside `REAL_SPACE` mode, reciprocal-space axes (via `fftfreq/rfftfreq`, scaled by `2π`) and exposes helper accessors used throughout Marlin.
- Partitions the domain for parallel execution based on [!param](/Domain/parallel_mode) and optional [!param](/Domain/device_names)/[!param](/Domain/device_weights).
- Creates a matching mesh automatically (optional) using [!param](/Domain/mesh_mode) and adds a `DomainMeshGenerator`.
- Creates a `TensorProblem` by default if one is not provided, enabling all Marlin objects to run.

### Key concepts and behavior

- Dimension and grids: The domain is a structured grid. Grid spacing is `(max-min)/n` per axis; axes are built at cell centers. Every max coordinate must be larger than its min coordinate. The reciprocal axes use Torch FFT frequency helpers and represent angular wavenumbers.
- Shapes and sizes: Methods such as `getShape()`, `getReciprocalShape()`, `getGridSize()`, `getReciprocalGridSize()` provide local/global extents used by tensor computes and outputs.
- On-demand tensors: `getXGrid()`, `getKGrid()`, and `getKSquare()` lazily build coordinate arrays for the local partition when first requested.
- FFT helpers: `fft()`/`ifft()` dispatch to serial or parallel implementations depending on `parallel_mode`. In serial, 1D/2D/3D transforms call `torch::fft::rfft`, `rfft2` and `rfftn` (inverse `irfft`, `irfft2`, `irfftn`) over the spatial dimensions. The slab and pencil modes perform distributed FFTs. In `REAL_SPACE` mode there are no FFTs: calling one is an error, and reciprocal-space buffers are not allowed.
- Reductions: `sum()` and `average()` reduce over the spatial dimensions; in parallel runs the local sums are summed over all ranks (MPI all-reduce).
- Device and precision: If [!param](/Domain/device_names) are given, Marlin assigns a device per local host-rank. [!param](/Domain/floating_precision) sets the Torch floating point precision.

### Mesh generation and problem creation

- [!param](/Domain/mesh_mode) = `DOMAIN` generates a mesh with one element per grid cell; `DUMMY` (the default) creates a single-element mesh spanning the domain; `MANUAL` disables automatic mesh creation (user supplies `[Mesh]`). When mesh creation is enabled, `DomainAction` injects `SetupMeshAction` and adds a `DomainMeshGenerator` with consistent domain bounds and resolution. A `[Mesh]` block with a `mesh_mode` other than `MANUAL` is an error.
- If the input sets no `[Problem]` type, `DomainAction` creates a `TensorProblem` during `create_problem_custom`, with the parameters given in the `[Problem]` block, if any.

### Parallel partitioning modes

!alert note title=Work in progress
Parallel decomposition is a work in progress and not ready for production use!

- `FFT_AUTO` (the default): `NONE` in serial, `FFT_SLAB` on fewer than six ranks, and `FFT_PENCIL` otherwise.
- `NONE`: No decomposition; requires running in serial (`comm.size() == 1`).
- `REAL_SPACE`: Real-space decomposition into near-cubic blocks (the rank count is factored to minimize the block surface), with halo (ghost layer) exchanges between neighboring ranks. The computes that read ghost layers (e.g. the finite-difference stencils) and a `[Lattice]` need this mode. No FFTs are available.
- `FFT_SLAB`: Slab decomposition for 2D/3D. Real space is partitioned into X–Z slabs stacked along Y; in Fourier space Y–Z slabs stacked along X. Requires one all-to-all per FFT.
- `FFT_PENCIL`: Pencil decomposition for 3D. Three 1D FFTs along X, Y and Z, with two many-to-many communications per FFT. The rank count must factor into two integers larger than one that fit the grid.

### Periodic directions and domain faces

The six faces of the domain are named `left` ($-x$), `right` ($+x$), `bottom` ($-y$), `top`
($+y$), `front` ($-z$) and `back` ($+z$); boundary conditions name them in their `boundary`
parameter. In `REAL_SPACE` mode the halo wraps around along the axes listed in
[!param](/Domain/periodic_directions). On the faces of the other axes, the ghost layers come from
the boundary conditions of the `[TensorComputes/BCs]` block, which only the ranks whose owned
block touches the face apply (see [TensorProblem.md]).

### Device assignment and weights

- [!param](/Domain/device_names): Names in Torch syntax (e.g., `"cuda:0"`, `"cuda:1"`, `"cpu"`). For MPI runs, each process determines its local host-rank and picks a device by index (modulo the list length). A serial run uses the first device, unless the `--compute-device` command line option is given.
- [!param](/Domain/device_weights): Optional relative speeds to influence partitioning balance across local ranks (by local host-rank, modulo the list length). If omitted, every rank gets the same weight. The weights apply to the `FFT_SLAB` partitioning only.
- [!param](/Domain/floating_precision): Selects `DEVICE_DEFAULT`, `SINGLE`, or `DOUBLE` precision for Torch tensors on the chosen device.

## Example Input File Syntax

A 2D lattice Boltzmann domain with a dummy mesh, decomposed in real space and periodic along X and Y

!listing test/tests/lbm/channel2D.i block=Domain

3D domain with a dummy mesh

!listing test/tests/lbm/channel3D.i block=Domain

Parallel slab decomposition with explicit device selection and weights

!listing test/tests/tensor_compute/parallel.i block=Domain

!syntax parameters /Domain/DomainAction

## Notes and Limitations

- [!param](/Domain/parallel_mode) = `NONE` requires a single-process run.
- `FFT_SLAB` requires a 2D or 3D domain, `FFT_PENCIL` a 3D one.
- `REAL_SPACE` provides no FFTs and no reciprocal-space buffers.

## Related

- [DomainMeshGenerator.md]: Mesh generator added automatically when `mesh_mode != MANUAL`.
- [TensorProblem.md]: Created by default if the input does not set a `[Problem]` type.
