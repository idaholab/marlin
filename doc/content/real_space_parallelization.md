# Real-Space Parallelization

This document describes the real-space domain decomposition path, its data layout, and the APIs/expectations for computes and outputs. It follows the style of `doc/content/jit_tracing.md`.

## Overview

`parallel_mode = REAL_SPACE` partitions the physical domain into near-cubic subdomains and uses point-to-point halo exchanges for ghost layers. No FFTs are available in this mode; reciprocal axes/shapes are left empty. All tensors on a rank share the same local shape: **owned cells + symmetric ghost layers (Gmax) in every spatial direction**.

The finite-difference computes and solvers and the lattice Boltzmann method run in this mode. A `[Lattice]` block requires it and gives every buffer at least one ghost layer, in serial runs too.

## Domain Partitioning

- Ranks are factored into `Nx × Ny × Nz` (Nz=1 in 2D) to minimize surface area/aspect imbalance.
- Each rank stores begin/end indices per dimension; periodic directions are configured via `[Domain] periodic_directions = 'X Y Z'`.
- For periodic single-partition axes, wrap-around halos are self-copied. For partitioned periodic axes, halos wrap to opposite ranks.
- FFT/ifft calls throw in REAL_SPACE; reciprocal tensors are disallowed.

## Ghost Layers and Tensor Sizing

- Computes request ghost width per input via `getInputBuffer(..., ghost_layers)`, solvers per old state via `getBufferOld(..., ghost_layers)`. TensorProblem tracks the maximum (`Gmax`) and sizes all buffers to owned+2*Gmax.
- ParsedCompute pads coordinate tensors (x,y,z) to Gmax in REAL_SPACE so expressions using extra symbols yield padded outputs. Other inputs that are already padded are left as-is; padding is only added if spatial dims are smaller than the target local tensor shape.
- TensorBufferBase exposes `ownedView()` to slice off ghosts on the leading spatial dims.

## Communication

- Every initial condition, compute, postprocess compute and population boundary condition runs through `TensorProblem::runCompute()`, which exchanges the ghost layers the compute requested on its inputs and then runs it. A solver exchanges the ghost layers it requested on its own inputs before each substep.
- Exchange pattern:
  - For partitioned axes, neighbors are lower/upper ranks; if periodic and at a boundary, wrap to the opposite side; if the wrap resolves to self, copy locally.
  - On a face of a non-periodic axis the buffer's ghost-cell boundary condition fills the ghost cells (see [BCs](syntax/TensorComputes/BCs/index.md)); the population faces of a lattice Boltzmann grid are left to the population boundary conditions.
  - Non-blocking pattern: post all Irecv, post all Isend, waitall, then copy into ghost views.
  - Tags are deterministic per dimension/side (base 200).
- GPU-aware MPI is used if enabled (`[Domain] gpu_aware_mpi = true`); otherwise, CPU staging buffers are used.

## Computes

- `CentralLaplacian` ([LaplacianOperator.md]) supports `stencil_width = 3|5` (default 3) and requests one or two ghost layers. It writes the owned cells of its output.
- Computes should assume inputs include ghosts they requested and may write only owned regions if needed; outputs are sized to the padded shape.

## Outputs and Postprocessing

- The CPU copies of the buffers that the outputs write are copies of `ownedView()`, so ghost layers are never emitted.
- TensorExtremeValuePostprocessor, TensorAveragePostprocessor (and TensorIntegralPostprocessor) and TensorIntegralChangePostprocessor operate on `ownedView()`, excluding ghosts. ComputeReynoldsNumber and TensorHistogram read the whole buffer, ghost layers included.

## Configuration Notes

- REAL_SPACE forbids reciprocal buffers and FFT usage.
- A buffer read with ghost layers needs a ghost-cell boundary condition under `[TensorComputes/BCs]` on every face of an axis that is not listed in `periodic_directions`; a missing one is an error at setup. On a lattice Boltzmann grid the population buffers are closed by the population boundary conditions instead, and the isotropic stencils pad their inputs themselves.
- Set `[Domain] debug = true` to print the details of every MPI halo exchange (rank, neighbor, offsets, counts).
