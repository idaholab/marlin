# TensorProblem

!syntax description /Problem/TensorProblem

`TensorProblem` is the main problem class in Marlin. It adds the concepts of a [`Domain`](/DomainAction.md),
 `TensorBuffers`, `TensorComputes`, and `TensorOutputs`.

The TensorProblem object handles the execution of `TensorComputes`, schedules `TensorOutputs`, and supports
fast mapping for tensor buffers onto conforming meshes using the [!param](/TensorBuffers/PlainTensorBuffer/map_to_aux_variable) option.

## Overview

Coordinator for Marlin tensor simulations: owns the Domain, schedules `TensorComputes`, and manages
`TensorOutputs`. Supports fast projection of buffers to mesh variables via
[!param](/TensorBuffers/PlainTensorBuffer/map_to_aux_variable).

## Lattice Boltzmann grids

A [`[Lattice]`](syntax/Lattice/index.md) block declares the lattice Boltzmann velocity set;
every buffer then carries one halo layer (`parallel_mode = REAL_SPACE`), in serial too. A buffer
of lattice Boltzmann populations (`value_dimensions = Q`, see [PlainTensorBuffer.md]) makes the
grid a lattice Boltzmann grid, which the [LBMSolver.md] solver advances. A lattice alone only
provides the isotropic stencils (e.g. [`IsotropicLaplacian`](LaplacianOperator.md)) to
finite-difference problems.

Each face of a lattice Boltzmann grid is either periodic or closed. The axes listed in the
`periodic_directions` of the [Domain](/DomainAction.md) wrap the halo, so a face without a
boundary condition there is periodic. On any other axis a population boundary
condition of the `[TensorComputes/BCs]` block (e.g. [`LBMBounceBack`](LBMBounceBack.md)) must
close each face; it rewrites the populations streamed in from outside the domain. A face that is
neither is an error.

## Binary media for complex geometries

The [!param](/Problem/TensorProblem/binary_media) parameter defines solid geometries (porous
media, obstacles) by an integer buffer: `0` marks a solid cell and `1` a fluid cell. The
boundary conditions then close two kinds of boundaries:

1. the domain faces, with `boundary = top`, `bottom`, `left`, `right`, `front` or `back`, and
2. the solid obstacles, with `boundary = wall` (the fluid cells next to a solid).

!listing test/tests/lbm/obstacle.i block=TensorComputes/BCs

## Example Input File Syntax

!listing test/tests/gradient/gradient_square.i block=Problem

!syntax parameters /Problem/TensorProblem

!syntax inputs /Problem/TensorProblem

!syntax children /Problem/TensorProblem
