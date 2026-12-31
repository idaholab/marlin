# TensorProblem

!syntax description /Problem/TensorProblem

`TensorProblem` is the main problem class in Marlin. It adds the concepts of a [`Domain`](/DomainAction.md),
 `TensorBuffers`, `TensorComputes`, a `TensorSolver`, `TensorOutputs` and a `Lattice`. A
[DomainAction.md] creates it when the input sets no `[Problem]` type.

## Overview

The problem holds the tensor buffers, the computes of the `[TensorComputes]` blocks, the
`[TensorSolver]`, the outputs and the lattice, and runs them:

- at `INITIAL`, the `[TensorComputes/Initialize]` computes in dependency order, then the
  `[TensorComputes/Postprocess]` computes and the outputs;
- at the start of every time step, the solver, which advances the buffers over the step. Without
  a `[TensorSolver]`, every `[TensorComputes/Solve]` compute runs once, in dependency order;
- at the end of every time step, the `[TensorComputes/Postprocess]` computes, then the outputs.

Every compute runs the same way: the problem first fills the ghost layers the compute reads (in
`REAL_SPACE` mode), then runs it. Buffers can be mapped onto conforming mesh variables with
[!param](/TensorBuffers/PlainTensorBuffer/map_to_aux_variable).

The [!param](/Problem/TensorProblem/scalar_constant_names) and
[!param](/Problem/TensorProblem/scalar_constant_values) declare named scalar constants, which
compute parameters that take a constant (e.g. the
[!param](/TensorComputes/Solve/ConstantTensor/values) of a [ConstantTensor.md]) accept by name, as
well as plain numbers. A constant that is requested but never declared is an error.

## Buffer history

A compute or solver that reads old states of a buffer makes the buffer keep that many of them.
At the start of every time step after the first, the problem pushes the state of every buffer into
its history; a solver with substeps also moves the history of the buffers it owns between its
substeps. MOOSE restores no buffer when it retries a failed time step, so a solver whose step can
fail (an iterative solver, or one with a steady-state check) and that has more than one substep
keeps a copy of its buffers and their history at the start of the step, and returns to it when
the step fails. A lattice Boltzmann solver keeps no copy.

## Ghost layers and boundary conditions

In `REAL_SPACE` mode, a buffer read with ghost layers (e.g. by a finite-difference stencil) gets
its halo from the neighboring ranks and, along the axes in the `periodic_directions` of the
[Domain](/DomainAction.md), from the periodic images. On the faces of the other axes a boundary
condition of the `[TensorComputes/BCs]` block (e.g. [TensorDirichletBC.md]) fills its ghost
cells. At setup the problem checks that

- every buffer read with ghost layers has a boundary condition on each non-periodic face, and at
  most one per face. On a lattice Boltzmann grid (see below) the populations, and the inputs of
  the isotropic stencils, which pad their ghost cells themselves, need none;
- every such ghost-cell boundary condition acts on a buffer that some compute reads with ghost
  layers;
- every buffer a boundary condition reads is written by some compute or initial condition;
- each rank owns at least as many cells normal to a face, and along a periodic axis, as the
  ghost layers read there.

## Lattice Boltzmann grids

A [`[Lattice]`](syntax/Lattice/index.md) block declares the lattice Boltzmann velocity set;
every buffer then carries a halo of at least one ghost layer (`parallel_mode = REAL_SPACE`), in
serial too. A buffer of lattice Boltzmann populations (`value_dimensions = Q`, see
[PlainTensorBuffer.md]) makes the grid a lattice Boltzmann grid, which the [LBMSolver.md] solver
advances. A lattice alone only provides the isotropic stencils (e.g.
[`IsotropicLaplacian`](LaplacianOperator.md)) to finite-difference problems.

Each face of a lattice Boltzmann grid is either periodic or closed. The axes listed in the
`periodic_directions` of the [Domain](/DomainAction.md) wrap the halo, so a face without a
boundary condition there is periodic. On any other axis a population boundary
condition of the `[TensorComputes/BCs]` block (e.g. [`LBMBounceBack`](LBMBounceBack.md)) must
close each face; it rewrites the populations streamed in from outside the domain. A face that is
neither is an error.

## Binary media for complex geometries

The [!param](/Problem/TensorProblem/binary_media) parameter defines solid geometries (porous
media, obstacles) by an integer buffer: `0` marks a solid cell and `1` a fluid cell. The
boundary conditions then close these kinds of boundaries:

1. the domain faces, with `boundary = top`, `bottom`, `left`, `right`, `front` or `back`,
2. the solid obstacles, with `boundary = wall` (the fluid cells next to a solid), and
3. the cells of one media value, with `boundary = region` (see [LBMEquilibriumBC.md]).

!listing test/tests/lbm/obstacle.i block=TensorComputes/BCs

## Example Input File Syntax

!listing test/tests/gradient/gradient_square.i block=Problem

A problem with scalar constants and a binary media:

!listing test/tests/lbm/obstacle.i block=Problem

!syntax parameters /Problem/TensorProblem

!syntax inputs /Problem/TensorProblem

!syntax children /Problem/TensorProblem
