# BiharmonicOperator

!syntax description /TensorComputes/Solve/CentralBiharmonic

## Overview

Computes `factor` times the biharmonic $\nabla^2\nabla^2 u$ of the input buffer. One template
provides three objects, one per discretization:

- `CentralBiharmonic`: the central Laplacian of [LaplacianOperator.md] composed with itself
  ([!param](/TensorComputes/Solve/CentralBiharmonic/stencil_width) selects the 3-point or 5-point
  Laplacian), which in 2D with the 3-point Laplacian is the 13-point stencil.
- `IsotropicBiharmonic`: the isotropic Laplacian of the [`[Lattice]`](syntax/Lattice/index.md)
  composed with itself (the 25-point stencil in 2D for D2Q9). It reads two cells, more than a
  lattice Boltzmann grid provides, so it is for the other grids only.
- `SpectralBiharmonic`: $k^4$ in Fourier space. It needs an FFT parallel mode.

The composed stencil reaches twice as far as the Laplacian, so two (3-point and isotropic) or
four (5-point) ghost layers are exchanged before it is applied.

The central and isotropic operators also expose their stencil for implicit solvers (the spectral
one has none). On a periodic grid the square of the symmetric Laplacian is positive
semidefinite with the constants as its nullspace, so with `factor > 0` the operator can be
solved implicitly with [ImplicitFDSolver.md], for example as the $M\kappa\nabla^4 c$ term of
the Cahn-Hilliard equation.

On a non-periodic domain the 3-point and the isotropic biharmonic impose two conditions on
each face, set by one boundary condition on $u$, wherever it is used (explicitly, in
[ImplicitFDSolver.md], or as a postprocessing compute):

- a [TensorNeumannBC.md] gives $\partial u/\partial n = q$ and
  $\partial(\nabla^2 u)/\partial n = 0$ (no flux of Cahn-Hilliard's chemical
  potential through the face, with $q = 0$);
- a [TensorDirichletBC.md] gives $u = g$ and $\nabla^2 u = 0$.

With such faces the operator is applied in two stages: the Laplacian of $u$
with its boundary condition gives $w = \nabla^2 u$, whose ghosts are then set to
the reflection ($+1$ for Neumann, $-1$ for Dirichlet) of its values next to the
face, and the Laplacian of $w$ is the result. So the second condition holds for
face data that vary along the face too. The operator is the square of the
Laplacian with the homogeneous condition and stays symmetric.

Next to a Robin face (both $a$ and $b$ nonzero), and on every non-periodic face of the 5-point
biharmonic, the composed stencil is applied to the ghost layers of $u$ that its boundary
condition fills, without the second condition above. Both are errors in [ImplicitFDSolver.md].

## Example Input File Syntax

!listing test/tests/implicit_fd/biharmonic_mode.i block=TensorComputes/Solve/bih

With no-flux faces (PFHub benchmark 1b):

!listing test/tests/implicit_fd/pfhub_1b.i block=TensorComputes/BCs

!syntax parameters /TensorComputes/Solve/CentralBiharmonic

!syntax inputs /TensorComputes/Solve/CentralBiharmonic

!syntax children /TensorComputes/Solve/CentralBiharmonic
