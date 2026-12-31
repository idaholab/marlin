# FFTQuasistaticElasticity

!syntax description /TensorComputes/Solve/FFTQuasistaticElasticity

## Overview

Solves a homogeneous, linear, quasi-static elasticity system in Fourier space using the Lam\'e
parameters $\mu$ ([!param](/TensorComputes/Solve/FFTQuasistaticElasticity/mu)) and $\lambda$
([!param](/TensorComputes/Solve/FFTQuasistaticElasticity/lambda)) and an eigenstrain amplitude
$e_0$ ([!param](/TensorComputes/Solve/FFTQuasistaticElasticity/e0)) driven by a scalar field
$\hat c$ provided in reciprocal space ([!param](/TensorComputes/Solve/FFTQuasistaticElasticity/cbar)).
For every wave vector it solves the $3 \times 3$ system

!equation
\left[ \mu\, (\mathbf K \cdot \mathbf K)\, \delta_{ij} + (\lambda + \mu)\, K_i K_j \right] \hat u_j
= 2 e_0 (3 \lambda + \mu)\, K_i\, \hat c,
\qquad
K_j = 2 \pi i\, k_j,

with $\hat{\mathbf u} = 0$ at $\mathbf k = 0$, and writes the inverse transforms of
$\hat u_x, \hat u_y, \hat u_z$ to the real-space buffers listed in
[!param](/TensorComputes/Solve/FFTQuasistaticElasticity/displacements). The wave vector
$\mathbf k$ of the domain already contains the factor $2\pi$; [FFTElasticChemicalPotential.md],
which reads these displacements, uses the same $K_j$.

The object needs a 3D domain, with one displacement buffer per axis. It has no `buffer`
parameter: its outputs are the displacement buffers.

With the eigenstrain $\varepsilon^0 = e_0 c\,\mathbf{I}$ the equilibrium condition is

\begin{equation}
\mu \nabla^2 \vec u + (\lambda+\mu)\nabla(\nabla\cdot\vec u) = (3\lambda+2\mu)\, e_0 \nabla c .
\end{equation}

The mean displacement is set to zero. The object is implemented for 3D problems.

## Example Input File Syntax

!listing test/tests/tensor_compute/coupled_pf_mech_secant.i block=TensorComputes/Solve/qsmech

See also: [ForwardFFT](PerformFFT.md), [InverseFFT](PerformFFT.md),
[FFTElasticChemicalPotential](FFTElasticChemicalPotential.md).

!syntax parameters /TensorComputes/Solve/FFTQuasistaticElasticity

!syntax inputs /TensorComputes/Solve/FFTQuasistaticElasticity

!syntax children /TensorComputes/Solve/FFTQuasistaticElasticity
