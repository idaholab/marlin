# FFTElasticChemicalPotential

!syntax description /TensorComputes/Solve/FFTElasticChemicalPotential

## Overview

Computes the elastic contribution to the chemical potential in Fourier space for an eigenstrain
problem. Given Lam\'e parameters `mu` and `lambda`, an eigenstrain amplitude `e0`, the Fourier
transform of a scalar field `cbar`, and the displacement fields `u = (u_x,u_y,u_z)`, the output is
the variational derivative of the elastic energy density
$f_\text{el} = \tfrac12 (\varepsilon - e_0 c\,\mathbf{I}) : \mathbb{C} : (\varepsilon - e_0 c\,\mathbf{I})$
with respect to $c$,

\begin{equation}
\mu_\text{mech} = -e_0\,\text{tr}(\sigma)
= e_0 \left[ e_0 (9\lambda + 6\mu)\, c - (3\lambda + 2\mu)\, \nabla\cdot\vec u \right],
\end{equation}

where $\nabla\cdot \vec u$ is evaluated spectrally as $i (k_x \hat u_x + k_y \hat u_y + k_z \hat u_z)$.
The result is in reciprocal space and is inverse-transformed by downstream operators as needed.
The object is implemented for 3D problems.

## Example Input File Syntax

The displacements come from [FFTQuasistaticElasticity.md] (`qsmech`), and the elastic chemical
potential `mumechbar` is added to the chemical one in reciprocal space:

!listing test/tests/tensor_compute/coupled_pf_mech_secant.i block=TensorComputes/Solve

See also: [FFTQuasistaticElasticity](FFTQuasistaticElasticity.md), [ForwardFFT](PerformFFT.md).

!syntax parameters /TensorComputes/Solve/FFTElasticChemicalPotential

!syntax inputs /TensorComputes/Solve/FFTElasticChemicalPotential

!syntax children /TensorComputes/Solve/FFTElasticChemicalPotential
