# HyperElasticIsotropic

!syntax description /TensorComputes/Solve/HyperElasticIsotropic

HyperElasticIsotropic implements the St. Venant-Kirchhoff model. Given the deformation gradient
$\mathbf{F}$, shear modulus $\mu$, and bulk modulus $K$, the second Piola-Kirchhoff stress is
linear in the Green-Lagrange strain $\mathbf{E} = \tfrac12(\mathbf{F}^T\mathbf{F}-\mathbf{I})$,

\begin{equation}
\mathbf{S} = \left(K - \tfrac23\mu\right) \text{tr}(\mathbf{E})\,\mathbf{I} + 2\mu\,\mathbf{E},
\qquad \mathbf{P} = \mathbf{F}\mathbf{S}.
\end{equation}

In 2D the model is plane strain. The St. Venant-Kirchhoff energy is not polyconvex and loses
stability under strong compression; use [NeoHookeanIsotropic](NeoHookeanIsotropic.md) for large
strains.

## Overview

Inputs:
- [!param](/TensorComputes/Solve/HyperElasticIsotropic/F): deformation gradient tensor $\mathbf{F}$ (rank\-2).
- [!param](/TensorComputes/Solve/HyperElasticIsotropic/mu): shear modulus $\mu$ (scalar buffer).
- [!param](/TensorComputes/Solve/HyperElasticIsotropic/K): bulk modulus $K$ (scalar buffer).

From the Green-Lagrange strain $\mathbf E = \tfrac12 (\mathbf F^T \mathbf F - \mathbf I)$ and the
isotropic stiffness

!equation
\mathbb C = K\, \mathbf I \otimes \mathbf I + 2 \mu \left( \mathbb I_s - \tfrac13 \mathbf I \otimes \mathbf I \right),

with $\mathbb I_s$ the symmetric rank\-4 identity, it forms the second Piola\-Kirchhoff stress
$\mathbf S = \mathbb C : \mathbf E$.

Outputs:
- Primary output: first Piola\-Kirchhoff stress $\mathbf{P}$.
- [!param](/TensorComputes/Solve/HyperElasticIsotropic/tangent_operator): consistent tangent $\partial\mathbf{P}/\partial\mathbf{F}$.
- Optional [!param](/TensorComputes/Solve/HyperElasticIsotropic/out_of_plane_stress): out-of-plane normal Cauchy stress $\sigma_{zz}$ (2D only), for use in [ComputeVonMisesStress](ComputeVonMisesStress.md).

## Example Input File Syntax

!listing test/tests/mechanics/mech.i block=TensorComputes/Solve/hyper_elasticity

!syntax parameters /TensorComputes/Solve/HyperElasticIsotropic

!syntax inputs /TensorComputes/Solve/HyperElasticIsotropic

!syntax children /TensorComputes/Solve/HyperElasticIsotropic

