# ComputeVonMisesStress

!syntax description /TensorComputes/Solve/ComputeVonMisesStress

ComputeVonMisesStress computes the scalar von Mises equivalent stress of the Cauchy stress
$\sigma$.

## Overview

\begin{equation}
\sigma_v = \sqrt{\tfrac{3}{2}\, s:s},\qquad s = \sigma - \tfrac13 \text{tr}(\sigma)\, I,
\end{equation}

which in 3D is

\begin{equation}
\sigma_v = \sqrt{\tfrac{1}{2} \big[(\sigma_{xx}-\sigma_{yy})^2 + (\sigma_{yy}-\sigma_{zz})^2 + (\sigma_{zz}-\sigma_{xx})^2 + 6(\sigma_{xy}^2+\sigma_{yz}^2+\sigma_{zx}^2)\big]}.
\end{equation}

If the deformation gradient [!param](/TensorComputes/Solve/ComputeVonMisesStress/F) is supplied,
[!param](/TensorComputes/Solve/ComputeVonMisesStress/stress) is taken to be the first
Piola-Kirchhoff stress $P$ (as computed by the constitutive models for
[FFTMechanics](FFTMechanics.md)) and is converted with $\sigma = P F^T / \det F$. Otherwise it is
taken to be the Cauchy stress.

In 2D the out-of-plane normal stress $\sigma_{zz}$ enters the deviator. It is supplied through
[!param](/TensorComputes/Solve/ComputeVonMisesStress/out_of_plane_stress) (the constitutive
models can output it for plane strain) and is zero (plane stress) otherwise.

## Example Input File Syntax

!listing test/tests/mechanics/mech.i block=/TensorComputes/Postprocess/vonmises

!syntax parameters /TensorComputes/Solve/ComputeVonMisesStress

!syntax inputs /TensorComputes/Solve/ComputeVonMisesStress

!syntax children /TensorComputes/Solve/ComputeVonMisesStress

