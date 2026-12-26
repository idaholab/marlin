# NeoHookeanIsotropic

!syntax description /TensorComputes/Solve/NeoHookeanIsotropic

NeoHookeanIsotropic implements a compressible Neo-Hookean model with the polyconvex strain energy
density

\begin{equation}
W = \frac{\mu}{2}\left(I_1 - 3 - 2\ln J\right) + \frac{\lambda}{2}\left(J-1\right)^2,
\qquad I_1 = \text{tr}(\mathbf{F}^T\mathbf{F}),\quad J = \det\mathbf{F},\quad
\lambda = K - \tfrac23\mu,
\end{equation}

which linearizes to isotropic linear elasticity with shear modulus $\mu$ and bulk modulus $K$.
The first Piola-Kirchhoff stress and its tangent are

\begin{equation}
\mathbf{P} = \mu\left(\mathbf{F} - \mathbf{F}^{-T}\right) + \lambda J (J-1)\,\mathbf{F}^{-T},
\end{equation}

\begin{equation}
\frac{\partial P_{iJ}}{\partial F_{kL}} = \mu\,\delta_{ik}\delta_{JL}
+ \left(\mu - \lambda J(J-1)\right) F^{-1}_{Li}F^{-1}_{Jk}
+ \lambda J(2J-1)\, F^{-1}_{Ji}F^{-1}_{Lk}.
\end{equation}

The energy grows without bound as $J \to 0$ and is undefined for $J \le 0$. The expression for
$\mathbf{P}$ stays finite for negative $J$, so cells with $J \le 0$ are assigned a non-finite stress.
[FFTMechanics](FFTMechanics.md) then halves the Newton step until the state is admissible, and
stops with an error if it cannot. In 2D the model is plane strain.

## Overview

Inputs:
- [!param](/TensorComputes/Solve/NeoHookeanIsotropic/F): deformation gradient tensor $\mathbf{F}$ (rank\-2).
- [!param](/TensorComputes/Solve/NeoHookeanIsotropic/mu): shear modulus $\mu$.
- [!param](/TensorComputes/Solve/NeoHookeanIsotropic/K): bulk modulus $K$, with $K > \tfrac23\mu$.

Outputs:
- Primary output: first Piola\-Kirchhoff stress $\mathbf{P}$.
- [!param](/TensorComputes/Solve/NeoHookeanIsotropic/tangent_operator): consistent tangent $\partial\mathbf{P}/\partial\mathbf{F}$.
- Optional [!param](/TensorComputes/Solve/NeoHookeanIsotropic/out_of_plane_stress): out-of-plane normal Cauchy stress $\sigma_{zz} = \lambda (J-1)$ (2D only), for use in [ComputeVonMisesStress](ComputeVonMisesStress.md).

## Example Input File Syntax

!listing
[TensorComputes]
  [Solve]
    [neo_hookean]
      type = NeoHookeanIsotropic
      buffer = stress
      F = Fnew
      K = K
      mu = mu
    []
  []
[]
!listing-end

See also: [FFTMechanics](FFTMechanics.md), [HyperElasticIsotropic](HyperElasticIsotropic.md).

!syntax parameters /TensorComputes/Solve/NeoHookeanIsotropic

!syntax inputs /TensorComputes/Solve/NeoHookeanIsotropic

!syntax children /TensorComputes/Solve/NeoHookeanIsotropic
