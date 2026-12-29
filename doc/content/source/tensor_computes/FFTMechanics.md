# FFTMechanics

!syntax description /TensorComputes/Solve/FFTMechanics

Solve a heterogeneous finite strain mechanics problem for the deformation gradient field with a
Newton-Krylov method, building on the variational FFT approach of [!cite](DEGEUS2017412).

## Example Input File Syntax

!listing
[TensorComputes]
  [Solve]
    [root]
      [applied_strain]
        type = MacroscopicShearTensor
        buffer = applied_strain
        F = F
      []
      [hyper_elasticity]
        type = HyperElasticIsotropic
        buffer = stress
        F = Fnew
        K = K
        mu = mu
      []
      [mech]
        type = FFTMechanics
        buffer = Fnew
        F = F
        K = K
        mu = mu
        constitutive_model = hyper_elasticity
        stress = stress
        tangent_operator = dstressdstrain
        applied_macroscopic_strain = applied_strain
      []
    []
  []
[]
!listing-end

Notes:
- Supplies and updates the deformation gradient buffer `Fnew`.
- Requires a constitutive-model compute that provides `stress` and its tangent.
- An optional macroscopic strain buffer lets you impose a prescribed average deformation.

## Solver options

Each Newton step solves the linearized equilibrium problem for a compatible correction of the
deformation gradient with conjugate gradients. The solver is selected with
[!param](/TensorComputes/Solve/FFTMechanics/preconditioner).

`REFERENCE_MATERIAL` (default) preconditions the conjugate gradients with the Green operator
$\Gamma^0$ of a homogeneous isotropic reference medium whose moduli are the averages of `K` and
`mu`,

\begin{equation}
(\Gamma^0 \tau)_{ij} = N_{ik}\,\tau_{kl}\,q_l\,q_j,\qquad
N_{ik} = \frac{1}{\mu_0 q^2}\left(\delta_{ik} - \frac{\lambda_0+\mu_0}{\lambda_0+2\mu_0}
\frac{q_i q_k}{q^2}\right).
\end{equation}

All iterates are compatible by construction, so one tangent application and one FFT pair are
needed per linear iteration. The nonlinear residual is the energy norm of the equilibrium residual
scaled by the reference shear modulus, $\sqrt{\langle r, \Gamma^0 r\rangle / (N \mu_0)}$ with
$r=-P$. It is strain like (a stress divided by a modulus), so `nl_abs_tol` does not depend on the
units of the moduli. `nl_abs_tol` and `nl_rel_tol` refer to this norm, and `l_tol` is the relative
reduction of that norm in each linear solve. Newton steps are safeguarded by halving the step while it more than doubles the residual norm
([!param](/TensorComputes/Solve/FFTMechanics/max_backtracks)). In single precision the residual
reaches its round-off floor for tolerances below about $10^{-5}$. There, and only there, a residual
that stops decreasing within two orders of magnitude of the requested tolerance is accepted, and a
message reporting the accepted residual is printed. In double precision the requested tolerance is
always enforced.

`NONE` is the projection scheme of [!cite](DEGEUS2017412). Each Newton step solves
$\mathbb{G}:\mathbb{K}:\delta F = -\mathbb{G}:P$ with unpreconditioned conjugate gradients, where
$\mathbb{G}$ is the compatibility projection, and convergence is declared on the norm of the Newton
update, $|\delta F|$ (`nl_abs_tol`) or $|\delta F|/|F|$ (`nl_rel_tol`). The first update is the
linearized response to the load increment, so at least one corrective iteration is always
performed. This scheme does not backtrack and stops with an error if the constitutive model rejects
a deformation state.

Both operators are applied matrix free from the wave vector $q$ of the discrete gradient
([!param](/TensorComputes/Solve/FFTMechanics/gradient_operator)):

- `ROTATED` (default) is the rotated finite difference stencil of Willot, in which nodal
  displacements at the cell corners are differenced to the cell centers. It removes most of the
  ringing at sharp interfaces, which makes the Newton iteration robust at high phase contrast and
  for soft inclusions or pores.
- `FOURIER` is the spectral derivative. It is more accurate for smooth fields but rings at sharp
  interfaces. The Nyquist modes of grids with an even number of cells are excluded from the
  fluctuation space, because the spectral derivative of a real field is not real there.

Use the same setting in [ComputeDisplacements](ComputeDisplacements.md).

See `benchmarks/07_mechanics` for convergence comparisons.

See also: [MacroscopicShearTensor](MacroscopicShearTensor.md),
[HyperElasticIsotropic](HyperElasticIsotropic.md),
[NeoHookeanIsotropic](NeoHookeanIsotropic.md),
[ComputeDisplacements](ComputeDisplacements.md).

!syntax parameters /TensorComputes/Solve/FFTMechanics

!syntax inputs /TensorComputes/Solve/FFTMechanics

!syntax children /TensorComputes/Solve/FFTMechanics

!bibtex bibliography
