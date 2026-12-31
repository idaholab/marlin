# AdamsBashforthMoultonCoupled

!syntax description /TensorSolver/AdamsBashforthMoultonCoupled

## Overview

The coupled form of [AdamsBashforthMoulton.md], for $N$ variables whose linear terms couple:

!equation
\frac{\partial \hat u_i}{\partial t} = \sum_j L_{ij}(\mathbf{k})\, \hat u_j + \hat N_i

in reciprocal space. The diagonal $L_{ii}$ is the
[!param](/TensorSolver/AdamsBashforthMoultonCoupled/linear_reciprocal) of variable $i$, and each
off-diagonal entry $L_{ij}$ is a buffer of
[!param](/TensorSolver/AdamsBashforthMoultonCoupled/linear_offdiag), at the row and column given by
the same entry of [!param](/TensorSolver/AdamsBashforthMoultonCoupled/linear_offdiag_rows) and
[!param](/TensorSolver/AdamsBashforthMoultonCoupled/linear_offdiag_cols) (zero-based variable
indices). With [!param](/TensorSolver/AdamsBashforthMoultonCoupled/assume_symmetric), an entry
$(i, j)$ also fills $(j, i)$ unless that one is given. Entries not given are zero.

Every substep treats the nonlinear terms $\hat N_i$
([!param](/TensorSolver/AdamsBashforthMoultonCoupled/nonlinear_reciprocal)) with an
Adams-Bashforth predictor and $L$ implicitly. At every wavenumber it solves the $N \times N$ system

!equation
(I - \Delta t\, L)\, \hat{\mathbf{u}}^{n+1} = \hat{\mathbf{u}}^n + \Delta t \sum_{m} \beta_m \hat{\mathbf{N}}^{n-m}

in one batched linear solve, where $\beta_m$ are the weights of the
[!param](/TensorSolver/AdamsBashforthMoultonCoupled/predictor_order). With
[!param](/TensorSolver/AdamsBashforthMoultonCoupled/corrector_steps) above zero, each corrector
step runs the root compute at the predicted state and solves the same system with the
Adams-Moulton weights of the
[!param](/TensorSolver/AdamsBashforthMoultonCoupled/corrector_order). As in
[AdamsBashforthMoulton.md], the order drops while there is not yet enough history of
$\hat N$, and to first order in the first substeps of a time step whose length changed.

A variable without a linear operator (`0` in
[!param](/TensorSolver/AdamsBashforthMoultonCoupled/linear_reciprocal)) has $L_{ii} = 0$. A real
$L$ is solved for the real and imaginary parts of the right-hand side as two real right-hand
sides, a complex one in complex arithmetic.

## Example Input File Syntax

Two diffusion equations coupled by cross-diffusion,
$\partial_t u = D_1 \nabla^2 u + D_2 \nabla^2 v$ and $\partial_t v = D_2 \nabla^2 u + D_1 \nabla^2 v$:

!listing test/tests/solvers/coupled.i block=TensorSolver

!syntax parameters /TensorSolver/AdamsBashforthMoultonCoupled

!syntax inputs /TensorSolver/AdamsBashforthMoultonCoupled

!syntax children /TensorSolver/AdamsBashforthMoultonCoupled
