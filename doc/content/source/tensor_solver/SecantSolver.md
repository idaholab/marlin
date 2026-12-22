# SecantSolver

!syntax description /TensorSolver/SecantSolver

## Overview

Integrates

!equation
\frac{\partial \hat u}{\partial t} = L(\mathbf{k})\, \hat u + \hat N(u)

with the backward Euler method in reciprocal space, where $L$ is the
[!param](/TensorSolver/SecantSolver/linear_reciprocal) and $\hat N$ the
[!param](/TensorSolver/SecantSolver/nonlinear_reciprocal), which the root compute writes from the
current state. Every substep solves the residual equation

!equation
R(\hat u) = \Delta t \left(L \hat u + \hat N\right) + \hat u^n - \hat u = 0

with the secant method, independently at every wavenumber. The second point the secant method
needs comes from a semi-implicit Euler step of length
[!param](/TensorSolver/SecantSolver/dt_epsilon),
$\hat u = (\hat u^n + \epsilon \hat N) / (1 - \epsilon L)$. Each iteration then runs the root
compute and moves $\hat u$ by
[!param](/TensorSolver/SecantSolver/damping) times the secant step
$-R\, \Delta \hat u / \Delta R$, which is zero where $\Delta R = 0$.

The iteration stops when, for every variable, $\lVert R \rVert$ is below the
[!param](/TensorSolver/SecantSolver/absolute_tolerance) or below the
[!param](/TensorSolver/SecantSolver/relative_tolerance) times its value at the start of the
substep. After [!param](/TensorSolver/SecantSolver/max_iterations) without convergence, or when the
residual becomes NaN, the solver resets the variables to their values at the start of the substep
and fails the time step, which ends its substeps. The time stepper retries the step with a smaller
time step from the state the step started from, also after earlier substeps of the step moved the
variables (`test/tests/solvers/secant_retry.i`). The [TensorSolveIterationAdaptiveDT.md] time
stepper also adapts the time step to the iteration count.

Several variables are solved one by one, each with its own secant step, which ignores how they
couple; the solver warns about it. [BroydenSolver.md] solves coupled variables together.

## Example Input File Syntax

!listing test/tests/tensor_compute/rotating_grain_secant.i block=TensorSolver Executioner

!syntax parameters /TensorSolver/SecantSolver

!syntax inputs /TensorSolver/SecantSolver

!syntax children /TensorSolver/SecantSolver
