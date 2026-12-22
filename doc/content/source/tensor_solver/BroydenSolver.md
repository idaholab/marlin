# BroydenSolver

!syntax description /TensorSolver/BroydenSolver

## Overview

Integrates $N$ coupled variables

!equation
\frac{\partial \hat u_i}{\partial t} = L_i(\mathbf{k})\, \hat u_i + \hat N_i(\mathbf{u})

with the backward Euler method in reciprocal space, where $L_i$ is the
[!param](/TensorSolver/BroydenSolver/linear_reciprocal) and $\hat N_i$ the
[!param](/TensorSolver/BroydenSolver/nonlinear_reciprocal) of variable $i$, which the root compute
writes from the current state. Every substep solves the residual equations

!equation
R_i(\hat{\mathbf{u}}) = \Delta t \left(L_i \hat u_i + \hat N_i\right) + \hat u_i^n - \hat u_i = 0

with Broyden's quasi-Newton method at every wavenumber. The solver keeps an approximate
$N \times N$ inverse Jacobian $M$ per wavenumber, starting from
[!param](/TensorSolver/BroydenSolver/initial_jacobian_guess) times the identity. Each iteration
takes the step $\mathbf{s} = -\alpha M \mathbf{R}$, with $\alpha$ the
[!param](/TensorSolver/BroydenSolver/damping), runs the root compute at the new state, and updates
$M$ by a rank-one correction that satisfies the secant condition $M \mathbf{y} = \mathbf{s}$ for
the change $\mathbf{y}$ of the residual. A damping below 1 makes the convergence linear, as every
step stays a fraction of the quasi-Newton step; a smaller initial guess shortens the first steps
only. The inverse Jacobian carries over from one substep to the next.

The iteration stops when $\lVert \mathbf{R} \rVert$ is below the
[!param](/TensorSolver/BroydenSolver/absolute_tolerance), or below the
[!param](/TensorSolver/BroydenSolver/relative_tolerance) times its value at the start of the
substep. After [!param](/TensorSolver/BroydenSolver/max_iterations) without convergence, or when
the residual becomes NaN, the solver resets the variables to their values at the start of the
substep and fails the time step, which ends its substeps. The time stepper retries the step with a
smaller time step from the state the step started from, also after earlier substeps of the step
moved the variables. The [TensorSolveIterationAdaptiveDT.md] time stepper also adapts the time
step to the iteration count.

For a single variable, [SecantSolver.md] is the simpler choice.

## Example Input File Syntax

!listing benchmarks/02_oswald_ripening/2a_broyden.i block=TensorSolver

!syntax parameters /TensorSolver/BroydenSolver

!syntax inputs /TensorSolver/BroydenSolver

!syntax children /TensorSolver/BroydenSolver
