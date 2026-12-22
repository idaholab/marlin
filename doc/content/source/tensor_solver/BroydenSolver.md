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
takes half of the step $\mathbf{s} = -M \mathbf{R}$, runs the root compute at the new state, and
updates $M$ by a rank-one correction that satisfies the secant condition $M \mathbf{y} = \mathbf{s}$
for the change $\mathbf{y}$ of the residual. The inverse Jacobian carries over from one substep to
the next.

The iteration stops when $\lVert \mathbf{R} \rVert$ is below the
[!param](/TensorSolver/BroydenSolver/absolute_tolerance), or below the
[!param](/TensorSolver/BroydenSolver/relative_tolerance) times its value at the start of the
substep. After [!param](/TensorSolver/BroydenSolver/max_iterations) without convergence the solver
reports the step as not converged. The [TensorSolveIterationAdaptiveDT.md] time stepper then
retries it with a smaller time step (any other time stepper accepts it), and it also adapts the
time step to the iteration count. The solver does not reset its variables after a failed solve,
so a retried step starts from the last iterate.

The [!param](/TensorSolver/BroydenSolver/damping) and
[!param](/TensorSolver/BroydenSolver/dt_epsilon) parameters are not used by this solver. For a
single variable, [SecantSolver.md] is the simpler choice.

## Example Input File Syntax

!listing benchmarks/02_oswald_ripening/2a_broyden.i block=TensorSolver

!syntax parameters /TensorSolver/BroydenSolver

!syntax inputs /TensorSolver/BroydenSolver

!syntax children /TensorSolver/BroydenSolver
