# ForwardEulerSolver

!syntax description /TensorSolver/ForwardEulerSolver

## Overview

Integrates $\partial u / \partial t = f$ with the explicit forward Euler method in reciprocal
space. In every substep the solver runs its root compute, then sets

!equation
u^{n+1} = \mathcal{F}^{-1}\left[\hat u^n + \Delta t\, \hat f^n\right]

for every [!param](/TensorSolver/ForwardEulerSolver/buffer) $u$, where $\hat u$ is the
corresponding [!param](/TensorSolver/ForwardEulerSolver/reciprocal_buffer) (the Fourier transform
of $u$, which the root compute writes, e.g. with a `ForwardFFT`), $\hat f$ the
[!param](/TensorSolver/ForwardEulerSolver/time_derivative_reciprocal), and $\Delta t$ the time step
over the [!param](/TensorSolver/ForwardEulerSolver/substeps). The three lists have one entry per
variable.

The method is first order in time, and stable only for small time steps: a stiff linear term such
as the $k^4$ of a Cahn-Hilliard equation limits $\Delta t$ to $O(\Delta x^4)$. The semi-implicit
[AdamsBashforthMoulton.md] treats such a term implicitly. For a real-space time derivative, use
[RealSpaceForwardEuler.md].

## Example Input File Syntax

!listing test/tests/cahnhilliard/cahnhilliard_explicit.i block=TensorSolver

!syntax parameters /TensorSolver/ForwardEulerSolver

!syntax inputs /TensorSolver/ForwardEulerSolver

!syntax children /TensorSolver/ForwardEulerSolver
