# RealSpaceForwardEuler

!syntax description /TensorSolver/RealSpaceForwardEuler

## Overview

Integrates $\partial u / \partial t = f$ with the explicit forward Euler method in real space.
In every substep the solver runs its root compute, which writes $f$, then sets

!equation
u^{n+1} = u^n + \Delta t\, f^n

for every [!param](/TensorSolver/RealSpaceForwardEuler/buffer) $u$ and the corresponding
[!param](/TensorSolver/RealSpaceForwardEuler/time_derivative) $f$, with $\Delta t$ the time step
over the [!param](/TensorSolver/RealSpaceForwardEuler/substeps). No Fourier transform is involved,
so the solver also runs in the `REAL_SPACE` parallel mode, e.g. with finite-difference operators
such as [LaplacianOperator.md] and the ghost-cell boundary conditions of
[BCs](syntax/TensorComputes/BCs/index.md).

The method is first order in time. A diffusion equation with the 3-point central Laplacian is
stable for $D \Delta t \le \Delta x^2 / (2d)$ in $d$ dimensions; [ImplicitFDSolver.md] has no such
limit.

## Example Input File Syntax

!listing test/tests/real_space/diffusion.i block=TensorComputes TensorSolver

!syntax parameters /TensorSolver/RealSpaceForwardEuler

!syntax inputs /TensorSolver/RealSpaceForwardEuler

!syntax children /TensorSolver/RealSpaceForwardEuler
