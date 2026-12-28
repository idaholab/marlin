# ReciprocalMatDiffusion

!syntax description /TensorComputes/Solve/ReciprocalMatDiffusion

ReciprocalMatDiffusion computes the divergence of the flux $M \, \nabla \mu$ with variable mobility $M$ using FFTs, and adds a no\-flux correction on the masked region `psi>0`. The result is in reciprocal space.

## Overview

Inputs:
- `chemical_potential`: field $\mu$.
- `mobility`: mobility $M$ (a buffer).
- `psi`: mask for imposing Neumann no\-flux boundaries (required). Set `always_update_psi = true` if the mask changes; otherwise the mask and $\nabla \psi / \psi$ are computed on the first evaluation only.

With $\theta = 1$ where $\psi > 0$ and $0$ elsewhere, and spectral derivatives, the object computes

!equation
\mathbf{J} = \theta M \nabla \mu,
\qquad
\hat u = \mathcal{F}\left\{ \nabla \cdot \mathbf{J} + \theta\, \frac{\nabla \psi}{\psi} \cdot \mathbf{J} \right\}.

Inside the mask this is $\frac{1}{\psi} \nabla \cdot (\psi \mathbf{J})$, the smoothed boundary form of $\nabla \cdot (M \nabla \mu)$ that enforces $\mathbf{n} \cdot \mathbf{J} = 0$ on the boundary of the region described by $\psi$. The result is directly the right-hand side of $\partial c / \partial t = \nabla \cdot (M \nabla \mu)$.

## Example Input File Syntax

!listing test/tests/kks/KKS_no_flux_bc.i block=TensorComputes/Solve/kappa_grad_eta

!syntax parameters /TensorComputes/Solve/ReciprocalMatDiffusion

!syntax inputs /TensorComputes/Solve/ReciprocalMatDiffusion

!syntax children /TensorComputes/Solve/ReciprocalMatDiffusion

