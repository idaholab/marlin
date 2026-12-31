# FCCPFCLinear

!syntax description /TensorComputes/Initialize/FCCPFCLinear

## Overview

The two-mode phase-field crystal model of Wu, Adland and Karma (Phys. Rev. E 81, 061601, 2010)
gives a density field $\psi$ with face-centered cubic order the free energy

!equation
F = \int \left[ \frac{\psi}{2} \left( -\epsilon + (1 + \nabla^2)^2 \left[ R_1 + (Q_1^2 + \nabla^2)^2 \right] \right) \psi + \frac{\psi^4}{4} \right] dV

and the conserved dynamics $\partial \psi / \partial t = M \nabla^2 \, \delta F / \delta \psi$. In
reciprocal space ($\nabla^2 \to -k^2$) this is

!equation
\frac{\partial \hat \psi}{\partial t} = -M k^2 \hat L(k)\, \hat \psi - M k^2\, \mathcal{F}[\psi^3],
\qquad
\hat L(k) = -\epsilon + (1 - k^2)^2 \left[ (Q_1^2 - k^2)^2 + R_1 \right].

`FCCPFCLinear` writes the linear prefactor $-M k^2 \hat L(k)$, the `linear_reciprocal` of a
semi-implicit solver such as [AdamsBashforthMoulton.md]. It depends on the grid only, so it is
computed once, under `[TensorComputes/Initialize]`. [FCCPFCNonlinear.md] writes the nonlinear term.

The parameters are the undercooling $\epsilon$ ([!param](/TensorComputes/Initialize/FCCPFCLinear/eps)),
the mobility $M$ ([!param](/TensorComputes/Initialize/FCCPFCLinear/mobility)), the second wave number
$Q_1$ ([!param](/TensorComputes/Initialize/FCCPFCLinear/Q1)), whose default $\sqrt{4/3}$ is the
ratio of the lengths of the $\langle 200 \rangle$ and $\langle 111 \rangle$ reciprocal lattice vectors of the
FCC lattice, and $R_1 \ge 0$ ([!param](/TensorComputes/Initialize/FCCPFCLinear/R1)). At $k = 1$,
$\hat L = -\epsilon$; at $k = Q_1$, $\hat L = -\epsilon + (1 - Q_1^2)^2 R_1$, so $R_1$ sets how much
less favored the second mode is than the first.

## Example Input File Syntax

!listing test/tests/tensor_compute/pfc_fcc.i block=TensorComputes TensorSolver

!syntax parameters /TensorComputes/Initialize/FCCPFCLinear

!syntax inputs /TensorComputes/Initialize/FCCPFCLinear

!syntax children /TensorComputes/Initialize/FCCPFCLinear
