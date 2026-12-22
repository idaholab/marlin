# FCCPFCNonlinear

!syntax description /TensorComputes/Solve/FCCPFCNonlinear

## Overview

Writes the nonlinear term $-M k^2\, \mathcal{F}[\psi^3]$ of the two-mode FCC phase-field crystal
model (see [FCCPFCLinear.md] for the model), the `nonlinear_reciprocal` of a semi-implicit solver
such as [AdamsBashforthMoulton.md]. $\psi$ is the
[!param](/TensorComputes/Solve/FCCPFCNonlinear/psi) buffer and $M$ the
[!param](/TensorComputes/Solve/FCCPFCNonlinear/mobility).

The cube of $\psi$ creates wave numbers beyond the grid's resolution, which alias onto the
resolved ones. The optional [!param](/TensorComputes/Solve/FCCPFCNonlinear/dealiasing) buffer, e.g.
from a [DeAliasingTensor.md], multiplies $\mathcal{F}[\psi^3]$ to damp them.

## Example Input File Syntax

!listing test/tests/tensor_compute/pfc_fcc.i block=TensorComputes/Solve

!syntax parameters /TensorComputes/Solve/FCCPFCNonlinear

!syntax inputs /TensorComputes/Solve/FCCPFCNonlinear

!syntax children /TensorComputes/Solve/FCCPFCNonlinear
