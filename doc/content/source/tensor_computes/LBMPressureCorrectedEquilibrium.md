# LBMPressureCorrectedEquilibrium

!syntax description /TensorComputes/Solve/LBMPressureCorrectedEquilibrium

## Overview

Computes the equilibrium distribution $g_i^{\text{eq}}$ of the phase-field lattice Boltzmann
model, a pressure-based formulation where the zeroth moment recovers the pressure rather than the
density:

!equation
g_0^{\text{eq}} = \frac{p}{c_s^2}(w_0 - 1) + \rho\,s_0(\mathbf{u}), \qquad
g_i^{\text{eq}} = \frac{p}{c_s^2}\,w_i + \rho\,s_i(\mathbf{u}) \quad (i \neq 0),

!equation
s_i(\mathbf{u}) = w_i \left(\frac{\mathbf{e}_i \cdot \mathbf{u}}{c_s^2}
+ \frac{(\mathbf{e}_i \cdot \mathbf{u})^2}{2 c_s^4} - \frac{\mathbf{u} \cdot \mathbf{u}}{2 c_s^2}\right),

with the weights $w_i$, velocities $\mathbf{e}_i$ and sound speed $c_s^2 = 1/3$ of the
[`[Lattice]`](syntax/Lattice/index.md). Provide the density via
[!param](/TensorComputes/Solve/LBMPressureCorrectedEquilibrium/rho), velocity via
[!param](/TensorComputes/Solve/LBMPressureCorrectedEquilibrium/velocity), and pressure via
[!param](/TensorComputes/Solve/LBMPressureCorrectedEquilibrium/pressure), e.g. from
[LBMPhaseFieldPressure.md].

## Example Input File Syntax

The initial equilibrium, in the `[TensorComputes/Initialize]` block:

!listing test/tests/lbm/phase.i block=TensorComputes/Initialize/f_eq_init

!syntax parameters /TensorComputes/Solve/LBMPressureCorrectedEquilibrium

!syntax inputs /TensorComputes/Solve/LBMPressureCorrectedEquilibrium

!syntax children /TensorComputes/Solve/LBMPressureCorrectedEquilibrium
